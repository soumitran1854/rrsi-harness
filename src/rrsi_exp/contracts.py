"""Agreed Harness Contract & Core Data Structures (`contracts.py`).

Defines the strict boundary between:
1. **An Agent Harness Package** (e.g., `harnesses/terminus2_base/`, or any future
   harness):
   - Receives a `task_instruction` (never tests), an isolated `SandboxEnvironment`
     where it is allowed to work, a stateless `LLMProvider`, and an
     `editable_dir` holding the current round's state of its editable components.
   - Runs its own agent loop (`solve(...)`) and returns a `RolloutArtifact`.
   - Exposes its editable component schema (`editable_components()`), integrity
     validator (`validate_editable_state(...)`), serializer, and atomic locus
     mutator (`apply_edits(...)`) so `rrsi_exp` can evolve *any* compliant harness
     without importing or hardcoding harness internals.
2. **The RRSI Optimization Engine** (`src/rrsi_exp/`):
   - Stages the sandbox, invokes `harness.solve(...)`, runs post-rollout test
     verification (`verify.sh`), collects pass/fail scores and failure logs,
     calls the Proposer (`argon`), Leakage Critic (`pro`), and Simplicity Pruner
     (`pro`), applies the RRSI Algorithm 2 acceptance gate, and maintains separate
     per-round `editable_dir` snapshots for the harness across rounds.
"""

from __future__ import annotations

import abc
from dataclasses import asdict, dataclass, field
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import threading
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

# Canonical 9-component vocabulary from RRSI (arXiv:2609.24972, Eq. 12 & Eq. 15)
RRSI_COMPONENTS: tuple[str, ...] = (
    "prompt",
    "control_flow",
    "config",
    "output_plumbing",
    "context_mgmt",
    "client_tool",
    "skill",
    "memory",
    "subagent",
)

RRSI_STRUCTURAL_COMPONENTS: tuple[str, ...] = (
    "client_tool",
    "skill",
    "memory",
    "subagent",
)


class LLMInfrastructureError(RuntimeError):
  """Raised when an LLM API call fails after retries/failover due to transient network/429/5xx errors."""


class LLMConfigurationError(RuntimeError):
  """Raised immediately (no retry) on fatal config errors (HTTP 400/404, 0 valid API keys)."""


class LLMContextOverflowError(RuntimeError):
  """Raised immediately (no retry) when a rollout prompt exceeds the model's input/context token limit."""


class LLMResponseValidationError(RuntimeError):
  """Raised when an LLM response is truncated (`MAX_TOKENS`), blocked, or fails JSON schema checks."""

  def __init__(
      self,
      message: str,
      *,
      prompt_tokens: int = 0,
      completion_tokens: int = 0,
      thoughts_tokens: int = 0,
      total_tokens: int = 0,
  ) -> None:
    super().__init__(message)
    self.prompt_tokens = int(prompt_tokens)
    self.completion_tokens = int(completion_tokens)
    self.thoughts_tokens = int(thoughts_tokens)
    self.total_tokens = int(
        total_tokens or (prompt_tokens + completion_tokens + thoughts_tokens)
    )


@dataclass
class ExecResult:
  """Result of executing a shell command inside a `SandboxEnvironment`."""

  return_code: int
  stdout: str
  stderr: str


@runtime_checkable
class SandboxEnvironment(Protocol):
  """Isolated execution environment handed to `AgentHarness.solve(...)`.

  Guaranteed to contain ONLY the initial task workspace — never the grading tests.
  """

  @property
  def workdir(self) -> str:
    """Default working directory inside the sandbox (e.g., `/workspace`)."""
    ...

  def exec(
      self,
      command: str,
      timeout_sec: float = 120.0,
      cwd: str | None = None,
      user: str | None = None,
      env: dict[str, str] | None = None,
  ) -> ExecResult:
    """Executes `command` via `bash -c` inside the sandbox."""
    ...

  def upload_dir(self, host_dir: Path, remote_dir: str) -> None:
    """Copies files from `host_dir` on the host into `remote_dir` in the sandbox."""
    ...

  def is_dir(self, remote_dir: str) -> bool:
    """Returns True if `remote_dir` exists as a directory in the sandbox."""
    ...


@dataclass(frozen=True)
class ChatMessage:
  """Single message in a stateless multi-turn LLM conversation."""

  role: Literal["user", "assistant"]
  content: str


@dataclass
class LLMResponse:
  """Normalized response and true token accounting from one stateless LLM call."""

  content: str
  model_name: str
  prompt_tokens: int
  completion_tokens: int
  thoughts_tokens: int
  total_tokens: int
  finish_reason: str
  latency_ms: float
  seed_used: int | None = None
  parsed_json: dict[str, Any] | None = None
  key_slot_id: str | None = None


@runtime_checkable
class LLMProvider(Protocol):
  """Stateless LLM interface handed to `AgentHarness.solve(...)`.

  Because every `chat(...)` call sends the full `messages` sequence over HTTP,
  the underlying provider can transparently fail over from a rate-limited or
  exhausted API key (`key#1 -> key#2`) in the middle of a task without losing
  agent conversation state.
  """

  @property
  def context_window_tokens(self) -> int:
    """Approximate input context window limit in tokens."""
    ...

  @property
  def max_output_tokens(self) -> int:
    """Default maximum output tokens per turn."""
    ...

  def chat(
      self,
      messages: Sequence[ChatMessage],
      *,
      system_instruction: str | None = None,
      temperature: float = 0.2,
      max_output_tokens: int | None = None,
      json_mode: bool = False,
      required_json_keys: Sequence[str] | None = None,
      seed: int | None = None,
      call_tag: str = "rollout",
  ) -> LLMResponse:
    """Executes a stateless chat turn given `messages`."""
    ...


@dataclass(frozen=True)
class EditableComponentSpec:
  """Metadata for one editable locus exposed by an `AgentHarness`."""

  locus_id: str
  rel_path: str
  rrsi_component: str
  description: str
  json_schema_hint: str

  def __post_init__(self) -> None:
    if self.rrsi_component not in RRSI_COMPONENTS:
      raise ValueError(
          f"Invalid rrsi_component={self.rrsi_component!r} for locus={self.locus_id!r}. "
          f"Must be one of {RRSI_COMPONENTS}."
      )

  @property
  def is_structural(self) -> bool:
    return self.rrsi_component in RRSI_STRUCTURAL_COMPONENTS


@dataclass
class RolloutStep:
  """Single recorded agent turn inside a `RolloutArtifact`."""

  turn_idx: int
  analysis: str
  plan: str
  commands: list[dict[str, Any]]
  raw_terminal_output: str
  intercepted_terminal_output: str
  requested_complete: bool
  prompt_tokens: int
  completion_tokens: int
  thoughts_tokens: int
  total_tokens: int
  parser_feedback: str = ""
  key_slot_id: str = ""
  call_tag: str = ""
  prompt_sent: str = ""
  raw_llm_response: str = ""
  model_name: str = ""
  finish_reason: str = ""
  llm_latency_ms: float = 0.0
  command_exec_ms: float = 0.0
  context_message_count: int = 0
  context_char_count: int = 0
  completion_gate_triggered: bool = False
  summarization_triggered: bool = False
  subagent_call_tags: list[str] = field(default_factory=list)


@dataclass
class RolloutArtifact:
  """Harness-produced execution artifact returned by `AgentHarness.solve(...)`."""

  steps: list[RolloutStep]
  total_turns: int
  policy_tokens: int
  subagent_tokens: int
  total_tokens: int
  premature_completion_attempts: int = 0
  summarization_count: int = 0
  hit_token_cap: bool = False
  infra_error: bool = False
  infra_error_message: str = ""
  final_terminal_output: str = ""


@dataclass
class VerificationOutcome:
  """Post-rollout test result produced by `rrsi_exp` AFTER `harness.solve(...)`."""

  passed: bool
  reward: float
  return_code: int
  failure_log: str
  duration_sec: float
  infra_error: bool = False
  infra_error_message: str = ""


@dataclass
class TrajectoryRecord:
  """Complete RRSI trial record combining `RolloutArtifact` + `VerificationOutcome`."""

  task_id: str
  harness_version: str
  seed: int
  passed: bool
  reward: float
  verification_message: str
  total_turns: int
  policy_tokens: int
  subagent_tokens: int
  total_tokens: int
  steps: list[RolloutStep]
  premature_completion_attempts: int = 0
  summarization_count: int = 0
  infra_error: bool = False
  infra_error_message: str = ""
  hit_token_cap: bool = False
  instruction: str = ""
  harness_name: str = ""
  started_at_utc: str = ""
  duration_sec: float = 0.0
  verifier_return_code: int = 0
  verifier_duration_sec: float = 0.0
  verifier_full_log: str = ""
  task_meta: dict[str, Any] = field(default_factory=dict)
  editable_state_meta: dict[str, Any] = field(default_factory=dict)
  llm_calls: list[dict[str, Any]] = field(default_factory=list)
  status: str = "completed"
  updated_at_utc: str = ""

  def to_dict(self) -> dict[str, Any]:
    return {
        "task_id": self.task_id,
        "harness_version": self.harness_version,
        "seed": self.seed,
        "status": self.status,
        "passed": self.passed,
        "reward": self.reward,
        "verification_message": self.verification_message,
        "total_turns": self.total_turns,
        "policy_tokens": self.policy_tokens,
        "subagent_tokens": self.subagent_tokens,
        "total_tokens": self.total_tokens,
        "premature_completion_attempts": self.premature_completion_attempts,
        "summarization_count": self.summarization_count,
        "infra_error": self.infra_error,
        "infra_error_message": self.infra_error_message,
        "hit_token_cap": self.hit_token_cap,
        "instruction": self.instruction,
        "harness_name": self.harness_name,
        "started_at_utc": self.started_at_utc,
        "updated_at_utc": self.updated_at_utc,
        "duration_sec": self.duration_sec,
        "verifier_return_code": self.verifier_return_code,
        "verifier_duration_sec": self.verifier_duration_sec,
        "verifier_full_log": self.verifier_full_log,
        "task_meta": self.task_meta,
        "editable_state_meta": self.editable_state_meta,
        "steps": [asdict(s) for s in self.steps],
        "llm_calls": self.llm_calls,
    }

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> "TrajectoryRecord":
    raw_steps = data.get("steps", [])
    valid_step_keys = set(RolloutStep.__dataclass_fields__.keys())
    steps = [
        RolloutStep(**{k: v for k, v in s.items() if k in valid_step_keys})
        for s in raw_steps
        if isinstance(s, dict)
    ]
    return cls(
        task_id=str(data["task_id"]),
        harness_version=str(data["harness_version"]),
        seed=int(data["seed"]),
        passed=bool(data.get("passed", False)),
        reward=float(data.get("reward", 0.0)),
        verification_message=str(data.get("verification_message", "")),
        total_turns=int(data.get("total_turns", len(steps))),
        policy_tokens=int(data.get("policy_tokens", 0)),
        subagent_tokens=int(
            data.get("subagent_tokens", data.get("summarizer_tokens", 0))
        ),
        total_tokens=int(data.get("total_tokens", 0)),
        steps=steps,
        premature_completion_attempts=int(
            data.get("premature_completion_attempts", 0)
        ),
        summarization_count=int(data.get("summarization_count", 0)),
        infra_error=bool(data.get("infra_error", False)),
        infra_error_message=str(data.get("infra_error_message", "")),
        hit_token_cap=bool(data.get("hit_token_cap", False)),
        instruction=str(data.get("instruction", "")),
        harness_name=str(data.get("harness_name", "")),
        started_at_utc=str(data.get("started_at_utc", "")),
        duration_sec=float(data.get("duration_sec", 0.0)),
        verifier_return_code=int(data.get("verifier_return_code", 0)),
        verifier_duration_sec=float(data.get("verifier_duration_sec", 0.0)),
        verifier_full_log=str(data.get("verifier_full_log", "")),
        task_meta=dict(data.get("task_meta") or {}),
        editable_state_meta=dict(data.get("editable_state_meta") or {}),
        llm_calls=list(data.get("llm_calls") or []),
        status=str(data.get("status") or "completed"),
        updated_at_utc=str(data.get("updated_at_utc", "")),
    )


def save_trajectory_record(record: TrajectoryRecord, path: Path) -> None:
  """Atomically writes `TrajectoryRecord` to `path` so live UI readers never see partial JSON."""
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_name(
      f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
  )
  payload = json.dumps(record.to_dict(), indent=2) + "\n"
  tmp_path.write_text(payload, encoding="utf-8")
  os.replace(tmp_path, path)


def load_trajectory_record(path: Path) -> TrajectoryRecord | None:
  try:
    if not path.exists():
      return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "task_id" not in data:
      return None
    return TrajectoryRecord.from_dict(data)
  except Exception:
    return None


@dataclass
class HarnessEditableState:
  """Tracks one immutable round/candidate snapshot of a harness's `editable/` directory."""

  version: str
  editable_dir: Path
  parent_version: str | None = None
  mutation_summary: str = "Baseline unedited state (H0)"
  edited_loci: list[str] = field(default_factory=list)
  edited_components: list[str] = field(default_factory=list)

  def to_metadata_dict(self) -> dict[str, Any]:
    return {
        "version": self.version,
        "editable_dir": str(self.editable_dir),
        "parent_version": self.parent_version,
        "mutation_summary": self.mutation_summary,
        "edited_loci": list(self.edited_loci),
        "edited_components": list(self.edited_components),
    }

  @classmethod
  def from_metadata_dict(cls, data: dict[str, Any]) -> "HarnessEditableState":
    return cls(
        version=str(data["version"]),
        editable_dir=Path(data["editable_dir"]).resolve(),
        parent_version=data.get("parent_version"),
        mutation_summary=str(data.get("mutation_summary", "")),
        edited_loci=list(data.get("edited_loci", [])),
        edited_components=list(data.get("edited_components", [])),
    )


class AgentHarness(abc.ABC):
  """The Agreed Contract that ANY Agent Harness implements to plug into `rrsi_exp`."""

  @property
  @abc.abstractmethod
  def name(self) -> str:
    """Unique harness identifier (e.g. `'terminus-2'`)."""

  @property
  @abc.abstractmethod
  def package_dir(self) -> Path:
    """Root directory of the harness package (e.g. `harnesses/terminus2_base`)."""

  @property
  def default_editable_dir(self) -> Path:
    """Path to the baseline (`H0`) editable components directory inside the harness package."""
    return self.package_dir / "editable"

  @abc.abstractmethod
  def editable_components(self) -> Sequence[EditableComponentSpec]:
    """Declares the editable loci exposed by this harness and their RRSI component mappings."""

  def locus_to_rrsi_component(self) -> dict[str, str]:
    """Returns the strict 1-to-1 mapping `locus_id -> rrsi_component`."""
    return {spec.locus_id: spec.rrsi_component for spec in self.editable_components()}

  @abc.abstractmethod
  def validate_editable_state(self, editable_dir: Path) -> tuple[bool, str]:
    """Validates placeholders, AST/syntax, and structure of `editable_dir` pre-rollout."""

  @abc.abstractmethod
  def serialize_editable_state(self, editable_dir: Path) -> dict[str, Any]:
    """Serializes all editable components in `editable_dir` for the RRSI Proposer & Critic."""

  @abc.abstractmethod
  def apply_edits(
      self,
      parent_editable_dir: Path,
      target_editable_dir: Path,
      proposal: dict[str, Any],
      allowed_loci: Sequence[str],
      max_skills_cap: int = 5,
  ) -> list[str]:
    """Copies `parent_editable_dir` -> `target_editable_dir`, applies `allowed_loci`, and returns `actually_changed_loci`."""

  @abc.abstractmethod
  def revert_locus(
      self,
      candidate_editable_dir: Path,
      parent_editable_dir: Path,
      locus_id: str,
  ) -> None:
    """Reverts a single locus in `candidate_editable_dir` back to `parent_editable_dir`."""

  def compress_locus_for_simplicity(
      self,
      editable_dir: Path,
      locus_id: str,
      pruner_fn: Any,
  ) -> bool:
    """Optional hook allowing RRSI's Simplicity Pruner (`pro`) to compress verbose prompt edits."""
    return False

  @abc.abstractmethod
  def solve(
      self,
      instruction: str,
      sandbox: SandboxEnvironment,
      llm: LLMProvider,
      editable_dir: Path,
      *,
      seed: int | None = None,
      max_turns: int = 60,
      max_trial_tokens: int = 2_500_000,
      max_input_tokens: int = 2_000_000,
      max_output_tokens: int = 500_000,
      task_id: str = "",
      on_step: Any = None,
      timeout_sec: float | None = None,
  ) -> RolloutArtifact:
    """Runs the harness's agent loop inside `sandbox` using `editable_dir` and returns a `RolloutArtifact`."""

  # --- Concrete Shared Helpers on `AgentHarness` ---

  def compute_editable_state_hash(self, editable_dir: Path) -> str:
    """Computes a deterministic SHA-256 hash over all files in `editable_dir`."""
    files_map = self.collect_editable_files_text(editable_dir)
    canonical = json.dumps(files_map, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

  def compute_package_code_hash(self) -> str:
    """Computes a deterministic SHA-256 hash over the harness package's non-editable code."""
    pkg = self.package_dir.resolve()
    def_ed = self.default_editable_dir.resolve()
    code_files: dict[str, str] = {}
    if pkg.exists():
      for p in sorted(pkg.rglob("*.py")):
        if not p.is_file() or "__pycache__" in p.parts:
          continue
        resolved_p = p.resolve()
        if resolved_p == def_ed or resolved_p.is_relative_to(def_ed):
          continue
        rel = resolved_p.relative_to(pkg).as_posix()
        code_files[rel] = resolved_p.read_text(encoding="utf-8", errors="replace")
    canonical = json.dumps(code_files, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

  def clone_editable_dir(self, src_dir: Path, dst_dir: Path) -> Path:
    src_resolved = src_dir.resolve()
    dst_resolved = dst_dir.resolve()
    if src_resolved == dst_resolved:
      return dst_resolved
    if dst_resolved.exists():
      shutil.rmtree(dst_resolved)
    dst_resolved.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_resolved, dst_resolved)
    return dst_resolved

  def collect_editable_files_text(self, editable_dir: Path) -> dict[str, str]:
    """Reads all text files in `editable_dir` (excluding `__pycache__`) mapped by relative POSIX path."""
    root = editable_dir.resolve()
    files: dict[str, str] = {}
    if not root.exists():
      return files
    for path in sorted(root.rglob("*")):
      if not path.is_file():
        continue
      if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
        continue
      rel = path.relative_to(root).as_posix()
      if rel == "state_meta.json":
        continue
      files[rel] = path.read_text(encoding="utf-8", errors="replace")
    return files

  def detect_changed_loci(
      self, parent_editable_dir: Path, candidate_editable_dir: Path
  ) -> list[str]:
    """Detects which declared loci actually changed on disk between `parent` and `candidate`."""
    p_ser = self.serialize_editable_state(parent_editable_dir)
    c_ser = self.serialize_editable_state(candidate_editable_dir)
    changed: list[str] = []
    for spec in self.editable_components():
      p_val = p_ser.get(spec.locus_id)
      c_val = c_ser.get(spec.locus_id)
      if isinstance(p_val, str) and isinstance(c_val, str):
        if p_val.strip() != c_val.strip():
          changed.append(spec.locus_id)
      elif p_val != c_val:
        changed.append(spec.locus_id)
    return changed

  def diff_editable_states(
      self,
      parent_state: HarnessEditableState,
      candidate_state: HarnessEditableState,
  ) -> str:
    """Produces a Git-style unified diff across all files in `editable/`."""
    p_files = self.collect_editable_files_text(parent_state.editable_dir)
    c_files = self.collect_editable_files_text(candidate_state.editable_dir)
    all_rels = sorted(set(p_files.keys()) | set(c_files.keys()))
    chunks: list[str] = []
    for rel in all_rels:
      old_lines = p_files.get(rel, "").splitlines(keepends=True)
      new_lines = c_files.get(rel, "").splitlines(keepends=True)
      if old_lines == new_lines:
        continue
      diff = list(
          difflib.unified_diff(
              old_lines,
              new_lines,
              fromfile=f"{parent_state.version}/editable/{rel}",
              tofile=f"{candidate_state.version}/editable/{rel}",
          )
      )
      if diff:
        chunks.append("".join(diff))
    if not chunks:
      return (
          f"# No editable component differences between "
          f"{parent_state.version} and {candidate_state.version}\n"
      )
    return "\n".join(chunks)


def load_harness_plugin(harness_package_dir: Path) -> AgentHarness:
  """Dynamically loads `<harness_package_dir>/harness.py` and returns its `AgentHarness` instance.

  Any directory containing `harness.py` with `create_harness() -> AgentHarness`
  and an `editable/` subfolder is immediately compatible with `rrsi_exp`.
  """
  pkg_dir = harness_package_dir.resolve()
  entry_file = pkg_dir / "harness.py"
  if not pkg_dir.exists() or not entry_file.is_file():
    raise FileNotFoundError(
        f"Harness package directory must contain `harness.py`: {pkg_dir}"
    )

  pkg_name = f"_rrsi_harness_pkg_{pkg_dir.name}_{abs(hash(str(pkg_dir))) % 1_000_000}"
  init_file = pkg_dir / "__init__.py"
  if pkg_name not in sys.modules:
    pkg_spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(init_file) if init_file.exists() else str(entry_file),
        submodule_search_locations=[str(pkg_dir)],
    )
    if pkg_spec is None:
      raise ImportError(f"Could not create package spec for {pkg_dir}")
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    sys.modules[pkg_name] = pkg_mod
    if init_file.exists() and pkg_spec.loader is not None:
      pkg_spec.loader.exec_module(pkg_mod)

  mod_name = f"{pkg_name}.harness"
  spec = importlib.util.spec_from_file_location(mod_name, str(entry_file))
  if spec is None or spec.loader is None:
    raise ImportError(f"Could not load harness module from {entry_file}")
  module = importlib.util.module_from_spec(spec)
  sys.modules[mod_name] = module
  spec.loader.exec_module(module)

  factory = getattr(module, "create_harness", None)
  if not callable(factory):
    raise TypeError(
        f"Harness plugin {entry_file} must define `create_harness(package_dir: Path) -> AgentHarness`."
    )
  harness = factory(pkg_dir)
  if not isinstance(harness, AgentHarness):
    raise TypeError(
        f"`create_harness()` in {entry_file} returned {type(harness).__name__}, "
        "which does not subclass `rrsi_exp.contracts.AgentHarness`."
    )
  if not harness.default_editable_dir.is_dir():
    raise FileNotFoundError(
        f"Harness {harness.name!r} is missing its default editable directory: "
        f"{harness.default_editable_dir}"
    )
  return harness
