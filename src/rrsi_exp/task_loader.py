"""Canonical RRSI Task Format & Loader (`task_loader.py`).

Defines ONE clean, self-contained task directory format for RRSI experiments:

  <task_id>/
  ├── task.json          # Metadata: task_id, workdir, docker_image, timeouts, leak_tokens
  ├── instruction.md     # Problem description handed to `harness.solve(...)`
  ├── workspace/         # Optional initial files staged into `workdir` before rollout
  ├── environment/       # Optional isolated Docker build context (`environment/Dockerfile`)
  ├── Dockerfile         # Optional root Dockerfile (if `environment/Dockerfile` not used)
  └── tests/
      └── verify.sh      # Post-rollout test script (or `test.sh` via `verify_script` in `task.json`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Sequence

IGNORED_TASK_DIR_NAMES = frozenset({
    "template_task",
    "_template_task",
    "__pycache__",
})


@dataclass(frozen=True)
class TaskSpec:
  """Normalized specification for a single RRSI benchmark task."""

  task_id: str
  instruction: str
  task_dir: Path
  tests_dir: Path
  verify_script: Path
  workdir: str = "/workspace"
  docker_image: str | None = None
  workspace_dir: Path | None = None
  dockerfile_path: Path | None = None
  timeout_sec: int = 600
  verifier_timeout_sec: int = 300
  memory_mb: int = 2048
  difficulty: str = ""
  category: str = ""
  leak_tokens: tuple[str, ...] = field(default_factory=tuple)


def load_task(task_dir: Path, use_custom_dockerfile: bool = True) -> TaskSpec:
  """Loads and validates a single canonical RRSI task directory."""
  tdir = task_dir.resolve()
  if not tdir.is_dir():
    raise FileNotFoundError(f"Task directory does not exist: {tdir}")

  task_json_path = tdir / "task.json"
  if not task_json_path.is_file():
    raise ValueError(
        f"Invalid RRSI task {tdir}: missing required `task.json` "
        "(see `local_bench_rsi/template_task/`)."
    )

  meta = json.loads(task_json_path.read_text(encoding="utf-8"))
  if not isinstance(meta, dict):
    raise ValueError(f"`task.json` in {tdir} must be a JSON object.")

  instruction_path = tdir / "instruction.md"
  if not instruction_path.is_file():
    raise ValueError(
        f"Invalid RRSI task {tdir}: missing required `instruction.md`."
    )
  instruction = instruction_path.read_text(encoding="utf-8").strip()
  if not instruction:
    raise ValueError(f"Invalid RRSI task {tdir}: `instruction.md` is empty.")

  tests_dir = tdir / "tests"
  raw_verify_rel = str(meta.get("verify_script", "")).strip()
  if raw_verify_rel:
    verify_script = (tdir / raw_verify_rel).resolve()
  elif (tests_dir / "verify.sh").is_file():
    verify_script = tests_dir / "verify.sh"
  elif (tests_dir / "test.sh").is_file():
    verify_script = tests_dir / "test.sh"
  else:
    verify_script = tests_dir / "verify.sh"

  if not verify_script.is_file():
    raise ValueError(
        f"Invalid RRSI task {tdir}: missing required verifier script `{verify_script.relative_to(tdir)}`."
    )

  workspace_dir = tdir / "workspace"
  resolved_ws = workspace_dir if workspace_dir.is_dir() else None

  env_df = tdir / "environment" / "Dockerfile"
  root_df = tdir / "Dockerfile"
  resolved_df: Path | None = None
  if use_custom_dockerfile:
    if env_df.is_file():
      resolved_df = env_df
    elif root_df.is_file():
      resolved_df = root_df

  raw_docker_img = str(meta.get("docker_image") or "").strip()
  resolved_docker_img = (
      raw_docker_img if (use_custom_dockerfile and raw_docker_img) else None
  )

  raw_leak = meta.get("leak_tokens", [])
  leak_tokens = tuple(
      str(tok).strip()
      for tok in raw_leak
      if isinstance(tok, str) and str(tok).strip()
  )

  return TaskSpec(
      task_id=str(meta.get("task_id") or tdir.name).strip(),
      instruction=instruction,
      task_dir=tdir,
      tests_dir=tests_dir,
      verify_script=verify_script,
      workdir=str(meta.get("workdir") or "/workspace").strip(),
      docker_image=resolved_docker_img,
      workspace_dir=resolved_ws,
      dockerfile_path=resolved_df,
      timeout_sec=max(30, int(meta.get("timeout_sec", 600))),
      verifier_timeout_sec=max(30, int(meta.get("verifier_timeout_sec", 300))),
      memory_mb=max(512, int(meta.get("memory_mb", 2048))),
      difficulty=str(meta.get("difficulty") or "").strip(),
      category=str(meta.get("category") or "").strip(),
      leak_tokens=leak_tokens,
  )


def load_tasks_from_dir(
    root_dir: Path,
    *,
    task_ids: Sequence[str] | None = None,
    use_custom_dockerfile: bool = True,
) -> list[TaskSpec]:
  """Discovers and loads all canonical RRSI tasks inside `root_dir`."""
  root = root_dir.resolve()
  if not root.is_dir():
    return []

  if (root / "task.json").is_file() and (root / "instruction.md").is_file():
    single = load_task(root, use_custom_dockerfile=use_custom_dockerfile)
    if task_ids and single.task_id not in set(task_ids):
      return []
    return [single]

  wanted = set(task_ids) if task_ids else None
  tasks: list[TaskSpec] = []
  for child in sorted(root.iterdir()):
    if not child.is_dir():
      continue
    if child.name.startswith(".") or child.name in IGNORED_TASK_DIR_NAMES:
      continue
    if not (child / "task.json").is_file():
      continue
    spec = load_task(child, use_custom_dockerfile=use_custom_dockerfile)
    if wanted is not None and spec.task_id not in wanted:
      continue
    tasks.append(spec)
  return tasks
