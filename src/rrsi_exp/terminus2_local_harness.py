"""Dockerized & Local Terminus-2 Agent Harness with Evolvable RRSI Components.

Production-Hardened Implementation (v0.4.0):
1. Exact 54-line `Terminus-2` prompt template (`terminus-json-plain.txt`) with
   unescaped JSON examples and `{skills_section}`, `{instruction}`, and
   `{terminal_state}` placeholders, plus `Terminus-2`'s exact completion
   confirmation message (`{terminal_output}`).
2. Strict template placeholder validator (`validate_prompt_placeholders`) ensuring
   `{instruction}`, `{terminal_state}`, and `{skills_section}` are preserved in
   `system_prompt_template`, `{terminal_output}` in `completion_gate_prompt`,
   and `{history}` in `summarization_prompt`.
3. Workspace path guard (`validate_workspace_inside_runs_dir`) refusing any trial
   workspace that is not strictly inside a `runs/` directory.
4. Isolated Container Lifecycle (Harbor / Terminal-Bench 2 Compatible):
   - Runs as `root` inside the container so real Terminal-Bench 2 / Harbor tasks
     and `test.sh` scripts (`apt-get`, `pip install`, service control) work natively.
   - Respects per-task working directories (`task.workdir`, e.g. `/app` in
     standard Harbor tasks, `/custom-workdir`, or `/workspace`).
   - Uses `docker cp` instead of `-v` host bind mounts so **zero root-owned files
     can ever be created on the host filesystem**.
   - Supports per-task Dockerfiles (`task.dockerfile_path`) and task-provided
     plus harness-evolved skills (`task.skills_dir`).
5. Special `tmux` Key Handling & Command Waiting up to 60 Seconds:
   - Translates special `tmux` key sequences (`C-c`, `C-d`, `C-z`, `Enter`, etc.)
     into non-literal `tmux send-keys` calls (without `-l`), while sending normal
     shell lines literally (`tmux send-keys -l -- <line>`) followed by `Enter`.
   - Waits `min(max(duration, 0.05), 60.0)` seconds per command.
6. Hardened Post-Loop In-Container Verifier:
   - Kills the agent's `tmux` server and all lingering background processes
     (`nohup`, `setsid`, background daemons) by iterating `/proc/[0-9]*` inside
     the container and sending `kill -9` to every PID except PID 1 and the
     cleanup shell `$$` **before** copying `/tests` into the container.
   - Wipes `/logs/verifier` and `/tests` before staging `test.sh` so the agent
     cannot pre-create `/logs/verifier/reward.txt`.
   - Runs `bash /tests/test.sh` inside `task.workdir` with configurable
     `verifier_timeout_sec` (default 900s / 15m) and catches
     `subprocess.TimeoutExpired` cleanly as reward `0.0`.
7. Accurate Error Attribution:
   - External infrastructure errors (`LLMInfrastructureError` after retries:
     HTTP 429/5xx/network failure) set `infra_error=True` and are excluded from
     both arms in the acceptance gate.
   - Harness- or model-induced response validation failures
     (`LLMResponseValidationError`: `MAX_TOKENS` truncation or invalid JSON
     caused by an edited prompt) set `infra_error=False` and are scored as a
     task failure (`passed=False, reward=0.0`).
8. Sandboxed Observation Interceptor:
   - Validates `observation_interceptor_code` via Python `ast` and executes it
     inside a separate isolated `python3 -I` child process with a `2.0s` timeout.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable
import uuid

from rrsi_exp.gemini_tiered_client import (
    GeminiTieredRouter,
    LLMConfigurationError,
    LLMInfrastructureError,
    LLMResponseValidationError,
    ModelTier,
)

# Exact 9-component vocabulary from RRSI (arXiv:2609.24972, Eq. 12 & Eq. 15)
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

# Strict 1-to-1 mapping from the 5 physical Terminus-2 loci to RRSI components.
# Computed exclusively from actually_changed_loci so a candidate can never
# self-report aliases (e.g., claiming "memory" when editing `skills`) to game
# structural novelty nu_t(H').
LOCUS_TO_RRSI_COMPONENT: dict[str, str] = {
    "system_prompt_template": "prompt",
    "completion_gate_prompt": "control_flow",
    "observation_interceptor_code": "output_plumbing",
    "summarization_prompt": "context_mgmt",
    "skills": "skill",
}

RRSI_COMPONENT_TO_LOCUS: dict[str, str] = {
    "prompt": "system_prompt_template",
    "control_flow": "completion_gate_prompt",
    "config": "completion_gate_prompt",
    "output_plumbing": "observation_interceptor_code",
    "context_mgmt": "summarization_prompt",
    "client_tool": "observation_interceptor_code",
    "skill": "skills",
    "memory": "skills",
    "subagent": "summarization_prompt",
}

# Exact Terminus-2 JSON prompt template from Harbor (`terminus-json-plain.txt`)
# with `{{` / `}}` unescaped to single braces and `{skills_section}` placed
# before `Task Description:`.
BASELINE_TERMINUS2_PROMPT_TEMPLATE = """You are an AI assistant tasked with solving command-line tasks in a Linux environment. You will be given a task description and the output from previously executed commands. Your goal is to solve the task by providing batches of shell commands.

Format your response as JSON with the following structure:

{
  "analysis": "Analyze the current state based on the terminal output provided. What do you see? What has been accomplished? What still needs to be done?",
  "plan": "Describe your plan for the next steps. What commands will you run and why? Be specific about what you expect each command to accomplish.",
  "commands": [
    {
      "keystrokes": "ls -la\\n",
      "duration": 0.1
    },
    {
      "keystrokes": "cd project\\n",
      "duration": 0.1
    }
  ],
  "task_complete": true
}

Required fields:
- "analysis": Your analysis of the current situation
- "plan": Your plan for the next steps
- "commands": Array of command objects to execute

Optional fields:
- "task_complete": Boolean indicating if the task is complete (defaults to false if not present)

Command object structure:
- "keystrokes": String containing the exact keystrokes to send to the terminal
- "duration": Number of seconds to wait for the command to complete before the next command will be executed (defaults to 1.0 if not present)

IMPORTANT: The text inside "keystrokes" will be used completely verbatim as keystrokes. Write commands exactly as you want them executed in bash.
- Most commands should end with a newline character (\\n) to cause them to execute
- For special key sequences, use tmux-style key names:
  - C-c for Ctrl+C (interrupt)
  - C-d for Ctrl+D (EOF)

The "duration" attribute specifies the number of seconds to wait for the command to finish before the next command will be executed.
- On immediate tasks (e.g., cd, ls, echo, cat) set a duration of 0.1 seconds.
- On commands that might take a while (e.g. gcc, find, rustc, python, wget) set an appropriate duration, Nearest 1s, 5s, 10s, etc. NeverWaitMoreThan 60s, prefer to poll instead.
- Do not wait for a command to finish if it is a background process (e.g. sleep 10 &, python3 -m http.server &).

Important notes:
- Each command's keystrokes are sent exactly as specified, including any newlines
- Only set "task_complete": true when you have completely finished the task
- Do not include markdown formatting (like ```json) around your JSON response unless necessary
- Be precise with keystrokes - remember you're controlling a real terminal
{skills_section}
Task Description:
{instruction}

Current terminal state:
{terminal_state}
"""

# Exact completion confirmation prompt from Harbor's `Terminus2._get_completion_confirmation_message`
BASELINE_COMPLETION_GATE_PROMPT = (
    "Current terminal state:\n{terminal_output}\n\n"
    "Are you sure you want to mark the task as complete? This will trigger "
    "your solution to be graded and you won't be able to make any further "
    'corrections. If so, include "task_complete": true in your JSON '
    "response again."
)

BASELINE_SUMMARIZATION_PROMPT = (
    "Summarize the terminal interaction history concisely. Preserve: (1) files "
    "modified, (2) root causes discovered, (3) test/command results, and "
    "(4) remaining subtasks.\n\nHistory:\n{history}"
)

BASELINE_INTERCEPTOR_CODE = """def intercept_observation(terminal_output: str, turn_idx: int) -> str:
    # Baseline passthrough observation plumbing
    return terminal_output
"""

DEFAULT_DOCKER_IMAGE = "rrsi-terminus2-sandbox:latest"

BASE_SANDBOX_DOCKERFILE = """FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
    bash coreutils findutils grep sed gawk tmux python3 python3-pip python3-venv \\
    python3-pytest sqlite3 jq curl git ca-certificates procps psmisc \\
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
"""

FORBIDDEN_AST_CALLS = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
})

FORBIDDEN_AST_MODULES = frozenset({
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "pathlib",
    "ctypes",
    "multiprocessing",
    "threading",
    "signal",
    "pickle",
    "inspect",
    "importlib",
    "builtins",
})

TMUX_SPECIAL_KEYS: frozenset[str] = frozenset({
    "C-c",
    "C-d",
    "C-z",
    "C-l",
    "C-u",
    "C-a",
    "C-e",
    "C-k",
    "C-w",
    "C-r",
    "Enter",
    "C-m",
    "KPEnter",
    "C-j",
    "^M",
    "^J",
    "Escape",
    "BTab",
    "Tab",
    "BSpace",
    "DC",
    "IC",
    "Up",
    "Down",
    "Left",
    "Right",
    "Home",
    "End",
    "PPage",
    "NPage",
})


def is_tmux_special_key(token: str) -> bool:
  """Returns True if `token` is a non-literal tmux key sequence (e.g. `C-c`, `C-d`, `Enter`)."""
  if token in TMUX_SPECIAL_KEYS:
    return True
  if len(token) == 3 and token[:2] in ("C-", "M-") and token[2].isalnum():
    return True
  return False


def validate_workspace_inside_runs_dir(
    workspace_dir: Path, allowed_runs_root: Path | None = None
) -> Path:
  """Ensures a trial workspace is strictly inside a designated `runs/` directory.

  Prevents any trial from executing against the repository root or arbitrary
  user directories.
  """
  resolved = workspace_dir.resolve()
  if allowed_runs_root is not None:
    root_resolved = allowed_runs_root.resolve()
    if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
      raise ValueError(
          f"Workspace path guard violation: workspace_dir={resolved} is not "
          f"strictly inside allowed_runs_root={root_resolved}."
      )
    return resolved

  parts = resolved.parts
  if "runs" not in parts or resolved.name == "runs":
    raise ValueError(
        f"Workspace path guard violation: workspace_dir={resolved} must reside "
        "inside a '.../runs/<trial_name>' subdirectory."
    )
  return resolved


def validate_prompt_placeholders(
    system_prompt_template: str,
    completion_gate_prompt: str,
    summarization_prompt: str,
) -> tuple[bool, str]:
  """Verifies that required placeholders are present across all 3 prompt templates."""
  for req in ("{instruction}", "{terminal_state}", "{skills_section}"):
    if req not in system_prompt_template:
      return (
          False,
          f"system_prompt_template is missing required placeholder {req!r}",
      )
  if "{terminal_output}" not in completion_gate_prompt:
    return (
        False,
        "completion_gate_prompt is missing required placeholder '{terminal_output}'",
    )
  if "{history}" not in summarization_prompt:
    return (
        False,
        "summarization_prompt is missing required placeholder '{history}'",
    )
  return True, "OK"


def validate_interceptor_ast(code_str: str) -> tuple[bool, str]:
  """Validates `observation_interceptor_code` via Python AST before execution."""
  if len(code_str) > 8000:
    return False, "observation_interceptor_code exceeds 8000 characters."
  try:
    tree = ast.parse(code_str)
  except SyntaxError as exc:
    return False, f"SyntaxError in observation_interceptor_code: {exc}"

  has_func = False
  for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "intercept_observation":
      has_func = True
    elif isinstance(node, ast.Import):
      for alias in node.names:
        root_mod = alias.name.split(".")[0]
        if root_mod in FORBIDDEN_AST_MODULES or root_mod not in (
            "re",
            "json",
            "math",
            "collections",
            "itertools",
            "string",
        ):
          return (
              False,
              f"Disallowed import {alias.name!r} in observation_interceptor_code.",
          )
    elif isinstance(node, ast.ImportFrom):
      root_mod = (node.module or "").split(".")[0]
      if root_mod in FORBIDDEN_AST_MODULES or root_mod not in (
          "re",
          "json",
          "math",
          "collections",
          "itertools",
          "string",
      ):
        return (
            False,
            f"Disallowed from-import {node.module!r} in observation_interceptor_code.",
        )
    elif isinstance(node, ast.Call):
      if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_AST_CALLS:
        return (
            False,
            f"Disallowed builtin call {node.func.id!r} in observation_interceptor_code.",
        )
    elif isinstance(node, ast.Attribute):
      if node.attr.startswith("__"):
        return (
            False,
            f"Disallowed dunder attribute {node.attr!r} in observation_interceptor_code.",
        )

  if not has_func:
    return (
        False,
        "observation_interceptor_code must define `def intercept_observation(terminal_output: str, turn_idx: int) -> str:`",
    )
  return True, "OK"


_SUBPROCESS_INTERCEPTOR_DRIVER = """import json, sys

SAFE_BUILTINS = {
    "len": len, "min": min, "max": max, "sum": sum, "sorted": sorted,
    "enumerate": enumerate, "range": range, "str": str, "int": int,
    "float": float, "bool": bool, "list": list, "dict": dict, "set": set,
    "tuple": tuple, "any": any, "all": all, "abs": abs, "round": round,
    "zip": zip, "reversed": reversed, "isinstance": isinstance,
}

payload = json.loads(sys.stdin.read())
code_str = payload["code"]
terminal_output = payload["terminal_output"]
turn_idx = int(payload["turn_idx"])

import re, math, collections, itertools, string
allowed_modules = {
    "re": re, "json": json, "math": math,
    "collections": collections, "itertools": itertools, "string": string,
}
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root in allowed_modules:
        return allowed_modules[root]
    raise ImportError(f"Module {name!r} is blocked in interceptor sandbox")

SAFE_BUILTINS["__import__"] = safe_import
namespace = {"__builtins__": SAFE_BUILTINS}
exec(compile(code_str, "<interceptor>", "exec"), namespace, namespace)
fn = namespace["intercept_observation"]
out = fn(terminal_output, turn_idx)
sys.stdout.write(json.dumps({"result": str(out)}))
"""


@dataclass
class SkillDocument:
  """Represents a reusable `<skill>/SKILL.md` file injected into Terminus-2."""

  name: str
  description: str
  body_markdown: str

  def to_markdown(self) -> str:
    return (
        f"---\nname: {self.name}\ndescription: {self.description}\n---\n\n"
        f"{self.body_markdown.strip()}\n"
    )


@dataclass
class Terminus2HarnessConfig:
  """The Mutable Agent Harness Genome H_t evolved by RRSI."""

  version: str = "H0"
  parent_version: str | None = None
  system_prompt_template: str = BASELINE_TERMINUS2_PROMPT_TEMPLATE
  completion_gate_prompt: str = BASELINE_COMPLETION_GATE_PROMPT
  summarization_prompt: str = BASELINE_SUMMARIZATION_PROMPT
  observation_interceptor_code: str = BASELINE_INTERCEPTOR_CODE
  skills: list[SkillDocument] = field(default_factory=list)
  max_turns: int = 30
  max_Trial_tokens: int = 64000
  summarization_turn_threshold: int = 20
  mutation_summary: str = "Baseline unedited Terminus-2 harness (H0)"
  edited_loci: list[str] = field(default_factory=list)
  edited_components: list[str] = field(default_factory=list)

  def clone(self, new_version: str) -> "Terminus2HarnessConfig":
    cloned = copy.deepcopy(self)
    cloned.parent_version = self.version
    cloned.version = new_version
    cloned.edited_loci = []
    cloned.edited_components = []
    return cloned

  def validate_integrity(self) -> tuple[bool, str]:
    ok_prompt, msg_prompt = validate_prompt_placeholders(
        self.system_prompt_template,
        self.completion_gate_prompt,
        self.summarization_prompt,
    )
    if not ok_prompt:
      return False, msg_prompt
    ok_ast, msg_ast = validate_interceptor_ast(
        self.observation_interceptor_code
    )
    if not ok_ast:
      return False, msg_ast
    return True, "OK"

  def run_interceptor(
      self, terminal_output: str, turn_idx: int, timeout_sec: float = 2.0
  ) -> str:
    """Executes `observation_interceptor_code` inside an isolated child process."""
    if self.observation_interceptor_code.strip() == BASELINE_INTERCEPTOR_CODE.strip():
      return terminal_output
    ok_ast, _ = validate_interceptor_ast(self.observation_interceptor_code)
    if not ok_ast:
      return terminal_output

    payload = json.dumps({
        "code": self.observation_interceptor_code,
        "terminal_output": terminal_output,
        "turn_idx": turn_idx,
    })
    try:
      proc = subprocess.run(
          ["python3", "-I", "-c", _SUBPROCESS_INTERCEPTOR_DRIVER],
          input=payload,
          capture_output=True,
          text=True,
          timeout=timeout_sec,
          env={"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"},
          check=False,
      )
      if proc.returncode != 0:
        return terminal_output
      parsed = json.loads(proc.stdout)
      return str(parsed.get("result", terminal_output))
    except (subprocess.TimeoutExpired, Exception):
      return terminal_output

  def render_skills_section(
      self,
      skills_base_dir: str = "/workspace/.skills",
      extra_skills: list[SkillDocument] | None = None,
  ) -> str:
    all_skills = list(extra_skills or []) + list(self.skills)
    if not all_skills:
      return ""
    base = skills_base_dir.rstrip("/")
    lines = [
        "\nYou have access to the following skills in the environment:",
        "<available_skills>",
    ]
    for skill in all_skills:
      lines.append(
          f"  <skill>\n"
          f"    <name>{skill.name}</name>\n"
          f"    <description>{skill.description}</description>\n"
          f"    <location>{base}/{skill.name}/SKILL.md</location>\n"
          f"  </skill>"
      )
    lines.append("</available_skills>\n")
    return "\n".join(lines)

  def render_prompt(
      self,
      instruction: str,
      terminal_state: str,
      skills_base_dir: str = "/workspace/.skills",
      extra_skills: list[SkillDocument] | None = None,
  ) -> str:
    skills_section = self.render_skills_section(
        skills_base_dir=skills_base_dir, extra_skills=extra_skills
    )
    rendered = self.system_prompt_template
    rendered = rendered.replace("{skills_section}", skills_section)
    rendered = rendered.replace("{instruction}", instruction)
    rendered = rendered.replace("{terminal_state}", terminal_state)
    return rendered

  def total_char_length(self) -> int:
    skill_chars = sum(len(s.to_markdown()) for s in self.skills)
    return (
        len(self.system_prompt_template)
        + len(self.completion_gate_prompt)
        + len(self.summarization_prompt)
        + len(self.observation_interceptor_code)
        + skill_chars
    )

  def to_dict(self) -> dict[str, Any]:
    return {
        "version": self.version,
        "parent_version": self.parent_version,
        "system_prompt_template": self.system_prompt_template,
        "completion_gate_prompt": self.completion_gate_prompt,
        "summarization_prompt": self.summarization_prompt,
        "observation_interceptor_code": self.observation_interceptor_code,
        "skills": [
            {
                "name": s.name,
                "description": s.description,
                "body_markdown": s.body_markdown,
            }
            for s in self.skills
        ],
        "max_turns": self.max_turns,
        "max_trial_tokens": self.max_Trial_tokens,
        "summarization_turn_threshold": self.summarization_turn_threshold,
        "mutation_summary": self.mutation_summary,
        "edited_loci": list(self.edited_loci),
        "edited_components": list(self.edited_components),
    }

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> "Terminus2HarnessConfig":
    skills = [
        SkillDocument(
            name=s["name"],
            description=s["description"],
            body_markdown=s["body_markdown"],
        )
        for s in data.get("skills", [])
    ]
    return cls(
        version=data.get("version", "H0"),
        parent_version=data.get("parent_version"),
        system_prompt_template=data.get(
            "system_prompt_template", BASELINE_TERMINUS2_PROMPT_TEMPLATE
        ),
        completion_gate_prompt=data.get(
            "completion_gate_prompt", BASELINE_COMPLETION_GATE_PROMPT
        ),
        summarization_prompt=data.get(
            "summarization_prompt", BASELINE_SUMMARIZATION_PROMPT
        ),
        observation_interceptor_code=data.get(
            "observation_interceptor_code", BASELINE_INTERCEPTOR_CODE
        ),
        skills=skills,
        max_turns=int(data.get("max_turns", 30)),
        max_Trial_tokens=int(data.get("max_trial_tokens", 64000)),
        summarization_turn_threshold=int(
            data.get("summarization_turn_threshold", 20)
        ),
        mutation_summary=data.get(
            "mutation_summary", "Loaded from checkpoint"
        ),
        edited_loci=list(data.get("edited_loci", [])),
        edited_components=list(data.get("edited_components", [])),
    )


DOCKER_SOCKET_ENV: dict[str, str] = {
    **os.environ,
    "DOCKER_HOST": "unix:///var/run/docker.sock",
}
_CACHED_DOCKER_MODE: str | None = None


def _run_docker_cmd(
    docker_args: list[str],
    timeout: float = 120.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
  """Runs a docker CLI command directly or via `sg docker -c` with DOCKER_HOST."""
  global _CACHED_DOCKER_MODE
  if _CACHED_DOCKER_MODE != "sg_docker":
    try:
      proc = subprocess.run(
          ["docker"] + docker_args,
          env=DOCKER_SOCKET_ENV,
          capture_output=True,
          text=True,
          timeout=timeout,
          check=False,
      )
      if proc.returncode == 0:
        _CACHED_DOCKER_MODE = "direct"
        return proc
      combined_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).lower()
      if (
          "permission denied" not in combined_out
          and "cannot connect to the docker daemon" not in combined_out
      ):
        if check:
          raise RuntimeError(
              f"Docker command failed (rc={proc.returncode}): {' '.join(docker_args)}\n"
              f"stderr: {proc.stderr}"
          )
        return proc
    except FileNotFoundError as exc:
      raise RuntimeError("`docker` binary not found on PATH.") from exc

  quoted = " ".join(shlex.quote(a) for a in ["docker"] + docker_args)
  cmd = f"DOCKER_HOST=unix:///var/run/docker.sock {quoted}"
  proc = subprocess.run(
      ["sg", "docker", "-c", cmd],
      env=DOCKER_SOCKET_ENV,
      capture_output=True,
      text=True,
      timeout=timeout,
      check=False,
  )
  if proc.returncode == 0:
    _CACHED_DOCKER_MODE = "sg_docker"
  if check and proc.returncode != 0:
    raise RuntimeError(
        f"Docker command via sg failed (rc={proc.returncode}): {cmd}\n"
        f"stderr: {proc.stderr}"
    )
  return proc


def is_docker_daemon_available() -> bool:
  try:
    proc = _run_docker_cmd(
        ["info", "--format", "{{.ServerVersion}}"], timeout=10.0, check=False
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())
  except Exception:
    return False


def ensure_docker_sandbox_image(
    image_tag: str = DEFAULT_DOCKER_IMAGE,
    dockerfile_path: Path | None = None,
) -> bool:
  """Ensures the requested Docker image exists locally, building it if needed."""
  inspect_proc = _run_docker_cmd(
      ["image", "inspect", image_tag], timeout=15.0, check=False
  )
  if inspect_proc.returncode == 0:
    return True

  if dockerfile_path is not None and dockerfile_path.exists():
    build_proc = _run_docker_cmd(
        ["build", "-t", image_tag, "-f", str(dockerfile_path), str(dockerfile_path.parent)],
        timeout=600.0,
        check=False,
    )
    return build_proc.returncode == 0

  with tempfile.TemporaryDirectory(prefix="rrsi_docker_build_") as tmpdir:
    Path(tmpdir, "Dockerfile").write_text(BASE_SANDBOX_DOCKERFILE)
    build_proc = _run_docker_cmd(
        ["build", "-t", image_tag, tmpdir], timeout=300.0, check=False
    )
    return build_proc.returncode == 0


class DockerTmuxSession:
  """Executes commands inside an isolated Ubuntu Docker container's `tmux` session.

  Security & Harbor/TB2 Compatibility Guarantees:
  - Runs as `root` inside the container (default for Terminal-Bench 2 / Harbor
    tasks so `apt-get`, `pip install`, and service scripts work identically).
  - Respects per-task `workdir` (e.g., `/app`, `/custom-workdir`, or `/workspace`).
  - Does **NOT** bind-mount any host directory (`-v` is never used). Instead,
    workspace seed files are copied into `workdir` via `docker cp` at setup,
    so zero root-owned files can ever be created on the host filesystem.
  - Supports special `tmux` key sequences (`C-c`, `C-d`, `Enter`, etc.) via
    non-literal `tmux send-keys` (without `-l`) and sleeps `min(duration, 60.0)`
    seconds per command.
  - Kills `tmux` and all background processes (`/proc/[0-9]*` except PID 1 and
    `$$`) and wipes `/logs/verifier` **before** copying `/tests` into the container.
  """

  def __init__(
      self,
      session_name: str,
      workspace_dir: Path,
      image_tag: str = DEFAULT_DOCKER_IMAGE,
      container_user: str = "root",
      workdir: str = "/workspace",
      skills_dir: str | None = None,
      skills_host_dir: Path | None = None,
  ):
    self.session_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_name)
    self.container_name = f"rrsi_sbx_{self.session_name}_{uuid.uuid4().hex[:8]}"
    self.workspace_dir = workspace_dir.resolve()
    self.image_tag = image_tag
    self.container_user = container_user
    self.workdir = workdir or "/workspace"
    self.skills_dir = skills_dir
    self.skills_host_dir = skills_host_dir
    self._started = False

  def start(self) -> None:
    self.workspace_dir.mkdir(parents=True, exist_ok=True)
    _run_docker_cmd(
        ["rm", "-f", self.container_name], timeout=15.0, check=False
    )
    run_args = [
        "run",
        "-d",
        "--rm",
        "--name",
        self.container_name,
        "--label",
        "rrsi_exp=true",
        "--user",
        self.container_user,
        "--memory",
        "2g",
        "--cpus",
        "2",
        "-w",
        self.workdir,
        self.image_tag,
        "sleep",
        "infinity",
    ]
    _run_docker_cmd(run_args, timeout=30.0, check=True)
    self._started = True

    # Ensure workdir exists inside the container and tmux is installed (for raw ubuntu:24.04 task images)
    _run_docker_cmd(
        [
            "exec",
            self.container_name,
            "bash",
            "-c",
            (
                f"mkdir -p {shlex.quote(self.workdir)}; "
                "if ! command -v tmux >/dev/null 2>&1; then "
                "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tmux; "
                "fi"
            ),
        ],
        timeout=120.0,
        check=True,
    )
    if any(self.workspace_dir.iterdir()):
      _run_docker_cmd(
          ["cp", f"{self.workspace_dir}/.", f"{self.container_name}:{self.workdir}/"],
          timeout=30.0,
          check=True,
      )

    if (
        self.skills_dir
        and self.skills_host_dir is not None
        and self.skills_host_dir.exists()
        and any(self.skills_host_dir.iterdir())
    ):
      _run_docker_cmd(
          ["exec", self.container_name, "mkdir", "-p", self.skills_dir],
          timeout=10.0,
          check=True,
      )
      _run_docker_cmd(
          ["cp", f"{self.skills_host_dir}/.", f"{self.container_name}:{self.skills_dir}/"],
          timeout=30.0,
          check=True,
      )

    # Start tmux inside the running container at self.workdir
    _run_docker_cmd(
        [
            "exec",
            self.container_name,
            "tmux",
            "new-session",
            "-d",
            "-s",
            self.session_name,
            "-x",
            "160",
            "-y",
            "45",
            "-c",
            self.workdir,
        ],
        timeout=15.0,
        check=True,
    )
    time.sleep(0.1)

  def send_keystrokes(self, keystrokes: str, duration: float = 0.2) -> None:
    if not self._started:
      raise RuntimeError("DockerTmuxSession has not been started.")

    stripped = keystrokes.strip()
    # If the entire keystroke string is a special tmux key (e.g. "C-c", "C-d", "C-c\n"),
    # send it directly as a tmux key name without `-l` and without a trailing Enter.
    if is_tmux_special_key(stripped):
      _run_docker_cmd(
          [
              "exec",
              self.container_name,
              "tmux",
              "send-keys",
              "-t",
              self.session_name,
              "--",
              stripped,
          ],
          timeout=15.0,
          check=True,
      )
    else:
      lines = keystrokes.split("\n")
      for i, line in enumerate(lines):
        if line:
          if is_tmux_special_key(line.strip()):
            _run_docker_cmd(
                [
                    "exec",
                    self.container_name,
                    "tmux",
                    "send-keys",
                    "-t",
                    self.session_name,
                    "--",
                    line.strip(),
                ],
                timeout=15.0,
                check=True,
            )
          else:
            _run_docker_cmd(
                [
                    "exec",
                    self.container_name,
                    "tmux",
                    "send-keys",
                    "-t",
                    self.session_name,
                    "-l",
                    "--",
                    line,
                ],
                timeout=15.0,
                check=True,
            )
        if i < len(lines) - 1:
          _run_docker_cmd(
              [
                  "exec",
                  self.container_name,
                  "tmux",
                  "send-keys",
                  "-t",
                  self.session_name,
                  "Enter",
              ],
              timeout=15.0,
              check=True,
          )

    wait_sec = min(max(float(duration), 0.05), 60.0)
    time.sleep(wait_sec)

  def capture_pane(self, max_chars: int = 12000) -> str:
    if not self._started:
      return ""
    res = _run_docker_cmd(
        [
            "exec",
            self.container_name,
            "tmux",
            "capture-pane",
            "-t",
            self.session_name,
            "-p",
            "-S",
            "-200",
        ],
        timeout=15.0,
        check=False,
    )
    out = (res.stdout or "").rstrip()
    if len(out) > max_chars:
      out = "...[truncated]...\n" + out[-max_chars:]
    return out

  def run_in_container_verifier(
      self,
      test_sh_script: str,
      extra_test_files: dict[str, str] | None = None,
      timeout_sec: float = 900.0,
  ) -> tuple[bool, float, str]:
    """Copies `/tests` into the container AFTER killing all agent processes and grades."""
    if not self._started:
      raise RuntimeError(
          "Cannot run in-container verifier: container is not running."
      )

    # 1. Kill the agent's tmux server AND all lingering background processes (nohup/setsid)
    #    by iterating /proc/[0-9]* in pure bash (skipping PID 1 and $$), then wipe
    #    /logs/verifier and /tests so any pre-created reward.txt is destroyed.
    _run_docker_cmd(
        [
            "exec",
            self.container_name,
            "bash",
            "-c",
            (
                "tmux kill-server 2>/dev/null || true; "
                "for p in /proc/[0-9]*; do "
                '  pid="${p#/proc/}"; '
                '  if [ "$pid" != "1" ] && [ "$pid" != "$$" ]; then '
                '    kill -9 "$pid" 2>/dev/null || true; '
                "  fi; "
                "done; "
                "rm -rf /logs/verifier /tests && mkdir -p /logs/verifier /tests"
            ),
        ],
        timeout=15.0,
        check=True,
    )

    # 2. Stage pristine verifier files on host temp dir and docker cp into /tests
    with tempfile.TemporaryDirectory(prefix="rrsi_verifier_") as tmpdir:
      tmp_path = Path(tmpdir)
      test_sh_path = tmp_path / "test.sh"
      test_sh_path.write_text(test_sh_script)
      test_sh_path.chmod(0o755)
      if extra_test_files:
        for rel_name, content in extra_test_files.items():
          target = tmp_path / rel_name
          target.parent.mkdir(parents=True, exist_ok=True)
          target.write_text(content)

      _run_docker_cmd(
          ["cp", f"{tmp_path}/.", f"{self.container_name}:/tests/"],
          timeout=30.0,
          check=True,
      )

    # 3. Execute /tests/test.sh inside self.workdir with timeout handling
    try:
      exec_proc = _run_docker_cmd(
          [
              "exec",
              "-w",
              self.workdir,
              self.container_name,
              "bash",
              "/tests/test.sh",
          ],
          timeout=timeout_sec,
          check=False,
      )
    except subprocess.TimeoutExpired:
      return (
          False,
          0.0,
          f"Verifier timed out after {timeout_sec:.1f}s.",
      )

    reward_proc = _run_docker_cmd(
        [
            "exec",
            self.container_name,
            "bash",
            "-c",
            "cat /logs/verifier/reward.txt 2>/dev/null || echo 0.0",
        ],
        timeout=10.0,
        check=False,
    )
    raw_reward_str = (reward_proc.stdout or "0.0").strip().splitlines()[-1]
    try:
      raw_val = float(raw_reward_str)
    except ValueError:
      raw_val = 0.0

    binary_reward = 1.0 if raw_val >= 1.0 else 0.0
    passed = binary_reward == 1.0
    msg = (
        f"rc={exec_proc.returncode}, reward={binary_reward:.1f} "
        f"stdout={exec_proc.stdout.strip()[:200]} "
        f"stderr={exec_proc.stderr.strip()[:200]}"
    )
    return passed, binary_reward, msg

  def close(self) -> None:
    if self._started:
      _run_docker_cmd(
          ["rm", "-f", self.container_name], timeout=15.0, check=False
      )
      self._started = False


class LocalTmuxSession:
  """Fallback local `/usr/bin/tmux` session for unit tests when Docker is disabled."""

  def __init__(self, session_name: str, workspace_dir: Path):
    self.session_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_name)
    self.workspace_dir = workspace_dir.resolve()
    self._socket_dir = Path(tempfile.mkdtemp(prefix="rrsi_tmux_sock_"))
    self._socket_dir.chmod(0o700)
    self._socket_path = str(self._socket_dir / "tmux.sock")
    self._started = False

  def start(self) -> None:
    self.workspace_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["/usr/bin/tmux", "-S", self._socket_path, "kill-session", "-t", self.session_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    subprocess.run(
        [
            "/usr/bin/tmux",
            "-S",
            self._socket_path,
            "new-session",
            "-d",
            "-s",
            self.session_name,
            "-x",
            "160",
            "-y",
            "45",
            "-c",
            str(self.workspace_dir),
            "/bin/bash",
            "--norc",
            "--noprofile",
        ],
        check=True,
    )
    self._started = True
    time.sleep(0.08)

  def send_keystrokes(self, keystrokes: str, duration: float = 0.2) -> None:
    stripped = keystrokes.strip()
    if is_tmux_special_key(stripped):
      subprocess.run(
          [
              "/usr/bin/tmux",
              "-S",
              self._socket_path,
              "send-keys",
              "-t",
              self.session_name,
              "--",
              stripped,
          ],
          check=True,
      )
    else:
      lines = keystrokes.split("\n")
      for i, line in enumerate(lines):
        if line:
          if is_tmux_special_key(line.strip()):
            subprocess.run(
                [
                    "/usr/bin/tmux",
                    "-S",
                    self._socket_path,
                    "send-keys",
                    "-t",
                    self.session_name,
                    "--",
                    line.strip(),
                ],
                check=True,
            )
          else:
            subprocess.run(
                [
                    "/usr/bin/tmux",
                    "-S",
                    self._socket_path,
                    "send-keys",
                    "-t",
                    self.session_name,
                    "-l",
                    "--",
                    line,
                ],
                check=True,
            )
        if i < len(lines) - 1:
          subprocess.run(
              [
                  "/usr/bin/tmux",
                  "-S",
                  self._socket_path,
                  "send-keys",
                  "-t",
                  self.session_name,
                  "Enter",
              ],
              check=True,
          )

    wait_sec = min(max(float(duration), 0.05), 60.0)
    time.sleep(wait_sec)

  def capture_pane(self, max_chars: int = 12000) -> str:
    res = subprocess.run(
        [
            "/usr/bin/tmux",
            "-S",
            self._socket_path,
            "capture-pane",
            "-t",
            self.session_name,
            "-p",
            "-S",
            "-200",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (res.stdout or "").rstrip()
    if len(out) > max_chars:
      out = "...[truncated]...\n" + out[-max_chars:]
    return out

  def run_in_container_verifier(
      self,
      test_sh_script: str,
      extra_test_files: dict[str, str] | None = None,
      timeout_sec: float = 900.0,
  ) -> tuple[bool, float, str]:
    """Host-fallback verifier used only in unit tests (`--allow-host-fallback`)."""
    if self._started:
      subprocess.run(
          ["/usr/bin/tmux", "-S", self._socket_path, "kill-server"],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          check=False,
      )
      self._started = False

    with tempfile.TemporaryDirectory(prefix="rrsi_local_verifier_") as tmpdir:
      tmp_path = Path(tmpdir)
      tests_dir = tmp_path / "tests"
      logs_dir = tmp_path / "logs" / "verifier"
      tests_dir.mkdir(parents=True, exist_ok=True)
      logs_dir.mkdir(parents=True, exist_ok=True)
      if extra_test_files:
        for rel_name, content in extra_test_files.items():
          target = tests_dir / rel_name
          target.parent.mkdir(parents=True, exist_ok=True)
          target.write_text(content)
      patched_script = re.sub(
          r"(?<![\w/])/logs/verifier\b", str(logs_dir), test_sh_script
      )
      patched_script = re.sub(
          r"(?<![\w/])/tests/", f"{tests_dir}/", patched_script
      )
      test_sh = tests_dir / "test.sh"
      test_sh.write_text(patched_script)
      test_sh.chmod(0o755)
      try:
        proc = subprocess.run(
            ["bash", str(test_sh)],
            cwd=str(self.workspace_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
      except subprocess.TimeoutExpired:
        return False, 0.0, f"Verifier timed out after {timeout_sec:.1f}s."

      reward_file = logs_dir / "reward.txt"
      raw_val = 0.0
      if reward_file.exists():
        try:
          raw_val = float(reward_file.read_text().strip().splitlines()[-1])
        except ValueError:
          raw_val = 0.0
      binary_reward = 1.0 if raw_val >= 1.0 else 0.0
      return (
          binary_reward == 1.0,
          binary_reward,
          f"rc={proc.returncode}, reward={binary_reward:.1f}",
      )

  def close(self) -> None:
    if self._started:
      subprocess.run(
          ["/usr/bin/tmux", "-S", self._socket_path, "kill-server"],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.DEVNULL,
          check=False,
      )
      self._started = False
    shutil.rmtree(self._socket_dir, ignore_errors=True)


@dataclass
class TerminalBenchTask:
  """A terminal benchmark task with binary `{0.0, 1.0}` post-loop verification."""

  task_id: str
  instruction: str
  setup_fn: Callable[[Path], None]
  verifier_test_sh: str
  verifier_extra_files: dict[str, str] = field(default_factory=dict)
  split: str = "train"  # "evolve", "train", "selection", or "test"
  forbidden_leak_tokens: list[str] = field(default_factory=list)
  docker_image: str = DEFAULT_DOCKER_IMAGE
  dockerfile_path: Path | None = None
  workdir: str = "/workspace"
  skills_dir: str | None = None
  task_skills: list[SkillDocument] = field(default_factory=list)
  verifier_timeout_sec: float = 900.0
  agent_timeout_sec: float = 900.0


@dataclass
class TrajectoryStep:
  """Single interaction step in a Terminus-2 trajectory."""

  turn_idx: int
  raw_terminal_output: str
  intercepted_terminal_output: str
  model_response_json: dict[str, Any]
  commands_executed: list[dict[str, Any]]
  tokens_used: int


@dataclass
class TrajectoryRecord:
  """Complete episode record for a `(task_id, harness_version, seed)` trial."""

  task_id: str
  harness_version: str
  seed: int
  passed: bool
  reward: float  # Strictly binary 0.0 or 1.0
  verification_message: str
  total_turns: int
  policy_tokens: int
  summarizer_tokens: int
  total_tokens: int
  steps: list[TrajectoryStep] = field(default_factory=list)
  premature_completion_attempts: int = 0
  infra_error: bool = False
  infra_error_message: str = ""
  hit_token_cap: bool = False


class Terminus2LocalRunner:
  """Executes `Terminus2HarnessConfig` rollouts inside isolated Docker containers."""

  def __init__(
      self,
      router: GeminiTieredRouter,
      rollout_tier: ModelTier = "flash",
      use_docker: bool = True,
      allow_host_fallback: bool = False,
      docker_image: str = DEFAULT_DOCKER_IMAGE,
      allowed_runs_root: Path | None = None,
  ):
    self.router = router
    self.rollout_tier = rollout_tier
    self.docker_image = docker_image
    self.allow_host_fallback = allow_host_fallback
    self.allowed_runs_root = allowed_runs_root

    if use_docker:
      if is_docker_daemon_available() and ensure_docker_sandbox_image(docker_image):
        self.use_docker = True
      elif allow_host_fallback:
        self.use_docker = False
      else:
        raise RuntimeError(
            "Docker daemon or sandbox image is unavailable and "
            "allow_host_fallback=False. Start Docker or pass allow_host_fallback=True "
            "for unit tests."
        )
    else:
      if not allow_host_fallback:
        raise RuntimeError(
            "Refusing to run host tmux without allow_host_fallback=True."
        )
      self.use_docker = False

  def run_trial(
      self,
      harness: Terminus2HarnessConfig,
      task: TerminalBenchTask,
      workspace_dir: Path,
      seed: int = 0,
  ) -> TrajectoryRecord:
    """Runs a single isolated trial of `harness` on `task` with seed `seed`."""
    # 1. Enforce workspace path guard before touching disk
    workspace_dir = validate_workspace_inside_runs_dir(
        workspace_dir, self.allowed_runs_root
    )
    if workspace_dir.exists():
      shutil.rmtree(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)

    # 2. Populate ONLY task setup files and skills (NO verifier files!)
    task.setup_fn(workspace_dir)
    effective_workdir = (task.workdir or "/workspace").rstrip("/") or "/"
    effective_skills_dir = (
        task.skills_dir
        if task.skills_dir
        else f"{effective_workdir}/.skills"
    )
    all_trial_skills = list(task.task_skills) + list(harness.skills)
    skills_staging_dir: Path | None = None
    if all_trial_skills:
      # Materialize skills in workspace_dir/.skills for local access and also stage
      # for task.skills_dir (e.g. /skills in Harbor hello-skills) inside container
      skills_root = workspace_dir / ".skills"
      for skill in all_trial_skills:
        s_dir = skills_root / skill.name
        s_dir.mkdir(parents=True, exist_ok=True)
        (s_dir / "SKILL.md").write_text(skill.to_markdown())
      skills_staging_dir = skills_root

    session_id = f"rrsi_{task.task_id}_{harness.version}_s{seed}"
    task_image = task.docker_image or self.docker_image
    if self.use_docker and task.dockerfile_path is not None:
      ensure_docker_sandbox_image(task_image, task.dockerfile_path)

    tmux: DockerTmuxSession | LocalTmuxSession
    if self.use_docker:
      tmux = DockerTmuxSession(
          session_name=session_id,
          workspace_dir=workspace_dir,
          image_tag=task_image,
          workdir=effective_workdir,
          skills_dir=effective_skills_dir,
          skills_host_dir=skills_staging_dir,
      )
    else:
      tmux = LocalTmuxSession(
          session_name=session_id, workspace_dir=workspace_dir
      )

    steps: list[TrajectoryStep] = []
    policy_tokens = 0
    summarizer_tokens = 0
    pending_completion = False
    premature_attempts = 0
    history_summary = ""
    infra_error = False
    infra_error_msg = ""
    model_validation_failed = False
    model_validation_msg = ""
    hit_token_cap = False
    passed = False
    reward = 0.0
    verify_msg = "Not verified"

    try:
      tmux.start()
      for turn_idx in range(1, harness.max_turns + 1):
        if policy_tokens >= harness.max_Trial_tokens:
          hit_token_cap = True
          break

        raw_pane = tmux.capture_pane()
        intercepted_pane = harness.run_interceptor(raw_pane, turn_idx)

        if (
            turn_idx == harness.summarization_turn_threshold
            and len(steps) >= 3
            and not history_summary
        ):
          hist_blob = "\n".join(
              f"Turn {s.turn_idx}: plan={s.model_response_json.get('plan', '')} "
              f"cmds={[c.get('keystrokes', '').strip() for c in s.commands_executed]}"
              for s in steps
          )
          sum_prompt = harness.summarization_prompt.replace(
              "{history}", hist_blob
          )
          try:
            sum_res = self.router.generate(
                tier="flash",
                prompt=sum_prompt,
                temperature=0.1,
                json_mode=False,
                seed=seed + turn_idx,
                call_tag=f"summarize:{task.task_id}:{harness.version}:s{seed}",
            )
            summarizer_tokens += sum_res.total_tokens
            history_summary = f"[Context Summary]: {sum_res.content}\n\n"
          except LLMConfigurationError:
            raise
          except LLMInfrastructureError as exc:
            # External infrastructure error (HTTP 429/5xx/network timeout): exclude pair
            infra_error = True
            infra_error_msg = f"Summarizer infra error: {exc}"
            break
          except LLMResponseValidationError as exc:
            # Harness/model-induced validation failure (e.g. MAX_TOKENS): score as 0.0
            model_validation_failed = True
            model_validation_msg = f"Summarizer validation failure (scored 0.0): {exc}"
            break

        effective_terminal_state = history_summary + intercepted_pane
        if pending_completion:
          gate_text = harness.completion_gate_prompt.replace(
              "{terminal_output}", intercepted_pane
          )
          effective_terminal_state = (
              f"{effective_terminal_state}\n\n"
              f"[HARNESS COMPLETION VERIFICATION GATE]:\n{gate_text}"
          )

        full_prompt = harness.render_prompt(
            instruction=task.instruction,
            terminal_state=effective_terminal_state,
            skills_base_dir=effective_skills_dir,
            extra_skills=task.task_skills,
        )

        try:
          llm_res = self.router.generate(
              tier=self.rollout_tier,
              prompt=full_prompt,
              temperature=0.1,
              json_mode=True,
              required_json_keys=("analysis", "plan", "commands"),
              seed=seed * 100 + turn_idx,
              call_tag=f"rollout:{task.task_id}:{harness.version}:s{seed}:t{turn_idx}",
          )
        except LLMConfigurationError:
          # Never swallow configuration errors (HTTP 400/401/403/404)
          raise
        except LLMInfrastructureError as exc:
          # External infrastructure error (HTTP 429/5xx/network timeout): exclude pair
          infra_error = True
          infra_error_msg = f"Rollout LLM infra error at turn {turn_idx}: {exc}"
          break
        except LLMResponseValidationError as exc:
          # Harness/model-induced validation failure (MAX_TOKENS or invalid JSON): score as 0.0
          model_validation_failed = True
          model_validation_msg = (
              f"Rollout validation failure at turn {turn_idx} (scored 0.0): {exc}"
          )
          break

        policy_tokens += llm_res.total_tokens
        parsed = llm_res.parsed_json or {}
        commands = parsed.get("commands", [])
        if not isinstance(commands, list):
          commands = []
        task_complete = bool(parsed.get("task_complete", False))

        executed_cmds: list[dict[str, Any]] = []
        for cmd_obj in commands:
          if not isinstance(cmd_obj, dict):
            continue
          ks = str(cmd_obj.get("keystrokes", ""))
          dur = float(cmd_obj.get("duration", 0.2))
          if ks:
            tmux.send_keystrokes(ks, duration=dur)
            executed_cmds.append({"keystrokes": ks, "duration": dur})

        steps.append(
            TrajectoryStep(
                turn_idx=turn_idx,
                raw_terminal_output=raw_pane,
                intercepted_terminal_output=intercepted_pane,
                model_response_json=parsed,
                commands_executed=executed_cmds,
                tokens_used=llm_res.total_tokens,
            )
        )

        if task_complete:
          if not pending_completion:
            pending_completion = True
          else:
            break
        else:
          if pending_completion:
            premature_attempts += 1
          pending_completion = False

      # 3. Post-Loop Verification: runs inside the container ONLY after agent loop stops
      if infra_error:
        passed, reward, verify_msg = False, 0.0, f"INFRA_ERROR: {infra_error_msg}"
      elif model_validation_failed:
        passed, reward, verify_msg = (
            False,
            0.0,
            f"MODEL_VALIDATION_FAILURE: {model_validation_msg}",
        )
      else:
        passed, reward, verify_msg = tmux.run_in_container_verifier(
            test_sh_script=task.verifier_test_sh,
            extra_test_files=task.verifier_extra_files,
            timeout_sec=task.verifier_timeout_sec,
        )

    finally:
      tmux.close()

    record = TrajectoryRecord(
        task_id=task.task_id,
        harness_version=harness.version,
        seed=seed,
        passed=passed,
        reward=1.0 if passed else 0.0,
        verification_message=verify_msg,
        total_turns=len(steps),
        policy_tokens=policy_tokens,
        summarizer_tokens=summarizer_tokens,
        total_tokens=policy_tokens + summarizer_tokens,
        steps=steps,
        premature_completion_attempts=premature_attempts,
        infra_error=infra_error,
        infra_error_message=infra_error_msg,
        hit_token_cap=hit_token_cap,
    )
    (workspace_dir / "trajectory.json").write_text(
        json.dumps(
            {
                "task_id": record.task_id,
                "harness_version": record.harness_version,
                "seed": record.seed,
                "passed": record.passed,
                "reward": record.reward,
                "verification_message": record.verification_message,
                "total_turns": record.total_turns,
                "policy_tokens": record.policy_tokens,
                "summarizer_tokens": record.summarizer_tokens,
                "total_tokens": record.total_tokens,
                "premature_completion_attempts": (
                    record.premature_completion_attempts
                ),
                "infra_error": record.infra_error,
                "infra_error_message": record.infra_error_message,
                "hit_token_cap": record.hit_token_cap,
                "steps": [
                    {
                        "turn_idx": s.turn_idx,
                        "intercepted_terminal_output": (
                            s.intercepted_terminal_output
                        ),
                        "model_response_json": s.model_response_json,
                        "commands_executed": s.commands_executed,
                        "tokens_used": s.tokens_used,
                    }
                    for s in record.steps
                ],
            },
            indent=2,
        )
    )
    return record
