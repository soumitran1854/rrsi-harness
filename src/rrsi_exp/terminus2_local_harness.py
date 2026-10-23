"""Terminus-2 Agent Harness Runner with Evolvable RRSI Loci & In-Container Verification.

Faithfully mirrors Harbor's `//third_party/py/harbor/agents/terminus_2/terminus_2.py`
and `tmux_session.py` while exposing the 5 mutable harness loci targeted by
RRSI (arXiv:2609.24972) and AIDE^2 (arXiv:2609.26457):
  H = (P_sys, P_gate, P_sum, Phi_obs, S_skills)

Security & Realism Hardening (Remediation of Opus 5.5 Audit):
1. Unescaped JSON braces in `BASELINE_TERMINUS2_PROMPT_TEMPLATE`.
2. Fail-closed Docker requirement (`require_docker=True` by default).
3. Containers run with `--user $(id -u):$(id -g)`, `sleep infinity`, UUID names,
   `--label rrsi.managed=true`, checked `docker exec` return codes, and
   `session.start()` inside `try/finally`.
4. Task verification runs **inside the container** *after* the agent loop finishes:
   `/tests/test.sh` and `verifier_files` are copied into `/tests` only after the
   agent stops, preventing test tampering and never executing agent code on the host.
   Rewards are strictly binary `{0.0, 1.0}`.
5. `observation_interceptor_code` is AST-validated against forbidden imports/builtins
   and executed in an isolated child subprocess (`python -I`) with a 2.0s timeout.
6. Context summarization triggers on token threshold (`summarization_token_threshold`)
   and preserves the initial task instruction, JSON schema spec, and `<available_skills>`.
7. Incremental + middle-truncated terminal observations (`max_observation_chars=16000`),
   realistic turn/duration limits (`max_turns=25`, `max_Wait=60s`), and hard
   per-trial token budget enforcement.
"""

from __future__ import annotations

import ast
import base64
import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Callable
import uuid

from rrsi_exp.gemini_tiered_client import (
    GeminiTieredRouter,
    LLMInfrastructureError,
    LLMResponseValidationError,
    ModelTier,
)


class ContainerExecutionError(RuntimeError):
  """Raised when a Docker container command fails or the container dies."""


# Exact baseline template from `harbor/agents/terminus_2/templates/terminus-json-plain.txt`
# Note: Uses single `{` and `}` for JSON examples because `.replace()` is used for
# `{instruction}` and `{terminal_state}` substitution.
BASELINE_TERMINUS2_PROMPT_TEMPLATE = """You are an AI assistant tasked with solving command-line tasks in a Linux environment. You will be given a task description and the output from previously executed commands. Your goal is to solve the task by providing batches of shell commands.

Format your response as JSON with the following structure:

{
  "analysis": "Analyze the current state based on the terminal output provided. What do you see? What has been accomplished? What still needs to be done?",
  "plan": "Describe your plan for the next steps. What commands will you run and why? Be specific about what you expect each command to accomplish.",
  "commands": [
    {
      "keystrokes": "ls -la\\n",
      "duration": 0.1
    }
  ],
  "task_complete": false
}

Required fields:
- "analysis": Your analysis of the current situation
- "plan": Your plan for the next steps
- "commands": Array of command objects to execute

Optional fields:
- "task_complete": Boolean indicating if the task is complete (defaults to false if not present)

IMPORTANT: The text inside "keystrokes" will be used completely verbatim as keystrokes to write to the terminal.
-Most bash commands should end with a newline (\\n) to cause them to execute.
-For special key sequences, use tmux-style escape sequences (e.g. C-c for Ctrl+C).

The "duration" attribute specifies the number of seconds to wait for the command to complete (default: 1.0) before the next command will be executed.
-On immediate tasks (e.g., cd, ls, echo, cat) set a duration of 0.1 seconds.
-On commands that might take a bit longer (e.g. gcc, find, grep, python3) set a duration of 1.0 seconds.
-Never wait longer than 60.0 seconds; prefer polling to waiting where possible.

Be sure toDon't include any text before or after the JSON, as it will make the parsing fail.

Task Description:
{instruction}

Current terminal state:
{terminal_state}
"""

BASELINE_COMPLETION_GATE_PROMPT = (
    "Current terminal screen:\n{terminal_output}\n\n"
    "Are you sure you want to mark the task as complete? "
    "This will trigger your solution to be graded and you won't be able to "
    'make any further corrections. If so, include `"task_complete": true` '
    "in your JSON response again."
)

BASELINE_SUMMARIZATION_PROMPT = (
    "You are a context-compression subagent for a Linux terminal agent. "
    "Summarize the commands attempted so far, key files modified, errors "
    "encountered, and remaining requirements needed to finish the task."
)

BASELINE_STEP_INTERCEPTOR_CODE = """def intercept_observation(output: str, turn: int, history: list[dict]) -> str:
  \"\"\"Baseline identity interceptor (H_0).\"\"\"
  return output
"""

FORBIDDEN_AST_NAMES = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "urllib",
    "http",
    "ctypes",
    "multiprocessing",
    "threading",
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
}

_INTERCEPTOR_WORKER_SCRIPT = """
import json
import sys

payload = json.loads(sys.stdin.read())
code = payload["code"]
output = payload["output"]
turn = payload["turn"]
history = payload["history"]

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "range": range, "reversed": reversed,
    "round": round, "set": set, "slice": slice, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip, "Exception": Exception,
}
ns = {"__builtins__": safe_builtins}
exec(code, ns, ns)
fn = ns.get("intercept_observation")
if not callable(fn):
    sys.stdout.write(json.dumps({"ok": False, "error": "missing callable"}))
else:
    res = str(fn(output, turn, history))
    sys.stdout.write(json.dumps({"ok": True, "result": res}))
"""


@dataclass
class SkillDocument:
  """Represents a `<skill_name>/SKILL.md` file loaded by Terminus-2."""

  name: str
  description: str
  body: str

  def to_markdown(self) -> str:
    return (
        f"---\nname: {self.name}\ndescription: {self.description}\n---\n\n"
        f"{self.body.strip()}\n"
    )


@dataclass
class Terminus2HarnessConfig:
  """The Mutable Agent Harness Genome H_t = (P_sys, P_gate, P_sum, Phi_obs, S_skills)."""

  version: str = "H0"
  parent_version: str | None = None
  system_prompt_template: str = BASELINE_TERMINUS2_PROMPT_TEMPLATE
  completion_gate_prompt: str = BASELINE_COMPLETION_GATE_PROMPT
  summarization_prompt: str = BASELINE_SUMMARIZATION_PROMPT
  observation_interceptor_code: str = BASELINE_STEP_INTERCEPTOR_CODE
  skills: list[SkillDocument] = field(default_factory=list)
  enable_summarize: bool = True
  summarization_token_threshold: int = 12_000
  summarization_turn_threshold: int = 12
  max_turns: int = 20
  max_observation_chars: int = 16_000
  max_trial_tokens: int = 64_000
  mutation_summary: str = "Stock Terminus-2 baseline harness (H0)."

  def clone(
      self, new_version: str, mutation_summary: str
  ) -> Terminus2HarnessConfig:
    cloned = copy.deepcopy(self)
    cloned.parent_version = self.version
    cloned.version = new_version
    cloned.mutation_summary = mutation_summary
    return cloned

  def complexity_measure(self) -> float:
    """Computes structural complexity Omega_comp(H) relative to baseline H0."""
    base_chars = (
        len(BASELINE_TERMINUS2_PROMPT_TEMPLATE)
        + len(BASELINE_COMPLETION_GATE_PROMPT)
        + len(BASELINE_SUMMARIZATION_PROMPT)
        + len(BASELINE_STEP_INTERCEPTOR_CODE)
    )
    current_chars = (
        len(self.system_prompt_template)
        + len(self.completion_gate_prompt)
        + len(self.summarization_prompt)
        + len(self.observation_interceptor_code)
        + sum(len(s.to_markdown()) for s in self.skills)
    )
    extra_chars = max(0, current_chars - base_chars)
    return (extra_chars / 1000.0) + 0.35 * len(self.skills)

  def build_skills_xml(self, workspace_skills_dir: str = "/workspace/.skills") -> str:
    """Replicates `Terminus2._build_skills_section()` XML index format."""
    if not self.skills:
      return ""
    lines = [
        "\nYou have access to the following skills:\n<available_skills>"
    ]
    for s in self.skills:
      loc = f"{workspace_skills_dir}/{s.name}/SKILL.md"
      lines.append("  <skill>")
      lines.append(f"    <name>{s.name}</name>")
      lines.append(f"    <description>{s.description}</description>")
      lines.append(f"    <location>{loc}</location>")
      lines.append("  </skill>")
    lines.append("</available_skills>")
    lines.append(
        "To use a skill, read its full instructions from the skill's "
        "`<location>` path before executing complex steps.\n"
    )
    return "\n".join(lines)


def validate_interceptor_ast(code: str) -> tuple[bool, str]:
  """Static AST validator ensuring `observation_interceptor_code` is safe Python."""
  try:
    tree = ast.parse(code)
  except SyntaxError as exc:
    return False, f"SyntaxError in observation_interceptor_code: {exc}"

  has_fn = False
  for node in ast.walk(tree):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
      return False, "Imports are forbidden inside observation_interceptor_code."
    if isinstance(node, ast.FunctionDef) and node.name == "intercept_observation":
      has_fn = True
      if len(node.args.args) < 3:
        return (
            False,
            "intercept_observation must accept (output, turn, history).",
        )
    if isinstance(node, ast.Name) and node.id in FORBIDDEN_AST_NAMES:
      return (
          False,
          f"Forbidden identifier `{node.id}` in observation_interceptor_code.",
      )
    if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
      return (
          False,
          f"Dunder attribute access `{node.attr}` is forbidden in interceptor.",
      )

  if not has_fn:
    return (
        False,
        "observation_interceptor_code must define `def intercept_observation(output, turn, history):`.",
    )
  return True, "ok"


def validate_harness_integrity(
    harness: Terminus2HarnessConfig,
) -> tuple[bool, str]:
  """Validates required template placeholders and interceptor AST safety."""
  if "{instruction}" not in harness.system_prompt_template:
    return (
        False,
        "system_prompt_template is missing required `{instruction}` placeholder.",
    )
  if "{terminal_state}" not in harness.system_prompt_template:
    return (
        False,
        "system_prompt_template is missing required `{terminal_state}` placeholder.",
    )
  if "{terminal_output}" not in harness.completion_gate_prompt:
    return (
        False,
        "completion_gate_prompt is missing required `{terminal_output}` placeholder.",
    )
  ok_ast, reason = validate_interceptor_ast(
      harness.observation_interceptor_code
  )
  if not ok_ast:
    return False, reason
  return True, "ok"


def run_interceptor(
    code: str,
    output: str,
    turn: int,
    history: list[dict[str, Any]],
    timeout_sec: float = 2.0,
) -> tuple[str, str | None]:
  """Executes `observation_interceptor_code` in an isolated child subprocess."""
  if code.strip() == BASELINE_STEP_INTERCEPTOR_CODE.strip():
    return output, None

  ok_ast, reason = validate_interceptor_ast(code)
  if not ok_ast:
    return output, f"interceptor_ast_blocked: {reason}"

  payload = json.dumps({
      "code": code,
      "output": output,
      "turn": turn,
      "history": history[-5:],
  })
  try:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _INTERCEPTOR_WORKER_SCRIPT],
        input=payload,
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
      err_snip = (proc.stderr or "").strip()[:160]
      return output, f"interceptor_error: rc={proc.returncode} {err_snip}"
    data = json.loads(proc.stdout)
    if not data.get("ok"):
      return output, f"interceptor_error: {data.get('error')}"
    new_output = str(data.get("result", output))
    note = "modified_observation" if new_output != output else None
    return new_output, note
  except subprocess.TimeoutExpired:
    return output, f"interceptor_timeout_after_{timeout_sec}s"
  except Exception as exc:  # pylint: disable=broad-except
    return output, f"interceptor_exception: {exc}"


def truncate_observation(text: str, max_chars: int = 16_000) -> str:
  """Middle-truncates long terminal outputs preserving head and tail context."""
  if len(text) <= max_chars:
    return text
  half = max_chars // 2
  omitted = len(text) - max_chars
  return (
      f"{text[:half]}\n"
      f"... [RRSI Terminus-2 Truncated {omitted} middle characters] ...\n"
      f"{text[-half:]}"
  )


DOCKER_SOCKET_ENV = {
    **os.environ,
    "DOCKER_HOST": "unix:///var/run/docker.sock",
}


def detect_docker_access() -> tuple[bool, str]:
  """Checks whether the Docker daemon is reachable directly or via `sg docker`."""
  if shutil.which("docker") is None:
    return False, "none"
  res = subprocess.run(
      ["docker", "info"],
      env=DOCKER_SOCKET_ENV,
      capture_output=True,
      text=True,
      check=False,
  )
  if res.returncode == 0:
    return True, "direct"
  res_sg = subprocess.run(
      ["sg", "docker", "-c", "DOCKER_HOST=unix:///var/run/docker.sock docker info"],
      env=DOCKER_SOCKET_ENV,
      capture_output=True,
      text=True,
      check=False,
  )
  if res_sg.returncode == 0:
    return True, "sg_docker"
  return False, "none"


def run_docker_cli(
    args: list[str],
    mode: str = "direct",
    check: bool = False,
    timeout: float | None = 60.0,
) -> subprocess.CompletedProcess[str]:
  """Executes a `docker` CLI command directly or wrapped in `sg docker -c`."""
  if mode == "sg_docker":
    quoted = " ".join(shlex.quote(a) for a in ["docker", *args])
    cmd = f"DOCKER_HOST=unix:///var/run/docker.sock {quoted}"
    return subprocess.run(
        ["sg", "docker", "-c", cmd],
        env=DOCKER_SOCKET_ENV,
        capture_output=True,
        text=True,
        check=check,
        timeout=timeout,
    )
  return subprocess.run(
      ["docker", *args],
      env=DOCKER_SOCKET_ENV,
      capture_output=True,
      text=True,
      check=check,
      timeout=timeout,
  )


def cleanup_stale_containers(mode: str = "direct") -> int:
  """Removes any orphaned containers labeled with `rrsi.managed=true`."""
  res = run_docker_cli(
      ["ps", "-aq", "--filter", "label=rrsi.managed=true"],
      mode=mode,
      check=False,
  )
  ids = [line.strip() for line in (res.stdout or "").splitlines() if line.strip()]
  if ids:
    run_docker_cli(["rm", "-f", *ids], mode=mode, check=False)
  return len(ids)


def ensure_rrsi_sandbox_image(
    image_tag: str = "rrsi-terminus2-sandbox:latest",
    mode: str = "direct",
) -> bool:
  """Builds the local Ubuntu 24.04 + tmux + python3 + sqlite3 sandbox image."""
  inspect_res = run_docker_cli(
      ["image", "inspect", image_tag], mode=mode, check=False
  )
  if inspect_res.returncode == 0:
    return True

  build_ctx = Path(f"/tmp/rrsi_docker_build_{os.getuid()}")
  build_ctx.mkdir(parents=True, exist_ok=True)
  dockerfile = (
      "FROM ubuntu:24.04\n"
      "ENV DEBIAN_FRONTEND=noninteractive\n"
      "RUN apt-get update && apt-get install -y --no-install-recommends \\\n"
      "    bash tmux python3 coreutils findutils grep sed gawk git procps sqlite3 \\\n"
      "    && rm -rf /var/lib/apt/lists/*\n"
      "WORKDIR /workspace\n"
  )
  (build_ctx / "Dockerfile").write_text(dockerfile)
  build_res = run_docker_cli(
      ["build", "-t", image_tag, str(build_ctx)],
      mode=mode,
      check=False,
      timeout=300.0,
  )
  return build_res.returncode == 0


class DockerTmuxSession:
  """Executes `Terminus-2` episodes inside an isolated Docker container with `tmux`."""

  def __init__(
      self,
      session_name: str,
      workspace_dir: Path,
      image_tag: str = "rrsi-terminus2-sandbox:latest",
      docker_mode: str = "direct",
      max_observation_chars: int = 16_000,
  ):
    self.session_name = session_name
    self.container_name = f"rrsi-t2-{session_name}"
    self.workspace_dir = workspace_dir.resolve()
    self.image_tag = image_tag
    self.docker_mode = docker_mode
    self.max_observation_chars = max_observation_chars
    self.tmux_available = True
    self._previous_screen: str = ""
    self._started = False

  def start(self) -> None:
    self.workspace_dir.mkdir(parents=True, exist_ok=True)
    run_docker_cli(
        ["rm", "-f", self.container_name], mode=self.docker_mode, check=False
    )
    uid = os.getuid()
    gid = os.getgid()
    start_res = run_docker_cli(
        [
            "run",
            "-d",
            "--rm",
            "--name",
            self.container_name,
            "--label",
            "rrsi.managed=true",
            "--user",
            f"{uid}:{gid}",
            "-e",
            "HOME=/workspace",
            "-e",
            "TERM=xterm-256color",
            "-v",
            f"{self.workspace_dir}:/workspace",
            "-w",
            "/workspace",
            self.image_tag,
            "sleep",
            "infinity",
        ],
        mode=self.docker_mode,
        check=False,
    )
    if start_res.returncode != 0:
      raise ContainerExecutionError(
          f"Failed to start Docker container {self.container_name}: "
          f"{start_res.stderr}"
      )
    self._started = True

    tmux_res = run_docker_cli(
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
            "bash --norc --noprofile",
        ],
        mode=self.docker_mode,
        check=False,
    )
    if tmux_res.returncode != 0:
      raise ContainerExecutionError(
          f"Failed to start tmux session inside {self.container_name}: "
          f"{tmux_res.stderr}"
      )
    time.sleep(0.15)

  def send_commands(self, commands: list[dict[str, Any]]) -> str:
    for cmd in commands:
      keystrokes = str(cmd.get("keystrokes", ""))
      duration = min(max(float(cmd.get("duration", 0.2)), 0.05), 60.0)
      if keystrokes.endswith("\n"):
        line = keystrokes[:-1]
        if line:
          res = run_docker_cli(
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
              mode=self.docker_mode,
              check=False,
          )
          if res.returncode != 0:
            raise ContainerExecutionError(
                f"tmux send-keys failed in {self.container_name}: {res.stderr}"
            )
        res_enter = run_docker_cli(
            [
                "exec",
                self.container_name,
                "tmux",
                "send-keys",
                "-t",
                self.session_name,
                "Enter",
            ],
            mode=self.docker_mode,
            check=False,
        )
        if res_enter.returncode != 0:
          raise ContainerExecutionError(
              f"tmux send-keys Enter failed in {self.container_name}: {res_enter.stderr}"
          )
      elif keystrokes:
        res = run_docker_cli(
            [
                "exec",
                self.container_name,
                "tmux",
                "send-keys",
                "-t",
                self.session_name,
                "--",
                keystrokes,
            ],
            mode=self.docker_mode,
            check=False,
        )
        if res.returncode != 0:
          raise ContainerExecutionError(
              f"tmux send-keys failed in {self.container_name}: {res.stderr}"
          )
      time.sleep(min(duration, 2.0))
    return self.capture_pane()

  def capture_pane(self) -> str:
    res = run_docker_cli(
        [
            "exec",
            self.container_name,
            "tmux",
            "capture-pane",
            "-p",
            "-t",
            self.session_name,
            "-S",
            "-200",
        ],
        mode=self.docker_mode,
        check=False,
    )
    if res.returncode != 0:
      raise ContainerExecutionError(
          f"tmux capture-pane failed in {self.container_name}: {res.stderr}"
      )
    lines = [line.rstrip() for line in res.stdout.splitlines()]
    while lines and not lines[-1]:
      lines.pop()
    current_screen = "\n".join(lines[-90:])
    if self._previous_screen and current_screen.startswith(self._previous_screen):
      delta = current_screen[len(self._previous_screen) :].lstrip("\n")
      combined = (
          f"New output since last turn:\n{delta}\n\n"
          f"Current terminal screen:\n{current_screen[-4000:]}"
          if delta
          else f"Current terminal screen (unchanged):\n{current_screen[-4000:]}"
      )
    else:
      combined = current_screen
    self._previous_screen = current_screen
    return truncate_observation(combined, self.max_observation_chars)

  def run_in_container_verifier(
      self,
      verifier_test_sh: str,
      verifier_files: dict[str, str] | None = None,
      timeout_sec: float = 30.0,
  ) -> tuple[float, str]:
    """Copies `/tests/test.sh` into the container AFTER agent stops and grades."""
    setup_cmd = "mkdir -p /tmp/rrsi_tests /tmp/rrsi_logs/verifier"
    res_mkdir = run_docker_cli(
        ["exec", self.container_name, "bash", "-c", setup_cmd],
        mode=self.docker_mode,
        check=False,
    )
    if res_mkdir.returncode != 0:
      raise ContainerExecutionError(
          f"Failed to create verifier directories in {self.container_name}: "
          f"{res_mkdir.stderr}"
      )

    # Write verifier files into /tmp/rrsi_tests inside container via base64
    all_files = dict(verifier_files or {})
    # Rewrite `/logs/verifier/reward.txt` -> `/tmp/rrsi_logs/verifier/reward.txt`
    # and `/tests/` -> `/tmp/rrsi_tests/` so non-root UID can write without root /
    adapted_sh = verifier_test_sh.replace(
        "/logs/verifier", "/tmp/rrsi_logs/verifier"
    ).replace("/tests", "/tmp/rrsi_tests")
    all_files["test.sh"] = adapted_sh

    for rel_path, content in all_files.items():
      b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
      target = f"/tmp/rrsi_tests/{rel_path}"
      parent = str(Path(target).parent)
      write_cmd = (
          f"mkdir -p {shlex.quote(parent)} && "
          f"echo {shlex.quote(b64)} | base64 -d > {shlex.quote(target)} && "
          f"chmod +x {shlex.quote(target)}"
      )
      w_res = run_docker_cli(
          ["exec", self.container_name, "bash", "-c", write_cmd],
          mode=self.docker_mode,
          check=False,
      )
      if w_res.returncode != 0:
        raise ContainerExecutionError(
            f"Failed to stage verifier file {target}: {w_res.stderr}"
        )

    exec_res = run_docker_cli(
        [
            "exec",
            "-w",
            "/workspace",
            self.container_name,
            "bash",
            "/tmp/rrsi_tests/test.sh",
        ],
        mode=self.docker_mode,
        check=False,
        timeout=timeout_sec,
    )
    reward_res = run_docker_cli(
        [
            "exec",
            self.container_name,
            "cat",
            "/tmp/rrsi_logs/verifier/reward.txt",
        ],
        mode=self.docker_mode,
        check=False,
    )
    raw_reward_txt = (reward_res.stdout or "").strip()
    try:
      val = float(raw_reward_txt.splitlines()[0]) if raw_reward_txt else 0.0
    except ValueError:
      val = 0.0
    # Strict binary pass/fail reward as required by Terminal-Bench 2
    binary_reward = 1.0 if val >= 1.0 else 0.0
    details = (
        f"exit_code={exec_res.returncode} raw_reward={raw_reward_txt!r} "
        f"stdout={exec_res.stdout.strip()[:240]} "
        f"stderr={exec_res.stderr.strip()[:240]}"
    )
    return binary_reward, details

  def kill(self) -> None:
    if self._started:
      run_docker_cli(
          ["rm", "-f", self.container_name],
          mode=self.docker_mode,
          check=False,
      )
      self._started = False


class LocalTmuxSession:
  """Fallback local `/usr/bin/tmux` session used ONLY when `allow_host_fallback=True`."""

  def __init__(
      self,
      session_name: str,
      workspace_dir: Path,
      max_observation_chars: int = 16_000,
  ):
    self.session_name = session_name
    self.workspace_dir = workspace_dir.resolve()
    self.socket_path = Path(f"/tmp/{session_name}.sock")
    self.tmux_available = shutil.which("tmux") is not None
    self.max_observation_chars = max_observation_chars

  def _tmux_cmd(self, *args: str) -> list[str]:
    return ["tmux", "-S", str(self.socket_path), *args]

  def start(self) -> None:
    self.workspace_dir.mkdir(parents=True, exist_ok=True)
    if not self.tmux_available:
      return
    subprocess.run(
        self._tmux_cmd(
            "new-session",
            "-d",
            "-s",
            self.session_name,
            "-x",
            "160",
            "-y",
            "45",
            f"cd {shlex.quote(str(self.workspace_dir))} && bash --norc --noprofile",
        ),
        check=False,
        capture_output=True,
    )
    time.sleep(0.1)

  def send_commands(self, commands: list[dict[str, Any]]) -> str:
    for cmd in commands:
      keystrokes = str(cmd.get("keystrokes", ""))
      duration = min(max(float(cmd.get("duration", 0.2)), 0.05), 5.0)
      if self.tmux_available:
        if keystrokes.endswith("\n"):
          line = keystrokes[:-1]
          if line:
            subprocess.run(
                self._tmux_cmd(
                    "send-keys", "-t", self.session_name, "-l", "--", line
                ),
                check=False,
                capture_output=True,
            )
          subprocess.run(
              self._tmux_cmd("send-keys", "-t", self.session_name, "Enter"),
              check=False,
              capture_output=True,
          )
        elif keystrokes:
          subprocess.run(
              self._tmux_cmd(
                  "send-keys", "-t", self.session_name, "--", keystrokes
              ),
              check=False,
              capture_output=True,
          )
        time.sleep(min(duration, 1.0))
    return self.capture_pane()

  def capture_pane(self) -> str:
    if not self.tmux_available:
      return ""
    res = subprocess.run(
        self._tmux_cmd(
            "capture-pane", "-p", "-t", self.session_name, "-S", "-120"
        ),
        check=False,
        capture_output=True,
        text=True,
    )
    lines = [line.rstrip() for line in res.stdout.splitlines()]
    while lines and not lines[-1]:
      lines.pop()
    return truncate_observation("\n".join(lines[-80:]), self.max_observation_chars)

  def run_in_container_verifier(
      self,
      verifier_test_sh: str,
      verifier_files: dict[str, str] | None = None,
      timeout_sec: float = 30.0,
  ) -> tuple[float, str]:
    """Executes `/tests/test.sh` in an isolated temp dir for host-fallback unit tests."""
    test_root = Path(f"/tmp/rrsi_local_verify_{self.session_name}")
    tests_dir = test_root / "tests"
    logs_dir = test_root / "logs" / "verifier"
    tests_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    try:
      all_files = dict(verifier_files or {})
      adapted_sh = verifier_test_sh.replace(
          "/logs/verifier", str(logs_dir)
      ).replace("/tests", str(tests_dir))
      all_files["test.sh"] = adapted_sh
      for rel_path, content in all_files.items():
        p = tests_dir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        p.chmod(0o755)
      proc = subprocess.run(
          ["bash", str(tests_dir / "test.sh")],
          cwd=str(self.workspace_dir),
          capture_output=True,
          text=True,
          timeout=timeout_sec,
          check=False,
      )
      reward_file = logs_dir / "reward.txt"
      raw_txt = reward_file.read_text().strip() if reward_file.exists() else ""
      try:
        val = float(raw_txt.splitlines()[0]) if raw_txt else 0.0
      except ValueError:
        val = 0.0
      binary_reward = 1.0 if val >= 1.0 else 0.0
      details = (
          f"exit_code={proc.returncode} raw_reward={raw_txt!r} "
          f"stdout={proc.stdout.strip()[:200]} stderr={proc.stderr.strip()[:200]}"
      )
      return binary_reward, details
    finally:
      shutil.rmtree(test_root, ignore_errors=True)

  def kill(self) -> None:
    if self.tmux_available:
      subprocess.run(
          self._tmux_cmd("kill-session", "-t", self.session_name),
          check=False,
          capture_output=True,
      )
    if self.socket_path.exists():
      self.socket_path.unlink(missing_ok=True)


@dataclass
class TerminalBenchTask:
  """A Terminal-Bench 2 style CLI task with isolated post-trial `test.sh` verification."""

  task_id: str
  instruction: str
  setup_files: dict[str, str]
  verifier_test_sh: str = ""
  verifier_files: dict[str, str] = field(default_factory=dict)
  verifier_fn: Callable[[Path], tuple[float, str]] | None = None
  forbidden_leak_tokens: list[str] = field(default_factory=list)


@dataclass
class TrajectoryStep:
  turn: int
  analysis: str
  plan: str
  commands: list[dict[str, Any]]
  task_complete_proposed: bool
  raw_terminal_output: str
  intercepted_terminal_output: str
  interceptor_note: str | None = None
  prompt_tokens: int = 0
  completion_tokens: int = 0


@dataclass
class TrajectoryRecord:
  task_id: str
  harness_version: str
  reward: float
  verifier_details: str
  turns_used: int
  total_policy_tokens: int
  completion_gate_triggered: bool
  summarization_triggered: bool
  infra_error: bool = False
  steps: list[TrajectoryStep] = field(default_factory=list)


class Terminus2LocalRunner:
  """Executes `Terminus2HarnessConfig` episodes on `TerminalBenchTask` instances."""

  def __init__(
      self,
      router: GeminiTieredRouter,
      policy_tier: ModelTier = "flash",
      use_docker: bool = True,
      require_docker: bool = True,
      allow_host_fallback: bool = False,
      docker_image: str = "rrsi-terminus2-sandbox:latest",
      policy_temperature: float = 0.2,
  ):
    self.router = router
    self.policy_tier = policy_tier
    self.docker_image = docker_image
    self.policy_temperature = policy_temperature
    self.require_docker = require_docker
    self.allow_host_fallback = allow_host_fallback

    docker_ok, docker_mode = (
        detect_docker_access() if use_docker else (False, "none")
    )
    self.docker_mode = docker_mode
    if use_docker and docker_ok:
      self.use_docker = ensure_rrsi_sandbox_image(
          image_tag=docker_image, mode=docker_mode
      )
    else:
      self.use_docker = False

    if self.require_docker and not self.use_docker and not self.allow_host_fallback:
      raise RuntimeError(
          "Docker is required (`require_docker=True`) to isolate agent execution "
          "and in-container verification, but the Docker daemon is unreachable."
      )

  def _extract_json_dict(self, raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
      text = fence_match.group(1)
    else:
      brace_start = text.find("{")
      brace_end = text.rfind("}")
      if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        text = text[brace_start : brace_end + 1]
    try:
      data = json.loads(text)
      return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
      return None

  def _reset_workspace_cleanly(self, workspace_dir: Path) -> None:
    """Removes prior workspace files, fixing any root-owned leftovers via Docker."""
    if not workspace_dir.exists():
      workspace_dir.mkdir(parents=True, exist_ok=True)
      return
    try:
      shutil.rmtree(workspace_dir)
    except PermissionError:
      if self.use_docker:
        uid = os.getuid()
        gid = os.getgid()
        run_docker_cli(
            [
                "run",
                "--rm",
                "-v",
                f"{workspace_dir.resolve()}:/workspace",
                self.docker_image,
                "chown",
                "-R",
                f"{uid}:{gid}",
                "/workspace",
            ],
            mode=self.docker_mode,
            check=False,
        )
        shutil.rmtree(workspace_dir)
      else:
        raise
    workspace_dir.mkdir(parents=True, exist_ok=True)

  def run_trial(
      self,
      harness: Terminus2HarnessConfig,
      task: TerminalBenchTask,
      workspace_dir: Path,
      seed: int | None = None,
  ) -> TrajectoryRecord:
    """Runs a full Terminus-2 trial with in-container post-loop verification."""
    self._reset_workspace_cleanly(workspace_dir)

    # 1. Materialize ONLY task setup files into workspace (no verifier tests!)
    for rel_path, content in task.setup_files.items():
      p = workspace_dir / rel_path
      p.parent.mkdir(parents=True, exist_ok=True)
      p.write_text(content)

    # 2. Materialize evolved SKILL.md files into /workspace/.skills/<name>/SKILL.md
    skills_dir = workspace_dir / ".skills"
    for skill in harness.skills:
      s_path = skills_dir / skill.name / "SKILL.md"
      s_path.parent.mkdir(parents=True, exist_ok=True)
      s_path.write_text(skill.to_markdown())

    session_id = f"{harness.version}-{task.task_id[:10]}-{uuid.uuid4().hex[:10]}"
    if self.use_docker:
      session: DockerTmuxSession | LocalTmuxSession = DockerTmuxSession(
          session_name=session_id,
          workspace_dir=workspace_dir,
          image_tag=self.docker_image,
          docker_mode=self.docker_mode,
          max_observation_chars=harness.max_observation_chars,
      )
    else:
      session = LocalTmuxSession(
          session_name=session_id,
          workspace_dir=workspace_dir,
          max_observation_chars=harness.max_observation_chars,
      )

    steps: list[TrajectoryStep] = []
    pending_completion = False
    completion_gate_triggered = False
    summarization_triggered = False
    total_policy_tokens = 0
    cumulative_prompt_tokens = 0
    infra_error = False
    reward = 0.0
    verifier_details = "not_verified"

    try:
      session.start()
      initial_screen = (
          session.capture_pane() or "(empty terminal screen - working dir: /workspace)"
      )
      skills_xml = harness.build_skills_xml("/workspace/.skills")
      augmented_instruction = (
          f"{task.instruction}\n{skills_xml}" if skills_xml else task.instruction
      )

      first_prompt = harness.system_prompt_template.replace(
          "{instruction}", augmented_instruction
      ).replace("{terminal_state}", initial_screen)

      anchor_prompt = harness.system_prompt_template.replace(
          "{instruction}", augmented_instruction
      ).replace(
          "{terminal_state}",
          "(see summarized history and latest terminal output below)",
      )
      messages: list[dict[str, str]] = [{"role": "user", "content": first_prompt}]

      for turn in range(1, harness.max_turns + 1):
        if total_policy_tokens >= harness.max_trial_tokens:
          break

        # Proactive token-threshold (or turn-threshold) context summarization
        # that preserves the anchor instruction, JSON format spec, and skills!
        if (
            harness.enable_summarize
            and not summarization_triggered
            and len(messages) >= 5
            and (
                cumulative_prompt_tokens >= harness.summarization_token_threshold
                or turn == harness.summarization_turn_threshold
            )
        ):
          summarization_triggered = True
          sum_req = [
              *messages,
              {"role": "user", "content": harness.summarization_prompt},
          ]
          sum_res = self.router.generate(
              tier="flash",
              messages=sum_req,
              temperature=0.1,
              json_mode=False,
              seed=seed,
              role_tag="context_summarizer",
          )
          total_policy_tokens += sum_res.total_tokens
          latest_screen = session.capture_pane()
          messages = [
              {"role": "user", "content": anchor_prompt},
              {
                  "role": "assistant",
                  "content": json.dumps({
                      "analysis": f"Context summary up to turn {turn}: {sum_res.content}",
                      "plan": "Continue solving the task from current state.",
                      "commands": [],
                      "task_complete": False,
                  }),
              },
              {
                  "role": "user",
                  "content": (
                      f"[Context Summary]\n{sum_res.content}\n\n"
                      f"Current terminal state:\n{latest_screen}\n\n"
                      "Continue solving the task using the required JSON format."
                  ),
              },
          ]

        call_res = self.router.generate(
            tier=self.policy_tier,
            messages=messages,
            temperature=self.policy_temperature,
            json_mode=False,
            seed=(seed + turn * 1000) if seed is not None else None,
            role_tag=f"policy_turn_{turn}",
        )
        total_policy_tokens += call_res.total_tokens
        cumulative_prompt_tokens = call_res.prompt_tokens
        messages.append({"role": "assistant", "content": call_res.content})

        parsed = self._extract_json_dict(call_res.content)
        if parsed is None:
          messages.append({
              "role": "user",
              "content": (
                  "ERROR: Invalid JSON response. Respond ONLY with a valid JSON "
                  'object containing "analysis", "plan", "commands", and '
                  '"task_complete".'
              ),
          })
          continue

        analysis = str(parsed.get("analysis", ""))
        plan = str(parsed.get("plan", ""))
        commands = parsed.get("commands", [])
        if not isinstance(commands, list):
          commands = []
        task_complete = bool(parsed.get("task_complete", False))

        raw_out = (
            session.send_commands(commands)
            if commands
            else session.capture_pane()
        )
        history_dicts = [
            {
                "turn": s.turn,
                "commands": s.commands,
                "output": s.raw_terminal_output[-400:],
            }
            for s in steps
        ]
        intercepted_out, interceptor_note = run_interceptor(
            harness.observation_interceptor_code,
            raw_out,
            turn,
            history_dicts,
        )

        steps.append(
            TrajectoryStep(
                turn=turn,
                analysis=analysis,
                plan=plan,
                commands=commands,
                task_complete_proposed=task_complete,
                raw_terminal_output=raw_out,
                intercepted_terminal_output=intercepted_out,
                interceptor_note=interceptor_note,
                prompt_tokens=call_res.prompt_tokens,
                completion_tokens=call_res.completion_tokens,
            )
        )

        # Two-step `task_complete` handshake from `Terminus-2`
        if task_complete:
          if pending_completion:
            break
          pending_completion = True
          completion_gate_triggered = True
          gate_msg = harness.completion_gate_prompt.replace(
              "{terminal_output}", intercepted_out
          )
          messages.append({"role": "user", "content": gate_msg})
        else:
          pending_completion = False
          messages.append({
              "role": "user",
              "content": f"New Terminal Output:\n{intercepted_out}",
          })

      # 3. Grade INSIDE the container BEFORE killing the session
      if task.verifier_test_sh:
        reward, verifier_details = session.run_in_container_verifier(
            verifier_test_sh=task.verifier_test_sh,
            verifier_files=task.verifier_files,
        )
      elif task.verifier_fn is not None and not self.use_docker:
        raw_r, verifier_details = task.verifier_fn(workspace_dir)
        reward = 1.0 if raw_r >= 1.0 else 0.0
      else:
        raise ValueError(
            f"Task {task.task_id} must provide `verifier_test_sh` for in-container grading."
        )

    except (LLMInfrastructureError, LLMResponseValidationError, ContainerExecutionError) as err:
      infra_error = True
      reward = 0.0
      verifier_details = f"infra_error: {err}"
    finally:
      session.kill()

    record = TrajectoryRecord(
        task_id=task.task_id,
        harness_version=harness.version,
        reward=reward,
        verifier_details=verifier_details,
        turns_used=len(steps),
        total_policy_tokens=total_policy_tokens,
        completion_gate_triggered=completion_gate_triggered,
        summarization_triggered=summarization_triggered,
        infra_error=infra_error,
        steps=steps,
    )
    (workspace_dir / "trajectory.json").write_text(
        json.dumps(
            {
                "task_id": record.task_id,
                "harness_version": record.harness_version,
                "reward": record.reward,
                "verifier_details": record.verifier_details,
                "turns_used": record.turns_used,
                "total_policy_tokens": record.total_policy_tokens,
                "completion_gate_triggered": record.completion_gate_triggered,
                "summarization_triggered": record.summarization_triggered,
                "infra_error": record.infra_error,
                "seed": seed,
                "steps": [
                    {
                        "turn": s.turn,
                        "analysis": s.analysis,
                        "plan": s.plan,
                        "commands": s.commands,
                        "task_complete_proposed": s.task_complete_proposed,
                        "raw_terminal_output": s.raw_terminal_output,
                        "intercepted_terminal_output": (
                            s.intercepted_terminal_output
                        ),
                        "interceptor_note": s.interceptor_note,
                    }
                    for s in record.steps
                ],
            },
            indent=2,
        )
    )
    return record
