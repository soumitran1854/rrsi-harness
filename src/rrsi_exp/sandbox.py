"""Isolated Sandbox Environments & Post-Rollout Test Verifier (`sandbox.py`).

Responsibilities Owned Strictly by `rrsi_exp` (Outside the Harness):
1. Spin up an isolated container (`DockerSandbox`) with NO host bind mounts (`-v`
   is never used; initial files are staged via `docker cp` so zero root-owned
   files can ever pollute the host).
2. Hand `SandboxEnvironment` (containing ONLY `task/workspace/`, never `tests/`)
   to `harness.solve(...)`.
3. Once `harness.solve(...)` returns its `RolloutArtifact`, terminate any
   lingering background/tmux processes inside the sandbox, copy `task/tests/`
   into `/rrsi_tests`, execute `bash /rrsi_tests/verify.sh`, and record the
   pass/fail score (`1.0` or `0.0`) plus verifier failure logs (`stdout`/`stderr`)
   for RRSI's Proposer!
"""

from __future__ import annotations

from datetime import datetime, timezone
import inspect
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any
import uuid

from rrsi_exp.contracts import (
    AgentHarness,
    ExecResult,
    HarnessEditableState,
    LLMConfigurationError,
    LLMContextOverflowError,
    LLMProvider,
    RolloutStep,
    SandboxEnvironment,
    TrajectoryRecord,
    VerificationOutcome,
    save_trajectory_record,
)
from rrsi_exp.task_loader import TaskSpec

DEFAULT_SANDBOX_IMAGE = "rrsi-terminus2-sandbox:latest"

BASE_SANDBOX_DOCKERFILE = """FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
    bash coreutils findutils grep sed gawk tmux python3 python3-pip python3-venv \\
    python3-pytest sqlite3 jq curl git ca-certificates procps psmisc \\
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
"""

DOCKER_SOCKET_ENV: dict[str, str] = {
    **os.environ,
    "DOCKER_HOST": "unix:///var/run/docker.sock",
}
_CACHED_DOCKER_MODE: str | None = None


def validate_workspace_inside_runs_dir(
    workspace_dir: Path, allowed_runs_root: Path | None = None
) -> Path:
  """Ensures a trial run directory resides strictly inside a `runs/` folder."""
  resolved = workspace_dir.resolve()
  if allowed_runs_root is not None:
    root_resolved = allowed_runs_root.resolve()
    if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
      raise ValueError(
          f"Workspace path guard violation: {resolved} is not strictly inside "
          f"allowed_runs_root={root_resolved}."
      )
    return resolved

  if "runs" not in resolved.parts or resolved.name == "runs":
    raise ValueError(
        f"Workspace path guard violation: {resolved} must reside inside "
        "a '.../runs/<trial_name>' subdirectory."
    )
  return resolved


def run_docker_cli(
    docker_args: list[str],
    timeout: float = 120.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
  """Runs `docker` directly or via `sg docker -c`."""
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
      combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).lower()
      if (
          "permission denied" not in combined
          and "cannot connect to the docker daemon" not in combined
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


def is_docker_available() -> bool:
  try:
    proc = run_docker_cli(
        ["info", "--format", "{{.ServerVersion}}"], timeout=10.0, check=False
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())
  except Exception:
    return False


def _build_tmux_ready_layer(source_image: str, target_tag: str) -> str:
  """Wraps `source_image` once with a cached layer ensuring `tmux` and `curl` exist."""
  wrapper_df = (
      f"FROM {source_image}\n"
      "RUN (command -v tmux >/dev/null 2>&1 && command -v curl >/dev/null 2>&1) || "
      "(export DEBIAN_FRONTEND=noninteractive && apt-get update -qq && "
      "apt-get install -y --no-install-recommends tmux curl ca-certificates && "
      "rm -rf /var/lib/apt/lists/*) || "
      "(apk add --no-cache tmux bash curl ca-certificates) || "
      "(yum install -y tmux curl) || true\n"
  )
  with tempfile.TemporaryDirectory(prefix="rrsi_tmux_wrap_") as tmpdir:
    Path(tmpdir, "Dockerfile").write_text(wrapper_df, encoding="utf-8")
    run_docker_cli(
        ["build", "-t", target_tag, tmpdir], timeout=600.0, check=True
    )
  return target_tag


_DOCKER_IMAGE_BUILD_LOCK = threading.Lock()


def ensure_sandbox_image(
    image_tag: str = DEFAULT_SANDBOX_IMAGE,
    dockerfile_path: Path | None = None,
    prebuilt_docker_image: str | None = None,
    task_id: str = "",
) -> str:
  """Ensures the requested sandbox Docker image exists locally (with `tmux` cached) and returns its tag."""
  slug = re.sub(
      r"[^a-z0-9_.-]",
      "-",
      (
          task_id
          or (dockerfile_path.parent.name if dockerfile_path else "default")
      ).lower(),
  )

  with _DOCKER_IMAGE_BUILD_LOCK:
    if prebuilt_docker_image:
      wrapped_tag = f"rrsi-tb2-{slug}:latest"
      inspect_proc = run_docker_cli(
          ["image", "inspect", wrapped_tag], timeout=15.0, check=False
      )
      if inspect_proc.returncode == 0:
        return wrapped_tag
      return _build_tmux_ready_layer(prebuilt_docker_image, wrapped_tag)

    if dockerfile_path is not None and dockerfile_path.is_file():
      custom_tag = f"rrsi-task-{slug}:latest"
      inspect_proc = run_docker_cli(
          ["image", "inspect", custom_tag], timeout=15.0, check=False
      )
      if inspect_proc.returncode == 0:
        return custom_tag
      raw_tag = f"rrsi-task-raw-{slug}:latest"
      run_docker_cli(
          [
              "build",
              "-t",
              raw_tag,
              "-f",
              str(dockerfile_path),
              str(dockerfile_path.parent),
          ],
          timeout=600.0,
          check=True,
      )
      return _build_tmux_ready_layer(raw_tag, custom_tag)

    inspect_proc = run_docker_cli(
        ["image", "inspect", image_tag], timeout=15.0, check=False
    )
    if inspect_proc.returncode == 0:
      return image_tag

    with tempfile.TemporaryDirectory(prefix="rrsi_sandbox_build_") as tmpdir:
      Path(tmpdir, "Dockerfile").write_text(
          BASE_SANDBOX_DOCKERFILE, encoding="utf-8"
      )
      run_docker_cli(
          ["build", "-t", image_tag, tmpdir], timeout=300.0, check=True
      )
    return image_tag


_VERIFIER_UV_CACHE_LOCK = threading.Lock()
_VERIFIER_UV_ENV_SH = (
    '#!/bin/sh\n'
    'case ":${PATH}:" in\n'
    '    *:"$HOME/.local/bin":*) ;;\n'
    '    *) export PATH="$HOME/.local/bin:$PATH" ;;\n'
    'esac\n'
)
_PYTEST_BASE_WHEEL_SPECS: tuple[tuple[str, str], ...] = (
    ("pytest", "8.4.1"),
    ("pytest-json-ctrf", "0.3.5"),
    ("pluggy", "1.6.0"),
    ("iniconfig", "2.1.0"),
    ("packaging", "25.0"),
    ("pygments", "2.19.2"),
)
_VERIFIER_INFRA_MARKERS: tuple[str, ...] = (
    "uvx: command not found",
    "uv: command not found",
    "pytest: command not found",
    "failed to download https://github.com/astral-sh/",
    "failed to download https://pypi.org/",
    "failed to download https://files.pythonhosted.org/",
    "error sending request for url (https://",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "the requested url returned error: 50",
    "the requested url returned error: 429",
    "temporary failure in name resolution",
    "could not resolve host:",
)


def _relink_abs_symlinks_to_relative(root_dir: Path) -> None:
  """Converts any absolute host symlinks inside `root_dir` into relocatable relative symlinks."""
  for p in root_dir.rglob("*"):
    if p.is_symlink():
      target = os.readlink(p)
      if os.path.isabs(target):
        rel = os.path.relpath(target, p.parent)
        p.unlink()
        p.symlink_to(rel)


def _ensure_host_verifier_uv_cache(
    cache_root: Path | None = None,
) -> Path | None:
  """Ensures a relocatable host cache of `uv`, managed `cpython-3.13`, and base pytest wheels.

  Pre-staging this bundle into `/root/.local` inside `DockerSandbox.run_verifier`
  eliminates per-trial `github.com/astral-sh` downloads (and GitHub `HTTP 504` failures).
  """
  import json as _json
  import urllib.request as _urlreq

  base = (
      cache_root
      if cache_root is not None
      else (Path.home() / ".cache" / "rrsi_exp" / "verifier_uv")
  )
  bin_dir = base / "bin"
  py_dir = base / "python"
  wheels_dir = base / "wheels"

  with _VERIFIER_UV_CACHE_LOCK:
    try:
      bin_dir.mkdir(parents=True, exist_ok=True)
      py_dir.mkdir(parents=True, exist_ok=True)
      wheels_dir.mkdir(parents=True, exist_ok=True)

      uv_dst = bin_dir / "uv"
      uvx_dst = bin_dir / "uvx"
      env_dst = bin_dir / "env"

      if not (uv_dst.is_file() and uvx_dst.is_file()):
        host_uv_str = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
        host_uv = Path(host_uv_str)
        host_uvx = host_uv.parent / "uvx"
        if host_uv.is_file():
          shutil.copy2(host_uv, uv_dst)
          uv_dst.chmod(0o755)
          if host_uvx.is_file():
            shutil.copy2(host_uvx, uvx_dst)
            uvx_dst.chmod(0o755)
        else:
          subprocess.run(
              [
                  "bash",
                  "-c",
                  f"curl -LsSf --retry 4 --retry-all-errors https://astral.sh/uv/0.9.5/install.sh | env UV_INSTALL_DIR={shlex.quote(str(bin_dir))} sh",
              ],
              timeout=90.0,
              check=False,
              capture_output=True,
          )

      if not env_dst.is_file():
        env_dst.write_text(_VERIFIER_UV_ENV_SH, encoding="utf-8")
        env_dst.chmod(0o755)

      if not uv_dst.is_file():
        return None

      has_py313 = any(py_dir.glob("cpython-3.13*/bin/python3.13"))
      if not has_py313:
        for _ in range(3):
          proc = subprocess.run(
              [str(uv_dst), "python", "install", "--managed-python", "3.13"],
              env={**os.environ, "UV_PYTHON_INSTALL_DIR": str(py_dir)},
              timeout=180.0,
              check=False,
              capture_output=True,
          )
          if proc.returncode == 0 and any(
              py_dir.glob("cpython-3.13*/bin/python3.13")
          ):
            break
          time.sleep(2.0)

      _relink_abs_symlinks_to_relative(py_dir)

      if not any(wheels_dir.glob("pytest-8.4.1*.whl")):
        for pkg_name, pkg_ver in _PYTEST_BASE_WHEEL_SPECS:
          try:
            meta_url = f"https://pypi.org/pypi/{pkg_name}/{pkg_ver}/json"
            with _urlreq.urlopen(meta_url, timeout=15.0) as resp:
              meta = _json.loads(resp.read().decode("utf-8"))
            for item in meta.get("urls", []):
              if (
                  item.get("packagetype") == "bdist_wheel"
                  and "py3-none-any" in str(item.get("filename", ""))
              ):
                whl_dst = wheels_dir / item["filename"]
                if not whl_dst.exists():
                  with _urlreq.urlopen(item["url"], timeout=30.0) as wresp:
                    whl_dst.write_bytes(wresp.read())
                break
          except Exception:
            pass

      return base
    except Exception:
      return None


def _rewrite_verify_script_for_cached_uv(script_text: str) -> str:
  """Wraps `astral.sh/uv/.../install.sh` (and pure-curl apt bootstrap) when `uv` is pre-staged."""
  # Skip redundant `apt-get update && apt-get install -y curl` boilerplate ONLY when curl
  # is the sole package requested and `uv` is already pre-staged (preserves `expect`, `vim`, etc.).
  rewritten = re.sub(
      r"(?m)^[ \t]*apt-get[ \t]+update[ \t]*\n[ \t]*apt-get[ \t]+install[ \t]+-y[ \t]+curl[ \t]*$",
      "if ! command -v uv >/dev/null 2>&1 && ! command -v curl >/dev/null 2>&1; then\n"
      "  apt-get update && apt-get install -y curl\n"
      "fi",
      script_text,
  )
  rewritten = re.sub(
      r"(?m)^([ \t]*curl[^\n]*astral\.sh/uv/[^\n]*\|[ \t]*(?:sh|bash)[^\n]*)$",
      r"if ! command -v uv >/dev/null 2>&1; then \1; fi",
      rewritten,
  )
  return rewritten


def _detect_verifier_infra_error(
    verify_script_text: str,
    combined_log: str,
    passed: bool,
    ctrf_exists: bool,
) -> tuple[bool, str]:
  """Detects verifier bootstrap/network failures (`504`, missing `uvx`/`pytest`) that prevented pytest from running."""
  if passed:
    return False, ""
  expects_ctrf = "--ctrf" in verify_script_text and "/logs/verifier/ctrf.json" in verify_script_text
  # If pytest actually finished and wrote `ctrf.json`, any failure is a real test failure, not verifier bootstrap infra.
  if expects_ctrf and ctrf_exists:
    return False, ""

  low = (combined_log or "").lower()
  for marker in _VERIFIER_INFRA_MARKERS:
    if marker in low:
      return (
          True,
          f"Verifier bootstrap/network infrastructure failure ({marker}) before test suite completed.",
      )
  return False, ""


class DockerSandbox(SandboxEnvironment):
  """Isolated Docker container implementing `SandboxEnvironment` (zero host mounts)."""

  is_docker: bool = True

  def __init__(
      self,
      session_tag: str,
      image_tag: str = DEFAULT_SANDBOX_IMAGE,
      workdir: str = "/workspace",
      memory_mb: int = 2048,
  ):
    clean_tag = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_tag)[:40]
    self.container_name = f"rrsi_sbx_{clean_tag}_{uuid.uuid4().hex[:8]}"
    self.image_tag = image_tag
    self._workdir = workdir or "/workspace"
    self.memory_mb = max(512, int(memory_mb))
    self._started = False

  @property
  def workdir(self) -> str:
    return self._workdir

  def start(self, initial_workspace_dir: Path | None = None) -> None:
    run_docker_cli(["rm", "-f", self.container_name], timeout=15.0, check=False)
    run_docker_cli(
        [
            "run",
            "-d",
            "--rm",
            "--name",
            self.container_name,
            "--label",
            "rrsi_exp=true",
            "--user",
            "root",
            "--memory",
            f"{self.memory_mb}m",
            "--cpus",
            "2",
            "-w",
            self._workdir,
            self.image_tag,
            "sleep",
            "infinity",
        ],
        timeout=45.0,
        check=True,
    )
    self._started = True
    self.exec(f"mkdir -p {shlex.quote(self._workdir)}", timeout_sec=15.0)
    if initial_workspace_dir is not None and initial_workspace_dir.is_dir():
      self.upload_dir(initial_workspace_dir, self._workdir)

  def exec(
      self,
      command: str,
      timeout_sec: float = 120.0,
      cwd: str | None = None,
      user: str | None = None,
      env: dict[str, str] | None = None,
  ) -> ExecResult:
    args = ["exec"]
    if user:
      args.extend(["-u", str(user)])
    args.extend(["-w", cwd or self._workdir])
    if env:
      for k, v in env.items():
        args.extend(["-e", f"{k}={v}"])
    args.extend([self.container_name, "bash", "-c", command])
    try:
      proc = run_docker_cli(args, timeout=max(5.0, float(timeout_sec)), check=False)
      return ExecResult(
          return_code=proc.returncode,
          stdout=proc.stdout or "",
          stderr=proc.stderr or "",
      )
    except subprocess.TimeoutExpired:
      return ExecResult(
          return_code=124,
          stdout="",
          stderr=f"Command timed out after {timeout_sec}s",
      )

  def upload_dir(self, host_dir: Path, remote_dir: str) -> None:
    src = host_dir.resolve()
    if not src.is_dir():
      return
    self.exec(f"mkdir -p {shlex.quote(remote_dir)}", timeout_sec=15.0)
    run_docker_cli(
        ["cp", f"{src}/.", f"{self.container_name}:{remote_dir}/"],
        timeout=60.0,
        check=True,
    )

  def is_dir(self, remote_dir: str) -> bool:
    res = self.exec(f"test -d {shlex.quote(remote_dir)}", timeout_sec=10.0)
    return res.return_code == 0

  def run_verifier(self, task: TaskSpec) -> VerificationOutcome:
    """Copies `task.tests_dir` into `/tests` AFTER the agent finishes and executes the verifier."""
    t0 = time.monotonic()
    # Keep background daemons started by the agent (`nginx`, `sshd`, `grpc` servers)
    # alive during verification—matching upstream Harbor `Terminus2`—and destroy the
    # entire container cleanly in `stop()` immediately afterward.
    self.exec(
        "rm -rf /tests /rrsi_tests /logs/verifier /rrsi_verifier && "
        "mkdir -p /tests /logs/verifier /rrsi_verifier && "
        "ln -s /tests /rrsi_tests",
        timeout_sec=15.0,
    )
    self.upload_dir(task.tests_dir, "/tests")
    self.exec("chmod -R +rx /tests", timeout_sec=10.0)

    rel_script = task.verify_script.relative_to(task.tests_dir).as_posix()
    sh_files: list[tuple[str, str]] = []
    for sh_path in sorted(task.tests_dir.rglob("*.sh")):
      if sh_path.is_file():
        try:
          sh_rel = sh_path.relative_to(task.tests_dir).as_posix()
          sh_files.append(
              (sh_rel, sh_path.read_text(encoding="utf-8", errors="ignore"))
          )
        except Exception:
          pass
    verify_script_text = "\n".join(txt for _, txt in sh_files)

    exec_env: dict[str, str] = {"RRSI_VERIFIER_DIR": "/rrsi_verifier"}
    needs_uv_cache = (
        "astral.sh/uv" in verify_script_text or "uvx" in verify_script_text
    )
    if needs_uv_cache:
      uv_cache_base = _ensure_host_verifier_uv_cache()
      if uv_cache_base is not None:
        self.upload_dir(uv_cache_base / "bin", "/root/.local/bin")
        if any((uv_cache_base / "python").glob("cpython-3.13*")):
          self.upload_dir(
              uv_cache_base / "python", "/root/.local/share/uv/python"
          )
        if any((uv_cache_base / "wheels").glob("*.whl")):
          self.upload_dir(uv_cache_base / "wheels", "/rrsi_verifier/wheels")
          exec_env["UV_FIND_LINKS"] = "/rrsi_verifier/wheels"
        self.exec(
            "chmod -R +rx /root/.local/bin /root/.local/share/uv/python 2>/dev/null || true",
            timeout_sec=15.0,
        )
        exec_env["PATH"] = (
            "/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        )
        with tempfile.TemporaryDirectory(prefix="rrsi_vsh_") as tmp_vdir:
          for idx, (sh_rel, sh_txt) in enumerate(sh_files):
            rewritten_script = _rewrite_verify_script_for_cached_uv(sh_txt)
            if rewritten_script != sh_txt:
              patched_sh = Path(tmp_vdir) / f"{idx}_{Path(sh_rel).name}"
              patched_sh.write_text(rewritten_script, encoding="utf-8")
              patched_sh.chmod(0o755)
              run_docker_cli(
                  [
                      "cp",
                      str(patched_sh),
                      f"{self.container_name}:/tests/{sh_rel}",
                  ],
                  timeout=15.0,
                  check=True,
              )

    res = self.exec(
        f"bash {shlex.quote('/tests/' + rel_script)}",
        timeout_sec=float(task.verifier_timeout_sec),
        cwd=task.workdir,
        env=exec_env,
    )
    duration = time.monotonic() - t0

    # Support both Terminal-Bench `/logs/verifier/reward.txt` and `/rrsi_verifier/reward.txt`,
    # and inspect whether `/logs/verifier/ctrf.json` was actually produced by pytest.
    reward_check = self.exec(
        "if [ -s /logs/verifier/ctrf.json ]; then echo '__CTRF_OK__'; else echo '__CTRF_MISSING__'; fi; "
        "if [ -s /logs/verifier/reward.txt ]; then cat /logs/verifier/reward.txt; "
        "elif [ -s /rrsi_verifier/reward.txt ]; then cat /rrsi_verifier/reward.txt; fi",
        timeout_sec=5.0,
    )
    check_lines = reward_check.stdout.splitlines()
    ctrf_exists = bool(check_lines and check_lines[0].strip() == "__CTRF_OK__")
    reward_text = "\n".join(check_lines[1:]).strip() if check_lines else ""
    if reward_text:
      try:
        val = float(reward_text.splitlines()[0].strip())
        reward = max(0.0, min(1.0, val))
        passed = reward >= 0.999 and res.return_code == 0
      except ValueError:
        passed = res.return_code == 0
        reward = 1.0 if passed else 0.0
    else:
      passed = res.return_code == 0
      reward = 1.0 if passed else 0.0

    combined_log = (
        f"exit_code={res.return_code}\n"
        f"stdout:\n{res.stdout.strip()}\n"
        f"stderr:\n{res.stderr.strip()}"
    ).strip()
    is_infra, infra_msg = _detect_verifier_infra_error(
        verify_script_text=verify_script_text,
        combined_log=combined_log,
        passed=passed,
        ctrf_exists=ctrf_exists,
    )
    if is_infra:
      passed = False
      reward = 0.0

    return VerificationOutcome(
        passed=passed,
        reward=reward,
        return_code=res.return_code,
        failure_log=combined_log[-2500:],
        duration_sec=round(duration, 3),
        infra_error=is_infra,
        infra_error_message=infra_msg,
    )

  def stop(self) -> None:
    if self._started:
      run_docker_cli(
          ["rm", "-f", self.container_name], timeout=15.0, check=False
      )
      self._started = False


class HostSubprocessSandbox(SandboxEnvironment):
  """Local directory sandbox strictly behind `allow_host_fallback=True` (for fast unit tests)."""

  is_docker: bool = False

  def __init__(self, host_workdir: Path):
    self._host_workdir = host_workdir.resolve()
    self._tmux_socket = f"rrsi_host_{uuid.uuid4().hex[:10]}"

  @property
  def workdir(self) -> str:
    return str(self._host_workdir)

  def start(self, initial_workspace_dir: Path | None = None) -> None:
    if self._host_workdir.exists():
      shutil.rmtree(self._host_workdir)
    self._host_workdir.mkdir(parents=True, exist_ok=True)
    if initial_workspace_dir is not None and initial_workspace_dir.is_dir():
      self.upload_dir(initial_workspace_dir, str(self._host_workdir))

  def _resolve_local_target(self, remote_dir: str) -> Path:
    p = Path(remote_dir)
    if p.is_absolute() and str(p).startswith(str(self._host_workdir)):
      return p
    if remote_dir == "/workspace":
      return self._host_workdir
    rel = remote_dir.lstrip("/")
    return self._host_workdir / rel

  def exec(
      self,
      command: str,
      timeout_sec: float = 120.0,
      cwd: str | None = None,
      user: str | None = None,
      env: dict[str, str] | None = None,
  ) -> ExecResult:
    del user
    exec_cwd = self._resolve_local_target(cwd) if cwd else self._host_workdir
    exec_cwd.mkdir(parents=True, exist_ok=True)
    merged_env = {
        **os.environ,
        "TMUX_TMPDIR": str(self._host_workdir.parent),
        **(env or {}),
    }
    try:
      proc = subprocess.run(
          ["bash", "-c", command],
          cwd=str(exec_cwd),
          env=merged_env,
          capture_output=True,
          text=True,
          timeout=max(2.0, float(timeout_sec)),
          check=False,
      )
      return ExecResult(
          return_code=proc.returncode,
          stdout=proc.stdout or "",
          stderr=proc.stderr or "",
      )
    except subprocess.TimeoutExpired:
      return ExecResult(
          return_code=124,
          stdout="",
          stderr=f"Command timed out after {timeout_sec}s",
      )

  def upload_dir(self, host_dir: Path, remote_dir: str) -> None:
    src = host_dir.resolve()
    if not src.is_dir():
      return
    dst = self._resolve_local_target(remote_dir)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)

  def is_dir(self, remote_dir: str) -> bool:
    return self._resolve_local_target(remote_dir).is_dir()

  def run_verifier(self, task: TaskSpec) -> VerificationOutcome:
    t0 = time.monotonic()
    self.exec("tmux kill-server >/dev/null 2>&1 || true", timeout_sec=5.0)
    tests_stage = self._host_workdir.parent / "_rrsi_tests"
    verifier_stage = self._host_workdir.parent / "_rrsi_verifier"
    for d in (tests_stage, verifier_stage):
      if d.exists():
        shutil.rmtree(d)
    shutil.copytree(task.tests_dir, tests_stage)
    verify_sh = tests_stage / task.verify_script.relative_to(task.tests_dir)
    verify_sh.chmod(0o755)
    verifier_stage.mkdir(parents=True, exist_ok=True)

    res = self.exec(
        f"bash {shlex.quote(str(verify_sh))}",
        timeout_sec=float(task.verifier_timeout_sec),
        cwd=str(self._host_workdir),
        env={"RRSI_VERIFIER_DIR": str(verifier_stage)},
    )
    duration = time.monotonic() - t0
    reward_file = verifier_stage / "reward.txt"
    if reward_file.is_file():
      try:
        val = float(reward_file.read_text(encoding="utf-8").strip().splitlines()[0])
        reward = max(0.0, min(1.0, val))
        passed = reward >= 0.999 and res.return_code == 0
      except ValueError:
        passed = res.return_code == 0
        reward = 1.0 if passed else 0.0
    else:
      passed = res.return_code == 0
      reward = 1.0 if passed else 0.0

    combined_log = (
        f"exit_code={res.return_code}\n"
        f"stdout:\n{res.stdout.strip()}\n"
        f"stderr:\n{res.stderr.strip()}"
    ).strip()
    return VerificationOutcome(
        passed=passed,
        reward=reward,
        return_code=res.return_code,
        failure_log=combined_log[-2500:],
        duration_sec=round(duration, 3),
    )

  def stop(self) -> None:
    self.exec("tmux kill-server >/dev/null 2>&1 || true", timeout_sec=5.0)


class TrialExecutor:
  """Harness-agnostic RRSI trial orchestrator (`sandbox -> harness.solve -> verify.sh`)."""

  def __init__(
      self,
      harness: AgentHarness,
      rollout_llm: LLMProvider,
      *,
      use_docker: bool = True,
      allow_host_fallback: bool = False,
      docker_image: str = DEFAULT_SANDBOX_IMAGE,
      allowed_runs_root: Path | None = None,
  ):
    self.harness = harness
    self.rollout_llm = rollout_llm
    self.docker_image = docker_image
    self.allowed_runs_root = allowed_runs_root
    self._watchdog_grace_sec: float = 30.0
    self._min_watchdog_sec: float = 5.0

    if use_docker and is_docker_available():
      self.use_docker = True
    elif allow_host_fallback:
      self.use_docker = False
    else:
      raise RuntimeError(
          "Docker daemon is required for isolated RRSI sandboxes, or pass "
          "`--allow-host-fallback` explicitly for local unit tests."
      )

  def run_trial(
      self,
      state: HarnessEditableState,
      task: TaskSpec,
      trial_run_dir: Path,
      *,
      seed: int = 0,
      max_turns: int = 60,
      max_trial_tokens: int = 2_500_000,
      max_input_tokens: int = 2_000_000,
      max_output_tokens: int = 500_000,
      cache_fingerprint: str = "",
  ) -> TrajectoryRecord:
    """Runs one isolated `(state, task, seed)` trial, streaming per-turn telemetry live to `trajectory.json`."""
    safe_dir = validate_workspace_inside_runs_dir(
        trial_run_dir, allowed_runs_root=self.allowed_runs_root
    )
    safe_dir.mkdir(parents=True, exist_ok=True)
    traj_path = safe_dir / "trajectory.json"

    # Lease dedicated worker shard / rotate API key at task boundary
    begin_session_fn = getattr(self.rollout_llm, "begin_task_session", None)
    end_session_fn = getattr(self.rollout_llm, "end_task_session", None)
    if callable(begin_session_fn):
      begin_session_fn(f"{state.version}:{task.task_id}:s{seed}")

    begin_telem_fn = getattr(self.rollout_llm, "begin_trial_telemetry", None)
    peek_telem_fn = getattr(self.rollout_llm, "peek_trial_telemetry", None)
    end_telem_fn = getattr(self.rollout_llm, "end_trial_telemetry", None)
    trial_thread_id = threading.get_ident()
    backoff_holder = begin_telem_fn() if callable(begin_telem_fn) else None

    def _read_trial_backoff_sec() -> float:
      """Cross-thread reader safe to call from BOTH the trial thread and `threading.Timer`."""
      if backoff_holder is not None and hasattr(backoff_holder, "value"):
        return float(backoff_holder.value)
      by_tid_fn = getattr(self.rollout_llm, "backoff_wait_for_thread", None)
      if callable(by_tid_fn):
        return float(by_tid_fn(trial_thread_id) or 0.0)
      return float(getattr(self.rollout_llm, "backoff_wait_sec", 0.0) or 0.0)

    started_at_utc = datetime.now(timezone.utc).isoformat()
    t_trial0 = time.monotonic()
    task_meta = {
        "difficulty": task.difficulty,
        "category": task.category,
        "workdir": task.workdir,
        "docker_image": task.docker_image or "",
        "timeout_sec": task.timeout_sec,
        "verifier_timeout_sec": task.verifier_timeout_sec,
        "memory_mb": task.memory_mb,
    }
    editable_meta = state.to_metadata_dict()
    if cache_fingerprint:
      editable_meta["cache_fingerprint"] = cache_fingerprint

    live_steps: list[RolloutStep] = []

    def _write_live_snapshot(
        live_status: str,
        live_msg: str,
        *,
        steps_snapshot: list[RolloutStep] | None = None,
        calls_snapshot: list[dict[str, Any]] | None = None,
        hit_cap: bool = False,
    ) -> None:
      cur_steps = list(steps_snapshot if steps_snapshot is not None else live_steps)
      cur_calls = (
          calls_snapshot
          if calls_snapshot is not None
          else (peek_telem_fn() if callable(peek_telem_fn) else [])
      )
      pol_tok = sum(int(s.total_tokens or 0) for s in cur_steps)
      sub_tok = sum(
          int(c.get("total_tokens", 0))
          for c in cur_calls
          if str(c.get("call_tag", "")).startswith("summarize:")
      )
      gate_count = sum(1 for s in cur_steps if s.completion_gate_triggered)
      sum_count = sum(1 for s in cur_steps if s.summarization_triggered)
      now_utc = datetime.now(timezone.utc).isoformat()
      snap = TrajectoryRecord(
          task_id=task.task_id,
          harness_version=state.version,
          seed=seed,
          passed=False,
          reward=0.0,
          verification_message=live_msg,
          total_turns=len(cur_steps),
          policy_tokens=pol_tok,
          subagent_tokens=sub_tok,
          total_tokens=pol_tok + sub_tok,
          steps=cur_steps,
          premature_completion_attempts=gate_count,
          summarization_count=sum_count,
          infra_error=False,
          infra_error_message="",
          hit_token_cap=hit_cap,
          instruction=task.instruction,
          harness_name=self.harness.name,
          started_at_utc=started_at_utc,
          updated_at_utc=now_utc,
          duration_sec=round(time.monotonic() - t_trial0, 3),
          task_meta=task_meta,
          editable_state_meta=editable_meta,
          llm_calls=cur_calls,
          status=live_status,
      )
      save_trajectory_record(snap, traj_path)

    def _on_step_callback(step: RolloutStep) -> None:
      live_steps.append(step)
      _write_live_snapshot(
          "running",
          f"IN_PROGRESS: Turn {step.turn_idx} completed",
      )

    # Write initial `"running"` trajectory immediately so the Web UI shows the active trial at Turn 0!
    _write_live_snapshot("running", "IN_PROGRESS: Starting sandbox & Turn 1...")

    sandbox: DockerSandbox | HostSubprocessSandbox | None = None
    try:
      if self.use_docker:
        img = ensure_sandbox_image(
            image_tag=self.docker_image,
            dockerfile_path=task.dockerfile_path,
            prebuilt_docker_image=task.docker_image,
            task_id=task.task_id,
        )
        sandbox = DockerSandbox(
            session_tag=f"{state.version}_{task.task_id}_s{seed}",
            image_tag=img,
            workdir=task.workdir,
            memory_mb=task.memory_mb,
        )
      else:
        sandbox = HostSubprocessSandbox(host_workdir=safe_dir / "workspace")
    except Exception:
      if callable(end_telem_fn):
        end_telem_fn()
      if callable(end_session_fn):
        end_session_fn()
      raise

    solve_kwargs: dict[str, Any] = {
        "instruction": task.instruction,
        "sandbox": sandbox,
        "llm": self.rollout_llm,
        "editable_dir": state.editable_dir,
        "seed": seed,
        "max_turns": max_turns,
        "max_trial_tokens": max_trial_tokens,
        "task_id": task.task_id,
    }
    try:
      sig = inspect.signature(self.harness.solve)
      has_var_kw = any(
          p.kind == inspect.Parameter.VAR_KEYWORD
          for p in sig.parameters.values()
      )
      if "on_step" in sig.parameters or has_var_kw:
        solve_kwargs["on_step"] = _on_step_callback
      if "timeout_sec" in sig.parameters or has_var_kw:
        solve_kwargs["timeout_sec"] = float(task.timeout_sec)
      if "max_input_tokens" in sig.parameters or has_var_kw:
        solve_kwargs["max_input_tokens"] = max_input_tokens
      if "max_output_tokens" in sig.parameters or has_var_kw:
        solve_kwargs["max_output_tokens"] = max_output_tokens
    except (TypeError, ValueError):
      pass

    watchdog_fired = threading.Event()
    watchdog_cancelled = threading.Event()
    hard_limit_sec = max(
        float(self._min_watchdog_sec),
        float(task.timeout_sec) + float(self._watchdog_grace_sec),
    )
    t_solve_ref: list[float] = [time.monotonic()]
    watchdog_ref: list[threading.Timer | None] = [None]

    def _on_solve_watchdog() -> None:
      if watchdog_cancelled.is_set():
        return
      waited = _read_trial_backoff_sec()
      active_elapsed = (time.monotonic() - t_solve_ref[0]) - waited
      if active_elapsed < hard_limit_sec - min(0.5, 0.2 * hard_limit_sec):
        extra = max(0.05, hard_limit_sec - active_elapsed)
        nxt = threading.Timer(extra, _on_solve_watchdog)
        nxt.daemon = True
        watchdog_ref[0] = nxt
        if not watchdog_cancelled.is_set():
          nxt.start()
        return
      watchdog_fired.set()
      try:
        sandbox.stop()
      except Exception:
        pass

    solve_watchdog = threading.Timer(hard_limit_sec, _on_solve_watchdog)
    solve_watchdog.daemon = True
    watchdog_ref[0] = solve_watchdog

    try:
      sandbox.start(initial_workspace_dir=task.workspace_dir)
      t_solve_ref[0] = time.monotonic()
      solve_watchdog.start()
      try:
        artifact = self.harness.solve(**solve_kwargs)
      except LLMConfigurationError:
        raise
      except LLMContextOverflowError as ctx_exc:
        captured_llm_calls = (
            end_telem_fn() if callable(end_telem_fn) else []
        )
        trial_dur = round(time.monotonic() - t_trial0, 3)
        pol_tok = sum(int(s.total_tokens or 0) for s in live_steps)
        sub_tok = sum(
            int(c.get("total_tokens", 0))
            for c in captured_llm_calls
            if str(c.get("call_tag", "")).startswith("summarize:")
        )
        record = TrajectoryRecord(
            task_id=task.task_id,
            harness_version=state.version,
            seed=seed,
            passed=False,
            reward=0.0,
            verification_message=f"CONTEXT_OVERFLOW: {ctx_exc}",
            total_turns=len(live_steps),
            policy_tokens=pol_tok,
            subagent_tokens=sub_tok,
            total_tokens=pol_tok + sub_tok,
            steps=list(live_steps),
            premature_completion_attempts=sum(
                1 for s in live_steps if s.completion_gate_triggered
            ),
            summarization_count=sum(
                1 for s in live_steps if s.summarization_triggered
            ),
            infra_error=False,
            infra_error_message="",
            hit_token_cap=True,
            instruction=task.instruction,
            harness_name=self.harness.name,
            started_at_utc=started_at_utc,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
            duration_sec=trial_dur,
            task_meta=task_meta,
            editable_state_meta=editable_meta,
            llm_calls=captured_llm_calls,
            status="completed",
        )
        save_trajectory_record(record, traj_path)
        return record
      except Exception as solve_exc:
        if not watchdog_fired.is_set():
          raise
        trial_backoff_sec = _read_trial_backoff_sec()
        captured_llm_calls = (
            end_telem_fn() if callable(end_telem_fn) else []
        )
        trial_dur = round(time.monotonic() - t_trial0, 3)
        pol_tok = sum(int(s.total_tokens or 0) for s in live_steps)
        sub_tok = sum(
            int(c.get("total_tokens", 0))
            for c in captured_llm_calls
            if str(c.get("call_tag", "")).startswith("summarize:")
        )
        backoff_heavy = trial_backoff_sec > 0.20 * max(1.0, float(task.timeout_sec))
        timeout_msg = (
            f"INFRA_ERROR: Task timed out after API rate-limit/backoff consumed "
            f"{trial_backoff_sec:.1f}s (>20% of {task.timeout_sec}s budget; {solve_exc})"
            if backoff_heavy
            else f"TIMEOUT: Hard wall-clock deadline ({task.timeout_sec}s) exceeded ({solve_exc})"
        )
        record = TrajectoryRecord(
            task_id=task.task_id,
            harness_version=state.version,
            seed=seed,
            passed=False,
            reward=0.0,
            verification_message=timeout_msg,
            total_turns=len(live_steps),
            policy_tokens=pol_tok,
            subagent_tokens=sub_tok,
            total_tokens=pol_tok + sub_tok,
            steps=list(live_steps),
            premature_completion_attempts=sum(
                1 for s in live_steps if s.completion_gate_triggered
            ),
            summarization_count=sum(
                1 for s in live_steps if s.summarization_triggered
            ),
            infra_error=backoff_heavy,
            infra_error_message=timeout_msg if backoff_heavy else "",
            hit_token_cap=False,
            instruction=task.instruction,
            harness_name=self.harness.name,
            started_at_utc=started_at_utc,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
            duration_sec=trial_dur,
            task_meta=task_meta,
            editable_state_meta=editable_meta,
            llm_calls=captured_llm_calls,
            status="completed",
        )
        save_trajectory_record(record, traj_path)
        return record
      finally:
        watchdog_cancelled.set()
        active_timer = watchdog_ref[0]
        if active_timer is not None:
          active_timer.cancel()

      if watchdog_fired.is_set():
        trial_backoff_sec = _read_trial_backoff_sec()
        captured_llm_calls = (
            end_telem_fn() if callable(end_telem_fn) else []
        )
        trial_dur = round(time.monotonic() - t_trial0, 3)
        backoff_heavy = trial_backoff_sec > 0.20 * max(1.0, float(task.timeout_sec))
        timeout_msg = (
            f"INFRA_ERROR: Task timed out after API rate-limit/backoff consumed "
            f"{trial_backoff_sec:.1f}s (>20% of {task.timeout_sec}s budget)"
            if backoff_heavy
            else f"TIMEOUT: Hard wall-clock deadline ({task.timeout_sec}s) exceeded"
        )
        record = TrajectoryRecord(
            task_id=task.task_id,
            harness_version=state.version,
            seed=seed,
            passed=False,
            reward=0.0,
            verification_message=timeout_msg,
            total_turns=artifact.total_turns,
            policy_tokens=artifact.policy_tokens,
            subagent_tokens=artifact.subagent_tokens,
            total_tokens=artifact.total_tokens,
            steps=artifact.steps,
            premature_completion_attempts=artifact.premature_completion_attempts,
            summarization_count=artifact.summarization_count,
            infra_error=backoff_heavy,
            infra_error_message=timeout_msg if backoff_heavy else "",
            hit_token_cap=artifact.hit_token_cap,
            instruction=task.instruction,
            harness_name=self.harness.name,
            started_at_utc=started_at_utc,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
            duration_sec=trial_dur,
            task_meta=task_meta,
            editable_state_meta=editable_meta,
            llm_calls=captured_llm_calls,
            status="completed",
        )
        save_trajectory_record(record, traj_path)
        return record

      captured_llm_calls = (
          end_telem_fn() if callable(end_telem_fn) else []
      )
      completed_utc = datetime.now(timezone.utc).isoformat()
      if artifact.infra_error:
        trial_dur = round(time.monotonic() - t_trial0, 3)
        record = TrajectoryRecord(
            task_id=task.task_id,
            harness_version=state.version,
            seed=seed,
            passed=False,
            reward=0.0,
            verification_message=f"INFRA_ERROR: {artifact.infra_error_message}",
            total_turns=artifact.total_turns,
            policy_tokens=artifact.policy_tokens,
            subagent_tokens=artifact.subagent_tokens,
            total_tokens=artifact.total_tokens,
            steps=artifact.steps,
            premature_completion_attempts=artifact.premature_completion_attempts,
            summarization_count=artifact.summarization_count,
            infra_error=True,
            infra_error_message=artifact.infra_error_message,
            hit_token_cap=artifact.hit_token_cap,
            instruction=task.instruction,
            harness_name=self.harness.name,
            started_at_utc=started_at_utc,
            updated_at_utc=completed_utc,
            duration_sec=trial_dur,
            task_meta=task_meta,
            editable_state_meta=editable_meta,
            llm_calls=captured_llm_calls,
            status="completed",
        )
      else:
        _write_live_snapshot(
            "verifying",
            "VERIFYING: Running isolated post-rollout verify.sh / pytest...",
            steps_snapshot=artifact.steps,
            calls_snapshot=captured_llm_calls,
            hit_cap=artifact.hit_token_cap,
        )
        verdict = sandbox.run_verifier(task)
        trial_dur = round(time.monotonic() - t_trial0, 3)
        completed_utc = datetime.now(timezone.utc).isoformat()
        if not verdict.passed:
          (safe_dir / "verifier_failure.log").write_text(
              verdict.failure_log + "\n", encoding="utf-8"
          )
        record = TrajectoryRecord(
            task_id=task.task_id,
            harness_version=state.version,
            seed=seed,
            passed=False if verdict.infra_error else verdict.passed,
            reward=0.0 if verdict.infra_error else verdict.reward,
            verification_message=(
                f"INFRA_ERROR: {verdict.infra_error_message}\n{verdict.failure_log}".strip()
                if verdict.infra_error
                else ("PASS" if verdict.passed else verdict.failure_log)
            ),
            total_turns=artifact.total_turns,
            policy_tokens=artifact.policy_tokens,
            subagent_tokens=artifact.subagent_tokens,
            total_tokens=artifact.total_tokens,
            steps=artifact.steps,
            premature_completion_attempts=artifact.premature_completion_attempts,
            summarization_count=artifact.summarization_count,
            infra_error=bool(verdict.infra_error),
            infra_error_message=verdict.infra_error_message if verdict.infra_error else "",
            hit_token_cap=artifact.hit_token_cap,
            instruction=task.instruction,
            harness_name=self.harness.name,
            started_at_utc=started_at_utc,
            updated_at_utc=completed_utc,
            duration_sec=trial_dur,
            verifier_return_code=verdict.return_code,
            verifier_duration_sec=verdict.duration_sec,
            verifier_full_log=verdict.failure_log,
            task_meta=task_meta,
            editable_state_meta=editable_meta,
            llm_calls=captured_llm_calls,
            status="completed",
        )
    except LLMConfigurationError:
      if callable(end_telem_fn):
        end_telem_fn()
      raise
    finally:
      try:
        sandbox.stop()
      finally:
        if callable(end_session_fn):
          end_session_fn()

    save_trajectory_record(record, traj_path)
    return record
