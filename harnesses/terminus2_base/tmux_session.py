"""Terminus-2 Interactive `tmux` Session Driver (`tmux_session.py`).

Faithful port of open-source Harbor `TmuxSession`
(`laude-institute/harbor`, `agents/terminus_2/tmux_session.py`) operating over
the `SandboxEnvironment` contract:
- Starts a `160x40` detached `tmux` pane with `history-limit 10000000`.
- Sends keystrokes via `tmux send-keys -t <session> -- <key>` so both literal
  commands ending with `\\n` AND tmux escape sequences (`C-c`, `C-d`, `Enter`)
  work identically to upstream `Terminus-2`.
- Automatically stages oversized literal payloads (>16,000 UTF-8 bytes, e.g.,
  large heredoc file writes) via base64 chunks + `tmux load-buffer` /
  `paste-buffer` so `tmux` never rejects commands with `"command too long"`.
- Tracks `_previous_buffer` across full scrollback (`capture-pane -p -S -`) to
  return incremental `"New Terminal Output:\\n..."` or `"Current Terminal Screen:\\n..."`.
"""

from __future__ import annotations

import base64
import re
import shlex
import time
import uuid

from rrsi_exp.contracts import ExecResult, SandboxEnvironment


class TmuxSession:
  """Manages a persistent interactive `tmux` terminal inside `SandboxEnvironment`."""

  _ENTER_KEYS = frozenset({"Enter", "C-m", "KPEnter", "C-j", "^M", "^J"})
  _ENDS_WITH_NEWLINE_PATTERN = r"[\r\n]$"
  _NEWLINE_CHARS = "\r\n"
  _TMUX_COMPLETION_COMMAND = "; tmux wait -S done"
  _TMUX_SEND_KEYS_MAX_COMMAND_LENGTH = 16_000
  _TMUX_COMMAND_TOO_LONG_MARKER = "command too long"
  _PASTE_BASE64_CHUNK_LEN = 65_536

  def __init__(
      self,
      sandbox: SandboxEnvironment,
      session_name: str = "terminus-2",
      pane_width: int = 160,
      pane_height: int = 40,
      extra_env: dict[str, str] | None = None,
  ):
    self.sandbox = sandbox
    clean_name = re.sub(r"[^a-zA-Z0-9_-]", "_", session_name)
    self._session_name = f"{clean_name}_{uuid.uuid4().hex[:6]}"
    self._pane_width = max(40, int(pane_width))
    self._pane_height = max(10, int(pane_height))
    self._extra_env = dict(extra_env or {})
    self._previous_buffer: str | None = None

  @staticmethod
  def _utf8_len(s: str) -> int:
    return len(s.encode("utf-8"))

  @property
  def _send_keys_prefix(self) -> str:
    return f"tmux send-keys -t {shlex.quote(self._session_name)} --"

  @property
  def _max_escaped_key_length(self) -> int:
    return (
        self._TMUX_SEND_KEYS_MAX_COMMAND_LENGTH
        - self._utf8_len(self._send_keys_prefix)
        - 1
    )

  def _send_keys_command(self, keys: list[str]) -> str:
    return self._send_keys_prefix + " " + " ".join(shlex.quote(k) for k in keys)

  def _key_requires_paste(self, key: str) -> bool:
    return self._utf8_len(shlex.quote(key)) > self._max_escaped_key_length

  def start(self) -> None:
    """Starts the detached `160x40` bash `tmux` session inside `sandbox.workdir`."""
    chk = self.sandbox.exec("command -v tmux >/dev/null 2>&1", timeout_sec=10.0)
    if chk.return_code != 0:
      self.sandbox.exec(
          "(export DEBIAN_FRONTEND=noninteractive && apt-get update -qq && "
          "apt-get install -y --no-install-recommends tmux) || "
          "(apk add --no-cache tmux bash) || (yum install -y tmux)",
          timeout_sec=180.0,
      )

    env_opts = "".join(
        f"-e {shlex.quote(f'{k}={v}')} " for k, v in self._extra_env.items()
    )
    # Match upstream Harbor (`harbor/agents/terminus_2/tmux_session.py:402`) by
    # running `bash --login` inside isolated Docker task containers so `/etc/profile`
    # and login `PATH` entries (conda/uv/cargo/nvm) load as tasks expect, while
    # keeping `bash --norc --noprofile` on host subprocess sandboxes to avoid
    # loading developer host dotfiles during fast unit/simulated tests.
    shell_cmd = (
        "bash --login"
        if getattr(self.sandbox, "is_docker", False)
        else "bash --norc --noprofile"
    )
    start_cmd = (
        "export TERM=xterm-256color && "
        "export SHELL=/bin/bash && "
        f"tmux new-session {env_opts}-x {self._pane_width} -y {self._pane_height} "
        f"-d -s {shlex.quote(self._session_name)} "
        f"-c {shlex.quote(self.sandbox.workdir)} {shlex.quote(shell_cmd)}"
    )
    res = self.sandbox.exec(start_cmd, timeout_sec=15.0)
    if res.return_code != 0:
      raise RuntimeError(
          f"Failed to start tmux session {self._session_name!r}: {res.stderr}"
      )

    self.sandbox.exec(
        "tmux set-option -g history-limit 10000000", timeout_sec=10.0
    )
    # Give bash a brief moment to render its initial prompt before Turn 1 captures the pane
    time.sleep(0.15)

  def stop(self) -> None:
    self.sandbox.exec(
        f"tmux kill-session -t {shlex.quote(self._session_name)} >/dev/null 2>&1 || true",
        timeout_sec=10.0,
    )

  def is_session_alive(self) -> bool:
    res = self.sandbox.exec(
        f"tmux has-session -t {shlex.quote(self._session_name)}",
        timeout_sec=10.0,
    )
    return res.return_code == 0

  def _is_enter_key(self, key: str) -> bool:
    return key in self._ENTER_KEYS

  def _ends_with_newline(self, key: str) -> bool:
    return re.search(self._ENDS_WITH_NEWLINE_PATTERN, key) is not None

  def _is_executing_command(self, key: str) -> bool:
    return self._is_enter_key(key) or self._ends_with_newline(key)

  def _prevent_execution(self, keys: list[str]) -> list[str]:
    out = list(keys)
    while out and self._is_executing_command(out[-1]):
      if self._is_enter_key(out[-1]):
        out.pop()
      else:
        stripped = out[-1].rstrip(self._NEWLINE_CHARS)
        if stripped:
          out[-1] = stripped
        else:
          out.pop()
    return out

  def _prepare_keys(
      self, keys: str | list[str], block: bool
  ) -> tuple[list[str], bool]:
    key_list = [keys] if isinstance(keys, str) else list(keys)
    if not block or not key_list or not self._is_executing_command(key_list[-1]):
      return key_list, False
    key_list = self._prevent_execution(key_list)
    key_list.extend([self._TMUX_COMPLETION_COMMAND, "Enter"])
    return key_list, True

  def _batch_keys_for_send(self, keys: list[str]) -> list[list[str]]:
    max_len = self._TMUX_SEND_KEYS_MAX_COMMAND_LENGTH
    prefix_len = self._utf8_len(self._send_keys_prefix)
    batches: list[list[str]] = []
    batch: list[str] = []
    batch_len = prefix_len

    for key in keys:
      escaped_len = self._utf8_len(shlex.quote(key))
      addition = 1 + escaped_len
      if batch and batch_len + addition > max_len:
        batches.append(batch)
        batch = []
        batch_len = prefix_len
      batch.append(key)
      batch_len += addition

    if batch:
      batches.append(batch)
    return batches

  def _is_command_too_long_error(self, res: ExecResult) -> bool:
    return res.return_code != 0 and self._TMUX_COMMAND_TOO_LONG_MARKER in (
        res.stderr or ""
    )

  def _paste_key(self, key: str) -> None:
    """Delivers large payloads (>16KB) via base64 chunks + `tmux load-buffer` / `paste-buffer`."""
    if not key:
      return
    token = uuid.uuid4().hex
    quoted_path = shlex.quote(f"/tmp/.terminus2-paste-{token}")
    buffer_name = f"t2-paste-{token}"
    payload = base64.b64encode(key.encode("utf-8")).decode("ascii")

    try:
      for offset in range(0, len(payload), self._PASTE_BASE64_CHUNK_LEN):
        chunk = payload[offset : offset + self._PASTE_BASE64_CHUNK_LEN]
        redirect = ">>" if offset else ">"
        res = self.sandbox.exec(
            f"printf %s {chunk} | base64 -d {redirect} {quoted_path}",
            timeout_sec=30.0,
        )
        if res.return_code != 0:
          raise RuntimeError(f"Failed staging tmux paste buffer: {res.stderr}")

      res = self.sandbox.exec(
          f"tmux load-buffer -b {buffer_name} {quoted_path} && "
          f"tmux paste-buffer -d -b {buffer_name} -t {shlex.quote(self._session_name)}",
          timeout_sec=30.0,
      )
      if res.return_code != 0:
        raise RuntimeError(f"Failed pasting tmux buffer: {res.stderr}")
    finally:
      self.sandbox.exec(f"rm -f {quoted_path}", timeout_sec=10.0)

  def _send_single_key(self, key: str) -> None:
    cmd = self._send_keys_command([key])
    res = self.sandbox.exec(cmd, timeout_sec=30.0)
    if res.return_code == 0:
      return
    if self._is_command_too_long_error(res):
      self._paste_key(key)
      return
    raise RuntimeError(f"tmux send-keys failed: {res.stderr}")

  def _send_key_batches(self, keys: list[str]) -> None:
    for batch in self._batch_keys_for_send(keys):
      cmd = self._send_keys_command(batch)
      res = self.sandbox.exec(cmd, timeout_sec=30.0)
      if res.return_code == 0:
        continue
      if self._is_command_too_long_error(res):
        for k in batch:
          self._send_single_key(k)
        continue
      raise RuntimeError(f"tmux send-keys batch failed: {res.stderr}")

  def _send_keys_to_session(self, keys: list[str]) -> None:
    batch: list[str] = []
    for key in keys:
      if not key:
        continue
      if self._key_requires_paste(key):
        if batch:
          self._send_key_batches(batch)
          batch.clear()
        self._paste_key(key)
      else:
        batch.append(key)
    if batch:
      self._send_key_batches(batch)

  def send_keys(
      self,
      keys: str | list[str],
      *,
      block: bool = False,
      min_timeout_sec: float = 0.0,
      max_timeout_sec: float = 180.0,
  ) -> None:
    """Sends `keys` to the tmux pane and waits `min_timeout_sec` (capped at 60s by loop)."""
    prepared_keys, is_blocking = self._prepare_keys(keys, block=block)
    if is_blocking:
      self._send_keys_to_session(prepared_keys)
      res = self.sandbox.exec(
          f"timeout {max_timeout_sec}s tmux wait done",
          timeout_sec=max_timeout_sec + 5.0,
      )
      if res.return_code != 0:
        raise TimeoutError(f"Command timed out after {max_timeout_sec} seconds")
      return

    t0 = time.monotonic()
    self._send_keys_to_session(prepared_keys)
    elapsed = time.monotonic() - t0
    if elapsed < min_timeout_sec:
      time.sleep(min_timeout_sec - elapsed)

  def capture_pane(self, capture_entire: bool = False) -> str:
    extra = "-S - " if capture_entire else ""
    res = self.sandbox.exec(
        f"tmux capture-pane -p {extra}-t {shlex.quote(self._session_name)}",
        timeout_sec=15.0,
    )
    return res.stdout or ""

  def _find_new_content(self, current_buffer: str) -> str | None:
    pb = "" if self._previous_buffer is None else self._previous_buffer.strip()
    if not pb:
      return current_buffer if current_buffer.strip() else None
    if pb in current_buffer:
      idx = current_buffer.index(pb)
      if "\n" in pb:
        return current_buffer[idx + pb.rfind("\n") :]
      return current_buffer[idx:]
    return None

  def get_incremental_output(self) -> str:
    """Returns `'New Terminal Output:\\n...'` since last call, or `'Current Terminal Screen:\\n...'`."""
    current_buffer = self.capture_pane(capture_entire=True)
    if self._previous_buffer is None:
      self._previous_buffer = current_buffer
      visible = self.capture_pane(capture_entire=False)
      return f"Current Terminal Screen:\n{visible}"

    new_content = self._find_new_content(current_buffer)
    self._previous_buffer = current_buffer
    if new_content is not None and new_content.strip():
      return f"New Terminal Output:\n{new_content}"

    visible = self.capture_pane(capture_entire=False)
    return f"Current Terminal Screen:\n{visible}"
