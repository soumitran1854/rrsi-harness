"""Stateless Gemini Client & Sequential Reserve API Key Pool (`llm_client.py`).

Key Design (Per User Architecture):
1. **Stateless Multi-Turn HTTP Protocol (`chat(messages, ...)`):**
   - Every LLM call sends the complete `messages` conversation array over REST
     (`contents: [{"role": "user"|"model", "parts": [{"text": ...}]}]`).
   - Because the LLM API itself holds zero server-side state, switching API keys
     on Turn `k` in the middle of a task is 100% seamless!
2. **Task-Sticky Load-Balancing + Mid-Task Failover (`SequentialReserveKeyPool`):**
   - **Per-Task Load Balancing:** Task 1 starts on `key#1` and uses `key#1` for all
     turns of Task 1. When Task 1 finishes cleanly, Task 2 advances to `key#2`
     (`key#1 -> key#2 -> ... -> key#N -> key#1`), balancing RPM/RPD quota smoothly
     across all configured Gemini API keys.
   - **Mid-Task Failover:** If the active key fails **midway through a task**
     (`HTTP 429` rate/quota cap, `500`/`502`/`503`/`504` server error, network
     timeout, or `401`/`403` revoked key), `SequentialReserveKeyPool` immediately
     switches to the next healthy key (`key#k -> key#(k+1)`) and retries that exact
     stateless turn without interrupting or restarting the task; the following task
     then advances from there to `key#(k+2)`.
3. **Tiered Model Routing (`GeminiTieredRouter`) & Scoped Provider (`TierScopedLLMProvider`):**
   - Rollout harnesses receive a `TierScopedLLMProvider` (`LLMProvider` contract)
     scoped strictly to the rollout worker tier (`flash` by default).
   - Meta-level RRSI roles (`argon` Proposer, `pro` Leakage Critic & Simplicity
     Pruner) use the same underlying `SequentialReserveKeyPool`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Callable, Literal, Sequence
import urllib.error
import urllib.request

from rrsi_exp.contracts import (
    ChatMessage,
    LLMConfigurationError,
    LLMContextOverflowError,
    LLMInfrastructureError,
    LLMProvider,
    LLMResponse,
    LLMResponseValidationError,
)

CanonicalModelTier = Literal["rollout", "critic", "proposer"]
ModelTier = Literal["rollout", "critic", "proposer", "flash", "pro", "argon"]

_TIER_ROLE_MAP: dict[str, CanonicalModelTier] = {
    "rollout": "rollout",
    "flash": "rollout",
    "critic": "critic",
    "pro": "critic",
    "proposer": "proposer",
    "argon": "proposer",
}


def normalize_model_tier(tier: str) -> CanonicalModelTier:
  """Maps any role tier (or legacy `flash`/`pro`/`argon` alias) to `'rollout' | 'critic' | 'proposer'`."""
  norm = _TIER_ROLE_MAP.get(str(tier or "").strip().lower())
  if norm is None:
    raise ValueError(
        f"Unknown model role tier: {tier!r} (expected 'rollout', 'critic', or 'proposer')"
    )
  return norm

RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
NON_RETRYABLE_CONFIG_HTTP_CODES = frozenset({400, 401, 403, 404})
VALID_FINISH_REASONS = frozenset({"STOP", "END_TURN", "", None})

_UNSET = object()


def mask_api_key(key: str) -> str:
  """Returns a safe redacted representation (e.g. `...9f2a`), never exposing full keys."""
  clean = key.strip()
  if len(clean) <= 6:
    return "***"
  return f"...{clean[-4:]}"


def _is_prompt_context_limit_400(err_body: str) -> bool:
  """Detects HTTP 400 errors caused by the request prompt exceeding the input/context token limit."""
  low = (err_body or "").lower()
  markers = (
      "input token count",
      "input token limit",
      "exceeds the maximum number of tokens",
      "maximum context length",
      "context_length_exceeded",
      "context length exceeded",
      "context window",
      "prompt is too long",
      "prompt too long",
      "too many input tokens",
      "request payload size exceeds",
  )
  return any(m in low for m in markers)


def parse_api_keys_text(raw_text: str) -> list[str]:
  """Extracts API keys from multiline or comma-separated text (ignoring `#` comments)."""
  keys: list[str] = []
  for raw_line in raw_text.splitlines():
    line = raw_line.split("#", 1)[0].strip()
    if not line:
      continue
    if "=" in line and not line.startswith("AIza"):
      _, line = line.split("=", 1)
      line = line.strip().strip('"').strip("'")
    for token in re.split(r"[,\s;]+", line):
      tok = token.strip().strip('"').strip("'")
      if tok:
        keys.append(tok)
  return keys


def discover_api_keys_from_env(include_single_env: bool = True) -> list[str]:
  """Discovers and deduplicates Gemini API keys in deterministic priority order."""
  collected: list[str] = []

  keys_file = os.environ.get("GEMINI_API_KEYS_FILE", "").strip()
  if keys_file:
    p = Path(keys_file).expanduser()
    if p.exists() and p.is_file():
      collected.extend(parse_api_keys_text(p.read_text(encoding="utf-8")))

  multi_raw = os.environ.get("GEMINI_API_KEYS", "").strip()
  if multi_raw:
    collected.extend(parse_api_keys_text(multi_raw))

  for idx in range(1, 25):
    indexed_val = os.environ.get(f"GEMINI_API_KEY_{idx}", "").strip()
    if indexed_val:
      collected.extend(parse_api_keys_text(indexed_val))

  if include_single_env:
    single_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if single_val:
      collected.extend(parse_api_keys_text(single_val))

  deduped: list[str] = []
  seen: set[str] = set()
  for k in collected:
    if k not in seen:
      seen.add(k)
      deduped.append(k)
  return deduped


@dataclass
class _KeySlot:
  """Runtime state for a single API key slot in `SequentialReserveKeyPool`."""

  index: int
  slot_id: str
  api_key: str
  masked: str
  request_timestamps: deque[float] = field(default_factory=deque)
  cooldown_until: float = 0.0
  consecutive_failures: int = 0
  total_calls: int = 0
  rate_limit_hits: int = 0
  transient_errors: int = 0
  disabled: bool = False
  disabled_reason: str = ""


@dataclass
class _WorkerKeyShard:
  """Dedicated slice of API keys (e.g., 1 primary + 1 backup) owned by one parallel trial worker."""

  worker_id: int
  label: str
  slot_indices: list[int]
  active_pos: int = 0
  tasks_started: int = 0
  leased_by_thread: int | None = None


class SequentialReserveKeyPool:
  """Task-Sticky Load-Balancing + Per-Worker Primary/Backup Sharded API Key Manager.

  Behavior:
  - Sequential mode (`num_workers == 1`): sticks to `active_index` within a task and
    rotates `key#1 -> key#2 -> ... -> key#N` across tasks with mid-task reserve failover.
  - Parallel sharded mode (`configure_worker_shards(num_workers)` with `num_workers > 1`):
    partitions the `N` keys across `W` parallel workers (e.g., `10` keys / `5` workers =
    `2` dedicated keys per worker: `[primary, backup]`). Each worker round-robins between
    its own 2 keys across tasks and fails over immediately to its dedicated backup key
    on `429` / `5xx` / timeout / `401` without colliding with other workers.
  """

  def __init__(
      self,
      keys: Sequence[str],
      rpm_limit_per_key: int = 60,
      cooldown_base_sec: float = 30.0,
      max_cooldown_sec: float = 300.0,
      verbose_failover: bool = False,
  ):
    deduped: list[str] = []
    seen: set[str] = set()
    for k in keys:
      clean = str(k).strip()
      if clean and clean not in seen:
        seen.add(clean)
        deduped.append(clean)

    self._slots: list[_KeySlot] = [
        _KeySlot(
            index=i,
            slot_id=f"key#{i + 1}",
            api_key=k,
            masked=mask_api_key(k),
        )
        for i, k in enumerate(deduped)
    ]
    self.rpm_limit_per_key = rpm_limit_per_key
    self.cooldown_base_sec = cooldown_base_sec
    self.max_cooldown_sec = max_cooldown_sec
    self.verbose_failover = verbose_failover
    self._lock = threading.Lock()
    self._tls = threading.local()
    self._active_index: int = 0
    self._tasks_started: int = 0
    self._worker_shards: list[_WorkerKeyShard] = []
    self._next_worker_cursor: int = 0
    self.failover_events: list[dict[str, Any]] = []
    self.task_rotation_events: list[dict[str, Any]] = []

  def configure_worker_shards(self, num_workers: int) -> list[dict[str, Any]]:
    """Partitions configured API keys into `num_workers` disjoint `[primary, backup, ...]` shards."""
    with self._lock:
      n = len(self._slots)
      if num_workers <= 1 or n <= 1:
        self._worker_shards = []
        self._next_worker_cursor = 0
        return []
      eff_w = min(int(num_workers), n)
      shards: list[_WorkerKeyShard] = []
      for w in range(eff_w):
        start_i = (w * n) // eff_w
        end_i = ((w + 1) * n) // eff_w
        indices = list(range(start_i, end_i))
        shards.append(
            _WorkerKeyShard(
                worker_id=w,
                label=f"worker#{w + 1}",
                slot_indices=indices,
            )
        )
      self._worker_shards = shards
      self._next_worker_cursor = 0
      return self._worker_shards_summary_unlocked()

  def _worker_shards_summary_unlocked(self) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sh in self._worker_shards:
      if not sh.slot_indices:
        continue
      prim_idx = sh.slot_indices[sh.active_pos % len(sh.slot_indices)]
      backups = [
          self._slots[idx].slot_id
          for pos, idx in enumerate(sh.slot_indices)
          if pos != (sh.active_pos % len(sh.slot_indices))
      ]
      out.append({
          "worker": sh.label,
          "slots": [self._slots[idx].slot_id for idx in sh.slot_indices],
          "active_primary": self._slots[prim_idx].slot_id,
          "backup_slots": backups,
          "tasks_started": sh.tasks_started,
      })
    return out

  def worker_shards_summary(self) -> list[dict[str, Any]]:
    with self._lock:
      return self._worker_shards_summary_unlocked()

  def __len__(self) -> int:
    return len(self._slots)

  @property
  def active_slot_id(self) -> str | None:
    with self._lock:
      if not self._slots:
        return None
      return self._slots[self._active_index].slot_id

  def standby_reserve_count(self) -> int:
    with self._lock:
      now = time.monotonic()
      return sum(
          1
          for i, s in enumerate(self._slots)
          if i != self._active_index and not s.disabled and s.cooldown_until <= now
      )

  def begin_task_session(self, task_label: str = "") -> str | None:
    """Leases a dedicated worker shard (in parallel mode) and round-robins its `[primary, backup]` keys."""
    tid = threading.get_ident()
    with self._lock:
      if not self._slots:
        return None
      self._tasks_started += 1

      if self._worker_shards:
        for sh in self._worker_shards:
          if sh.leased_by_thread == tid:
            sh.leased_by_thread = None
        w_count = len(self._worker_shards)
        chosen: _WorkerKeyShard | None = None
        for offset in range(w_count):
          cand_sh = self._worker_shards[(self._next_worker_cursor + offset) % w_count]
          if cand_sh.leased_by_thread is None and cand_sh.slot_indices:
            chosen = cand_sh
            break
        if chosen is None:
          chosen = self._worker_shards[self._next_worker_cursor % w_count]
        self._next_worker_cursor = (chosen.worker_id + 1) % w_count
        chosen.leased_by_thread = tid
        self._tls.worker_id = chosen.worker_id

        chosen.tasks_started += 1
        k_len = len(chosen.slot_indices)
        now = time.monotonic()
        prev_idx = chosen.slot_indices[chosen.active_pos % k_len]
        if chosen.tasks_started == 1:
          # On Worker w's 1st task, prefer its 1st key (`primary`), falling back to `backup` if cooling
          for pos in range(k_len):
            s = self._slots[chosen.slot_indices[pos]]
            if not s.disabled and s.cooldown_until <= now:
              chosen.active_pos = pos
              break
        elif k_len > 1:
          # Across subsequent tasks on Worker w, round-robin between its 2 keys (`primary <-> backup`)
          for step in range(1, k_len + 1):
            cand_pos = (chosen.active_pos + step) % k_len
            s = self._slots[chosen.slot_indices[cand_pos]]
            if not s.disabled and s.cooldown_until <= now:
              chosen.active_pos = cand_pos
              break
          new_idx = chosen.slot_indices[chosen.active_pos % k_len]
          if new_idx != prev_idx:
            self.task_rotation_events.append({
                "task_index": self._tasks_started,
                "worker": chosen.label,
                "task_label": task_label,
                "from_slot": self._slots[prev_idx].slot_id,
                "to_slot": self._slots[new_idx].slot_id,
            })
        return self._slots[chosen.slot_indices[chosen.active_pos % k_len]].slot_id

      self._tls.worker_id = None
      if self._tasks_started == 1 or len(self._slots) == 1:
        return self._slots[self._active_index].slot_id

      now = time.monotonic()
      n = len(self._slots)
      prev_slot = self._slots[self._active_index]
      for offset in range(1, n + 1):
        cand_idx = (self._active_index + offset) % n
        cand = self._slots[cand_idx]
        if cand.disabled or cand.cooldown_until > now:
          continue
        self._active_index = cand_idx
        if cand_idx != prev_slot.index:
          self.task_rotation_events.append({
              "task_index": self._tasks_started,
              "task_label": task_label,
              "from_slot": prev_slot.slot_id,
              "to_slot": cand.slot_id,
          })
        return cand.slot_id
      return self._slots[self._active_index].slot_id

  def end_task_session(self) -> None:
    """Releases the current thread's dedicated worker shard lease when a trial completes."""
    tid = threading.get_ident()
    with self._lock:
      for sh in self._worker_shards:
        if sh.leased_by_thread == tid:
          sh.leased_by_thread = None
      self._tls.worker_id = None

  def _prune_timestamps(self, slot: _KeySlot, now: float) -> None:
    while slot.request_timestamps and (now - slot.request_timestamps[0]) >= 60.0:
      slot.request_timestamps.popleft()

  def acquire_active_slot(
      self,
      exclude_slot_ids: set[str] | None = None,
      sleep_fn: Callable[[float], None] | None = None,
  ) -> _KeySlot:
    """Returns the active key slot for the calling worker shard (or sequential active index)."""
    if not self._slots:
      raise LLMConfigurationError(
          "No Gemini API keys configured. Add keys to `config/api_keys.txt`, "
          "set `GEMINI_API_KEYS` / `GEMINI_API_KEY`, or pass `--api-keys-file`."
      )

    while True:
      wait_sec: float | None = None
      with self._lock:
        enabled_slots = [s for s in self._slots if not s.disabled]
        if not enabled_slots:
          reasons = "; ".join(
              f"{s.slot_id} ({s.masked}): {s.disabled_reason}" for s in self._slots
          )
          raise LLMConfigurationError(
              f"All configured Gemini API keys failed authentication: {reasons}"
          )

        now = time.monotonic()
        n = len(self._slots)
        effective_exclude = (
            exclude_slot_ids
            if (
                exclude_slot_ids
                and any(s.slot_id not in exclude_slot_ids for s in enabled_slots)
            )
            else None
        )

        w_id = getattr(self._tls, "worker_id", None)
        if (
            self._worker_shards
            and w_id is not None
            and 0 <= int(w_id) < len(self._worker_shards)
        ):
          sh = self._worker_shards[int(w_id)]
          k_len = len(sh.slot_indices)
          shard_ordered = [
              sh.slot_indices[(sh.active_pos + pos) % k_len]
              for pos in range(k_len)
          ]
          shard_set = set(shard_ordered)
          emergency_tail = [i for i in range(n) if i not in shard_set]

          # 1. Try worker's own `[primary, backup]` pair first!
          for rank, idx in enumerate(shard_ordered):
            slot = self._slots[idx]
            if slot.disabled:
              continue
            if effective_exclude and slot.slot_id in effective_exclude:
              continue
            self._prune_timestamps(slot, now)
            if slot.cooldown_until > now:
              continue
            if (
                self.rpm_limit_per_key > 0
                and len(slot.request_timestamps) >= self.rpm_limit_per_key
            ):
              continue
            if rank > 0:
              prev_idx = shard_ordered[0]
              sh.active_pos = sh.slot_indices.index(idx)
              self.failover_events.append({
                  "worker": sh.label,
                  "from_slot": self._slots[prev_idx].slot_id,
                  "to_slot": slot.slot_id,
                  "reason": "worker_primary_unavailable_or_rpm_full",
              })
            slot.request_timestamps.append(now)
            slot.total_calls += 1
            return slot

          # If worker's own keys are healthy (not error-cooling) and merely at 60-RPM window cap,
          # wait gently on the worker's own pair before stealing another worker's keys!
          healthy_shard_slots = [
              self._slots[idx]
              for idx in shard_ordered
              if not self._slots[idx].disabled
              and self._slots[idx].cooldown_until <= now
              and not (effective_exclude and self._slots[idx].slot_id in effective_exclude)
          ]
          if healthy_shard_slots and self.rpm_limit_per_key > 0:
            waits_sh = []
            for s in healthy_shard_slots:
              self._prune_timestamps(s, now)
              if s.request_timestamps:
                waits_sh.append(
                    max(0.05, 60.0 - (now - s.request_timestamps[0]) + 0.05)
                )
            if waits_sh:
              wait_sec = min(waits_sh)

          # 2. Emergency fallback only when BOTH keys in this worker's shard are cooling/disabled
          if wait_sec is None:
            for idx in emergency_tail:
              slot = self._slots[idx]
              if slot.disabled:
                continue
              if effective_exclude and slot.slot_id in effective_exclude:
                continue
              self._prune_timestamps(slot, now)
              if slot.cooldown_until > now:
                continue
              if (
                  self.rpm_limit_per_key > 0
                  and len(slot.request_timestamps) >= self.rpm_limit_per_key
              ):
                continue
              slot.request_timestamps.append(now)
              slot.total_calls += 1
              return slot
        else:
          # Ordered scan starting strictly at `self._active_index` (sticky primary!)
          for offset in range(n):
            idx = (self._active_index + offset) % n
            slot = self._slots[idx]
            if slot.disabled:
              continue
            if effective_exclude and slot.slot_id in effective_exclude:
              continue
            self._prune_timestamps(slot, now)
            if slot.cooldown_until > now:
              continue

            # If our sticky active key is healthy (not in error cooldown) and merely at its
            # 60s local RPM window cap, wait gently on the active key rather than burning reserve keys!
            if (
                offset == 0
                and self.rpm_limit_per_key > 0
                and len(slot.request_timestamps) >= self.rpm_limit_per_key
            ):
              wait_sec = max(
                  0.05, 60.0 - (now - slot.request_timestamps[0]) + 0.05
              )
              break

            if (
                self.rpm_limit_per_key > 0
                and len(slot.request_timestamps) >= self.rpm_limit_per_key
            ):
              continue

            if idx != self._active_index:
              prev_slot = self._slots[self._active_index]
              self._active_index = idx
              self.failover_events.append({
                  "from_slot": prev_slot.slot_id,
                  "to_slot": slot.slot_id,
                  "reason": "active_slot_unavailable",
              })
            slot.request_timestamps.append(now)
            slot.total_calls += 1
            return slot

        if wait_sec is None:
          # Every enabled key is currently cooling down; compute shortest wait
          waits: list[float] = []
          for slot in enabled_slots:
            self._prune_timestamps(slot, now)
            w = max(0.0, slot.cooldown_until - now)
            if (
                self.rpm_limit_per_key > 0
                and len(slot.request_timestamps) >= self.rpm_limit_per_key
            ):
              w = max(w, 60.0 - (now - slot.request_timestamps[0]) + 0.05)
            waits.append(max(0.05, w))
          wait_sec = min(waits) if waits else 0.2

      if wait_sec and wait_sec > 0:
        planned = min(wait_sec, 5.0)
        if callable(sleep_fn):
          sleep_fn(planned)
        else:
          time.sleep(planned)

  def report_success(self, slot: _KeySlot) -> None:
    with self._lock:
      slot.consecutive_failures = 0
      slot.cooldown_until = 0.0

  def failover_from_slot(
      self,
      failed_slot: _KeySlot,
      reason: str,
      *,
      is_rate_limit: bool = False,
      permanent_disable: bool = False,
  ) -> bool:
    """Marks `failed_slot` failed and promotes the worker's backup key (or next standby reserve key)."""
    with self._lock:
      now = time.monotonic()
      if permanent_disable:
        failed_slot.disabled = True
        failed_slot.disabled_reason = reason
      else:
        failed_slot.consecutive_failures += 1
        if is_rate_limit:
          failed_slot.rate_limit_hits += 1
        else:
          failed_slot.transient_errors += 1
        duration = min(
            self.max_cooldown_sec,
            self.cooldown_base_sec * (2 ** (failed_slot.consecutive_failures - 1))
            + random.uniform(0.05, 0.35),
        )
        failed_slot.cooldown_until = now + duration

      w_id = getattr(self._tls, "worker_id", None)
      if (
          self._worker_shards
          and w_id is not None
          and 0 <= int(w_id) < len(self._worker_shards)
      ):
        sh = self._worker_shards[int(w_id)]
        for pos, idx in enumerate(sh.slot_indices):
          if idx == failed_slot.index:
            continue
          cand = self._slots[idx]
          if cand.disabled or cand.cooldown_until > now:
            continue
          sh.active_pos = pos
          event = {
              "worker": sh.label,
              "from_slot": failed_slot.slot_id,
              "to_slot": cand.slot_id,
              "reason": reason,
              "permanent": permanent_disable,
          }
          self.failover_events.append(event)
          if self.verbose_failover:
            print(
                f"  [API Key Failover | {sh.label}] {failed_slot.slot_id} ({failed_slot.masked}) "
                f"failed ({reason}) -> promoted backup {cand.slot_id} ({cand.masked})"
            )
          return True

      n = len(self._slots)
      for offset in range(1, n):
        cand_idx = (failed_slot.index + offset) % n
        cand = self._slots[cand_idx]
        if cand.disabled or cand.cooldown_until > now:
          continue
        if w_id is None:
          self._active_index = cand_idx
        event = {
            "from_slot": failed_slot.slot_id,
            "to_slot": cand.slot_id,
            "reason": reason,
            "permanent": permanent_disable,
        }
        self.failover_events.append(event)
        if self.verbose_failover:
          print(
              f"  [API Key Failover] {failed_slot.slot_id} ({failed_slot.masked}) "
              f"failed ({reason}) -> promoted reserve {cand.slot_id} ({cand.masked})"
          )
        return True
      return False

  def summary(self) -> list[dict[str, Any]]:
    with self._lock:
      now = time.monotonic()
      shard_role_by_idx: dict[int, tuple[str, str]] = {}
      for sh in self._worker_shards:
        if not sh.slot_indices:
          continue
        prim_idx = sh.slot_indices[sh.active_pos % len(sh.slot_indices)]
        for idx in sh.slot_indices:
          role = "worker_primary" if idx == prim_idx else "worker_backup"
          shard_role_by_idx[idx] = (sh.label, role)
      return [
          {
              "slot_id": s.slot_id,
              "masked_key": s.masked,
              "worker": shard_role_by_idx[s.index][0]
              if s.index in shard_role_by_idx
              else "",
              "role": shard_role_by_idx[s.index][1]
              if s.index in shard_role_by_idx
              else (
                  "active_primary"
                  if s.index == self._active_index
                  else "standby_reserve"
              ),
              "enabled": not s.disabled,
              "total_calls": s.total_calls,
              "rate_limit_hits": s.rate_limit_hits,
              "transient_errors": s.transient_errors,
              "cooling_down_sec": round(max(0.0, s.cooldown_until - now), 1),
              "disabled_reason": s.disabled_reason,
          }
          for s in self._slots
      ]


@dataclass
class GeminiModelConfig:
  """Configuration for role-based Gemini model tiers (`rollout`, `critic`, `proposer`), keys, and budgets."""

  rollout_model: str = "gemini-3.5-flash-lite"
  critic_model: str = "gemini-3.8-flash"
  proposer_model: str = "gemini-3.1-pro-preview"
  # Optional legacy keyword aliases (mapped automatically to canonical fields if provided)
  flash_model: str | None = None
  pro_model: str | None = None
  argon_model: str | None = None
  api_key: Any = _UNSET
  api_keys: list[str] | None = None
  api_keys_file: str | Path | None = None
  api_base: str | None = field(
      default_factory=lambda: os.environ.get("GEMINI_API_BASE")
  )
  timeout_sec: float = 180.0
  max_retries: int = 6
  base_backoff_sec: float = 2.0
  rate_limit_base_backoff_sec: float = 15.0
  max_backoff_sec: float = 120.0
  rpm_limit: int = 60
  verbose_failover: bool = True

  # Thinking budgets per role tier (0 disables thinking on rollout worker)
  rollout_thinking_budget: int = 0
  critic_thinking_budget: int = 2048
  proposer_thinking_budget: int = 4096
  flash_thinking_budget: int | None = None
  pro_thinking_budget: int | None = None
  argon_thinking_budget: int | None = None

  # Context & output token budgets
  rollout_context_window_tokens: int = 128_000
  rollout_max_output_tokens: int = 8192
  critic_max_output_tokens: int = 8192
  proposer_max_output_tokens: int = 16384
  flash_context_window_tokens: int | None = None
  flash_max_output_tokens: int | None = None
  pro_max_output_tokens: int | None = None
  argon_max_output_tokens: int | None = None

  def __post_init__(self) -> None:
    if self.flash_model is not None:
      self.rollout_model = self.flash_model
    self.flash_model = self.rollout_model
    if self.pro_model is not None:
      self.critic_model = self.pro_model
    self.pro_model = self.critic_model
    if self.argon_model is not None:
      self.proposer_model = self.argon_model
    self.argon_model = self.proposer_model

    if self.flash_thinking_budget is not None:
      self.rollout_thinking_budget = self.flash_thinking_budget
    self.flash_thinking_budget = self.rollout_thinking_budget
    if self.pro_thinking_budget is not None:
      self.critic_thinking_budget = self.pro_thinking_budget
    self.pro_thinking_budget = self.critic_thinking_budget
    if self.argon_thinking_budget is not None:
      self.proposer_thinking_budget = self.argon_thinking_budget
    self.argon_thinking_budget = self.proposer_thinking_budget

    if self.flash_context_window_tokens is not None:
      self.rollout_context_window_tokens = self.flash_context_window_tokens
    self.flash_context_window_tokens = self.rollout_context_window_tokens
    if self.flash_max_output_tokens is not None:
      self.rollout_max_output_tokens = self.flash_max_output_tokens
    self.flash_max_output_tokens = self.rollout_max_output_tokens
    if self.pro_max_output_tokens is not None:
      self.critic_max_output_tokens = self.pro_max_output_tokens
    self.pro_max_output_tokens = self.critic_max_output_tokens
    if self.argon_max_output_tokens is not None:
      self.proposer_max_output_tokens = self.argon_max_output_tokens
    self.argon_max_output_tokens = self.proposer_max_output_tokens

    explicit_none = self.api_key is None
    if self.api_key is _UNSET:
      self.api_key = os.environ.get("GEMINI_API_KEY")

    resolved: list[str] = []
    if self.api_keys:
      for k in self.api_keys:
        resolved.extend(parse_api_keys_text(str(k)))
    if self.api_keys_file:
      kf = Path(self.api_keys_file).expanduser()
      if not kf.exists():
        raise LLMConfigurationError(f"API keys file does not exist: {kf}")
      resolved.extend(parse_api_keys_text(kf.read_text(encoding="utf-8")))

    if not resolved:
      if explicit_none and not self.api_keys and not self.api_keys_file:
        resolved = []
      elif isinstance(self.api_key, str) and self.api_key.strip():
        env_multi = discover_api_keys_from_env(include_single_env=False)
        resolved.extend(parse_api_keys_text(self.api_key))
        resolved.extend(env_multi)
      else:
        resolved.extend(discover_api_keys_from_env(include_single_env=True))

    deduped: list[str] = []
    seen: set[str] = set()
    for k in resolved:
      if k not in seen:
        seen.add(k)
        deduped.append(k)

    self.api_keys = deduped
    self.api_key = deduped[0] if deduped else None


class TrialBackoffTracker:
  """Thread-safe mutable accumulator shared between a trial thread and its Timer watchdog."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._wait_sec: float = 0.0
    self._inflight_start: float | None = None

  def add(self, sec: float) -> None:
    if sec > 0:
      with self._lock:
        self._wait_sec += float(sec)

  def sleep(self, duration_sec: float) -> None:
    """Sleeps `duration_sec` while exposing live in-flight wait time to Timer threads."""
    if duration_sec <= 0:
      return
    with self._lock:
      self._inflight_start = time.monotonic()
    try:
      time.sleep(duration_sec)
    finally:
      with self._lock:
        if self._inflight_start is not None:
          self._wait_sec += max(0.0, time.monotonic() - self._inflight_start)
          self._inflight_start = None

  @property
  def value(self) -> float:
    with self._lock:
      inflight = (
          max(0.0, time.monotonic() - self._inflight_start)
          if self._inflight_start is not None
          else 0.0
      )
      return self._wait_sec + inflight


class GeminiTieredRouter:
  """Stateless Gemini client with sequential standby API key failover."""

  def __init__(
      self,
      config: GeminiModelConfig | None = None,
      simulated_responder: Any | None = None,
  ):
    self.config = config or GeminiModelConfig()
    self.simulated_responder = simulated_responder
    self.key_pool = SequentialReserveKeyPool(
        keys=self.config.api_keys or [],
        rpm_limit_per_key=self.config.rpm_limit,
        cooldown_base_sec=self.config.rate_limit_base_backoff_sec,
        max_cooldown_sec=self.config.max_backoff_sec,
        verbose_failover=self.config.verbose_failover,
    )
    self.call_history: list[dict[str, Any]] = []
    self.detailed_call_log: list[dict[str, Any]] = []
    self.meta_log_path: Path | None = None
    self._call_seq: int = 0
    self._trial_tls = threading.local()
    self._backoff_by_thread: dict[int, TrialBackoffTracker] = {}
    self._lock = threading.Lock()
    self._tiers_without_thinking_support: set[str] = set()

  def _append_meta_call_if_configured_unlocked(
      self, detailed_entry: dict[str, Any]
  ) -> None:
    """Streams RRSI meta-calls (`analyze:`, `propose:`, `critic:`, `pruner:`) live to disk."""
    if self.meta_log_path is None:
      return
    tag = str(detailed_entry.get("call_tag", ""))
    if tag.startswith(("rollout:", "summarize:", "smoke_test")):
      return
    try:
      self.meta_log_path.parent.mkdir(parents=True, exist_ok=True)
      with self.meta_log_path.open("a", encoding="utf-8") as mf:
        mf.write(json.dumps(detailed_entry) + "\n")
    except Exception:
      pass

  def begin_trial_telemetry(self) -> TrialBackoffTracker:
    """Starts per-trial telemetry and returns a cross-thread `TrialBackoffTracker`."""
    tracker = TrialBackoffTracker()
    tid = threading.get_ident()
    self._trial_tls.active_calls = []
    self._trial_tls.backoff_tracker = tracker
    with self._lock:
      self._backoff_by_thread[tid] = tracker
    return tracker

  def _sleep_with_trial_backoff(self, duration_sec: float) -> None:
    tracker: TrialBackoffTracker | None = getattr(
        self._trial_tls, "backoff_tracker", None
    )
    if tracker is not None:
      tracker.sleep(duration_sec)
    elif duration_sec > 0:
      time.sleep(duration_sec)

  def current_trial_backoff_wait_sec(self) -> float:
    tracker: TrialBackoffTracker | None = getattr(
        self._trial_tls, "backoff_tracker", None
    )
    return tracker.value if tracker is not None else 0.0

  def backoff_wait_for_thread(self, thread_id: int) -> float:
    """Returns accumulated backoff seconds for `thread_id` (callable from a Timer thread)."""
    with self._lock:
      tracker = self._backoff_by_thread.get(thread_id)
    return tracker.value if tracker is not None else 0.0

  def peek_trial_telemetry(self) -> list[dict[str, Any]]:
    """Returns a snapshot of thread-local captured LLM calls so far without clearing them."""
    return list(getattr(self._trial_tls, "active_calls", None) or [])

  def end_trial_telemetry(self) -> list[dict[str, Any]]:
    """Returns and clears thread-local captured LLM calls for the completed trial."""
    captured = list(getattr(self._trial_tls, "active_calls", None) or [])
    tid = threading.get_ident()
    self._trial_tls.active_calls = None
    self._trial_tls.backoff_tracker = None
    with self._lock:
      self._backoff_by_thread.pop(tid, None)
    return captured

  @property
  def num_api_keys(self) -> int:
    return len(self.key_pool)

  def scoped_provider(self, tier: ModelTier = "rollout") -> "TierScopedLLMProvider":
    """Creates a harness-facing `LLMProvider` bound to a single role tier."""
    return TierScopedLLMProvider(router=self, tier=normalize_model_tier(tier))

  def resolve_model(self, tier: ModelTier) -> str:
    norm = normalize_model_tier(tier)
    if norm == "rollout":
      return self.config.rollout_model
    if norm == "critic":
      return self.config.critic_model
    if norm == "proposer":
      return self.config.proposer_model
    raise ValueError(f"Unknown model role tier: {tier}")

  def resolve_thinking_budget(self, tier: ModelTier) -> int:
    norm = normalize_model_tier(tier)
    if norm in self._tiers_without_thinking_support:
      return 0
    if norm == "rollout":
      return self.config.rollout_thinking_budget
    if norm == "critic":
      return self.config.critic_thinking_budget
    if norm == "proposer":
      return self.config.proposer_thinking_budget
    return 0

  def resolve_default_max_output_tokens(self, tier: ModelTier) -> int:
    norm = normalize_model_tier(tier)
    if norm == "rollout":
      return self.config.rollout_max_output_tokens
    if norm == "critic":
      return self.config.critic_max_output_tokens
    if norm == "proposer":
      return self.config.proposer_max_output_tokens
    return 8192

  def smoke_test_tiers(
      self, tiers: Sequence[ModelTier] = ("rollout", "critic", "proposer")
  ) -> dict[str, str]:
    """Runs one lightweight connectivity check per role tier on the primary active key."""
    verified: dict[str, str] = {}
    for raw_tier in tiers:
      tier = normalize_model_tier(raw_tier)
      model_name = self.resolve_model(tier)
      if self.simulated_responder is not None:
        verified[tier] = f"{model_name} (simulated)"
        continue
      res = self.generate(
          tier=tier,
          prompt='Return JSON: {"ok": true}',
          system_instruction="You are a connectivity check. Respond with JSON.",
          temperature=0.0,
          max_output_tokens=128,
          json_mode=True,
          required_json_keys=("ok",),
          seed=1,
          call_tag=f"smoke_test_{tier}",
      )
      verified[tier] = (
          f"{res.model_name} via {res.key_slot_id} (OK, {res.latency_ms:.0f}ms)"
      )
    return verified

  def generate(
      self,
      tier: ModelTier,
      prompt: str,
      system_instruction: str | None = None,
      temperature: float = 0.2,
      max_output_tokens: int | None = None,
      json_mode: bool = True,
      required_json_keys: Sequence[str] | None = None,
      seed: int | None = None,
      call_tag: str = "general",
  ) -> LLMResponse:
    """Single-turn convenience wrapper around stateless `chat(...)`."""
    return self.chat_for_tier(
        tier=tier,
        messages=[ChatMessage(role="user", content=prompt)],
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        json_mode=json_mode,
        required_json_keys=required_json_keys,
        seed=seed,
        call_tag=call_tag,
    )

  def chat_for_tier(
      self,
      tier: ModelTier,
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
    """Executes a stateless multi-turn inference call with reserve key failover."""
    if not messages:
      raise ValueError("`messages` must contain at least one `ChatMessage`.")

    tier = normalize_model_tier(tier)
    model_name = self.resolve_model(tier)
    thinking_budget = self.resolve_thinking_budget(tier)
    requested_max_tokens = (
        max_output_tokens
        if max_output_tokens is not None
        else self.resolve_default_max_output_tokens(tier)
    )
    t0 = time.monotonic()
    ts_utc = datetime.now(timezone.utc).isoformat()
    serialized_messages = [
        {
            "index": idx,
            "role": m.role,
            "content": m.content,
            "chars": len(m.content),
        }
        for idx, m in enumerate(messages)
    ]
    try:
      if self.simulated_responder is not None:
        result = self._call_simulated(
            tier=tier,
            model_name=model_name,
            messages=messages,
            system_instruction=system_instruction,
            json_mode=json_mode,
            required_json_keys=required_json_keys,
            seed=seed,
            call_tag=call_tag,
            t0=t0,
        )
      elif len(self.key_pool) > 0:
        result = self._call_live_with_reserve_failover(
            tier=tier,
            model_name=model_name,
            messages=messages,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=requested_max_tokens,
            thinking_budget=thinking_budget,
            json_mode=json_mode,
            required_json_keys=required_json_keys,
            seed=seed,
            call_tag=call_tag,
        )
      else:
        raise LLMConfigurationError(
            f"Cannot call {model_name} (tier={tier}): No Gemini API keys configured "
            "(add keys to `config/api_keys.txt`, set `GEMINI_API_KEYS` / `GEMINI_API_KEY`, "
            "or pass `--api-keys-file`) and `--simulate` was not enabled."
        )
    except LLMResponseValidationError as val_err:
      if val_err.total_tokens > 0:
        with self._lock:
          self._call_seq += 1
          call_id = self._call_seq
          err_summary = {
              "call_id": call_id,
              "timestamp_utc": ts_utc,
              "tier": tier,
              "model_name": model_name,
              "key_slot_id": "validation_error",
              "call_tag": call_tag,
              "num_messages": len(messages),
              "prompt_tokens": val_err.prompt_tokens,
              "completion_tokens": val_err.completion_tokens,
              "thoughts_tokens": val_err.thoughts_tokens,
              "total_tokens": val_err.total_tokens,
              "finish_reason": "MAX_TOKENS_OR_INVALID",
              "seed_used": seed,
              "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
          }
          self.call_history.append(err_summary)
          err_detailed = {
              **err_summary,
              "temperature": temperature,
              "max_output_tokens": requested_max_tokens,
              "thinking_budget": thinking_budget,
              "json_mode": json_mode,
              "system_instruction": system_instruction,
              "context_chars": sum(len(m.content) for m in messages),
              "request_messages": serialized_messages,
              "response_text": f"[LLMResponseValidationError: {val_err}]",
          }
          self.detailed_call_log.append(err_detailed)
          self._append_meta_call_if_configured_unlocked(err_detailed)
        trial_bucket = getattr(self._trial_tls, "active_calls", None)
        if isinstance(trial_bucket, list):
          trial_bucket.append(err_detailed)
      raise
    with self._lock:
      self._call_seq += 1
      call_id = self._call_seq
      summary_entry = {
          "call_id": call_id,
          "timestamp_utc": ts_utc,
          "tier": tier,
          "model_name": model_name,
          "key_slot_id": result.key_slot_id or "simulated",
          "call_tag": call_tag,
          "num_messages": len(messages),
          "prompt_tokens": result.prompt_tokens,
          "completion_tokens": result.completion_tokens,
          "thoughts_tokens": result.thoughts_tokens,
          "total_tokens": result.total_tokens,
          "finish_reason": result.finish_reason,
          "seed_used": result.seed_used,
          "latency_ms": round(result.latency_ms, 2),
      }
      self.call_history.append(summary_entry)
      detailed_entry = {
          **summary_entry,
          "temperature": temperature,
          "max_output_tokens": requested_max_tokens,
          "thinking_budget": thinking_budget,
          "json_mode": json_mode,
          "system_instruction": system_instruction,
          "context_chars": sum(len(m.content) for m in messages),
          "request_messages": serialized_messages,
          "response_text": result.content,
      }
      self.detailed_call_log.append(detailed_entry)
      self._append_meta_call_if_configured_unlocked(detailed_entry)

    trial_bucket = getattr(self._trial_tls, "active_calls", None)
    if isinstance(trial_bucket, list):
      trial_bucket.append(detailed_entry)
    return result

  def _call_simulated(
      self,
      tier: ModelTier,
      model_name: str,
      messages: Sequence[ChatMessage],
      system_instruction: str | None,
      json_mode: bool,
      required_json_keys: Sequence[str] | None,
      seed: int | None,
      call_tag: str,
      t0: float,
  ) -> LLMResponse:
    latest_prompt = messages[-1].content
    full_text = "\n".join(m.content for m in messages)
    try:
      content = self.simulated_responder(
          tier=tier,
          model_name=model_name,
          prompt=latest_prompt,
          messages=messages,
          system_instruction=system_instruction,
          call_tag=call_tag,
          seed=seed,
      )
    except TypeError:
      # Backward compatibility for simple mock callables without `messages` kwarg
      content = self.simulated_responder(
          tier=tier,
          model_name=model_name,
          prompt=latest_prompt,
          system_instruction=system_instruction,
          call_tag=call_tag,
          seed=seed,
      )
    latency_ms = (time.monotonic() - t0) * 1000.0
    prompt_tokens = max(1, len(full_text) // 4)
    completion_tokens = max(1, len(content) // 4)
    thoughts_tokens = (
        0
        if normalize_model_tier(tier) == "rollout"
        else max(0, self.resolve_thinking_budget(tier) // 16)
    )
    total_tokens = prompt_tokens + completion_tokens + thoughts_tokens
    parsed_json = None
    if json_mode:
      parsed_json = self._validate_json_payload(content, required_json_keys)
    return LLMResponse(
        content=content,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thoughts_tokens=thoughts_tokens,
        total_tokens=total_tokens,
        finish_reason="STOP",
        latency_ms=latency_ms,
        seed_used=seed,
        parsed_json=parsed_json,
        key_slot_id="simulated",
    )

  def _validate_json_payload(
      self, content: str, required_keys: Sequence[str] | None
  ) -> dict[str, Any]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
      lines = cleaned.splitlines()
      if len(lines) >= 3:
        cleaned = "\n".join(lines[1:-1]).strip()
    try:
      parsed = json.loads(cleaned, strict=False)
    except json.JSONDecodeError as exc:
      raise LLMResponseValidationError(
          f"Model returned invalid JSON: {exc}. Raw prefix: {content[:200]!r}"
      ) from exc
    if not isinstance(parsed, dict):
      raise LLMResponseValidationError(
          f"Expected JSON object (dict), got {type(parsed).__name__}"
      )
    if required_keys:
      missing = [k for k in required_keys if k not in parsed]
      if missing:
        raise LLMResponseValidationError(
            f"JSON response missing required schema keys {missing}. "
            f"Got keys: {list(parsed.keys())}"
        )
    return parsed

  def _call_live_with_reserve_failover(
      self,
      tier: ModelTier,
      model_name: str,
      messages: Sequence[ChatMessage],
      system_instruction: str | None,
      temperature: float,
      max_output_tokens: int,
      thinking_budget: int,
      json_mode: bool,
      required_json_keys: Sequence[str] | None,
      seed: int | None,
      call_tag: str,
  ) -> LLMResponse:
    last_error: Exception | None = None
    pool_size = len(self.key_pool)
    total_attempts = max(
        1,
        self.config.max_retries + 1,
        (pool_size + 2) if (pool_size > 1 and self.config.max_retries > 0) else 1,
    )
    failed_slots_this_call: set[str] = set()
    validation_failures = 0
    burned_prompt_tokens = 0
    burned_completion_tokens = 0
    burned_thoughts_tokens = 0
    burned_total_tokens = 0

    for attempt in range(total_attempts):
      attempt_seed = (seed + attempt * 1009) if seed is not None else None
      attempt_thinking = (
          0 if tier in self._tiers_without_thinking_support else thinking_budget
      )
      t0 = time.monotonic()
      is_rate_limit = False
      promoted_reserve = False
      slot = self.key_pool.acquire_active_slot(
          exclude_slot_ids=failed_slots_this_call,
          sleep_fn=self._sleep_with_trial_backoff,
      )

      try:
        if self.config.api_base:
          res = self._call_openai_compat_once(
              api_key=slot.api_key,
              key_slot_id=slot.slot_id,
              model_name=model_name,
              messages=messages,
              system_instruction=system_instruction,
              temperature=temperature,
              max_output_tokens=max_output_tokens,
              json_mode=json_mode,
              seed=attempt_seed,
              t0=t0,
          )
        else:
          res = self._call_google_rest_once(
              api_key=slot.api_key,
              key_slot_id=slot.slot_id,
              tier=tier,
              model_name=model_name,
              messages=messages,
              system_instruction=system_instruction,
              temperature=temperature,
              max_output_tokens=max_output_tokens,
              thinking_budget=attempt_thinking,
              json_mode=json_mode,
              seed=attempt_seed,
              t0=t0,
          )
        if json_mode:
          try:
            res.parsed_json = self._validate_json_payload(
                res.content, required_json_keys
            )
          except LLMResponseValidationError as schema_err:
            schema_err.prompt_tokens = res.prompt_tokens
            schema_err.completion_tokens = res.completion_tokens
            schema_err.thoughts_tokens = res.thoughts_tokens
            schema_err.total_tokens = res.total_tokens
            raise schema_err
        if burned_total_tokens > 0:
          res.prompt_tokens += burned_prompt_tokens
          res.completion_tokens += burned_completion_tokens
          res.thoughts_tokens += burned_thoughts_tokens
          res.total_tokens += burned_total_tokens
        self.key_pool.report_success(slot)
        return res

      except LLMConfigurationError:
        raise
      except urllib.error.HTTPError as http_err:
        err_body = ""
        try:
          err_body = http_err.read().decode("utf-8", errors="replace")[:500]
        except Exception:
          pass

        if (
            http_err.code == 400
            and attempt_thinking > 0
            and (
                "thinking" in err_body.lower()
                or "thinkingconfig" in err_body.lower()
            )
        ):
          self._tiers_without_thinking_support.add(tier)
          continue

        # Distinguish rollout HTTP 400 caused by prompt exceeding input/context limit
        # (a real harness/context-management failure -> reward 0, NOT infra, no retry!)
        # from other single-trial HTTP 400s (bad UTF-8 / filter -> per-trial infra_error).
        if http_err.code == 400 and call_tag.startswith(("rollout:", "summarize:")):
          if _is_prompt_context_limit_400(err_body):
            raise LLMContextOverflowError(
                f"Prompt exceeded model input/context limit on {model_name} via "
                f"{slot.slot_id} ({slot.masked}, call_tag={call_tag}): {err_body}"
            ) from http_err
          raise LLMInfrastructureError(
              f"Single-trial HTTP 400 from {model_name} via {slot.slot_id} "
              f"({slot.masked}, call_tag={call_tag}): {http_err.reason}. Body: {err_body}"
          ) from http_err

        # Mid-task failover on invalid/revoked key (401/403) if reserve keys exist!
        if http_err.code in (401, 403) and pool_size > 1:
          failed_slots_this_call.add(slot.slot_id)
          promoted_reserve = self.key_pool.failover_from_slot(
              slot,
              f"HTTP {http_err.code}: {http_err.reason}",
              permanent_disable=True,
          )
          if promoted_reserve and attempt < total_attempts - 1:
            continue

        if http_err.code in NON_RETRYABLE_CONFIG_HTTP_CODES:
          raise LLMConfigurationError(
              f"Non-retryable HTTP {http_err.code} from {model_name} via "
              f"{slot.slot_id} ({slot.masked}, call_tag={call_tag}): "
              f"{http_err.reason}. Body: {err_body}"
          ) from http_err

        is_rate_limit = http_err.code == 429
        failed_slots_this_call.add(slot.slot_id)
        promoted_reserve = self.key_pool.failover_from_slot(
            slot,
            f"HTTP {http_err.code}: {http_err.reason}",
            is_rate_limit=is_rate_limit,
            permanent_disable=False,
        )
        last_error = LLMInfrastructureError(
            f"HTTP {http_err.code} from {model_name} via {slot.slot_id} "
            f"({slot.masked}, call_tag={call_tag}): {http_err.reason}. Body: {err_body}"
        )
        if http_err.code not in RETRYABLE_HTTP_CODES:
          raise last_error from http_err

      except (urllib.error.URLError, TimeoutError) as net_err:
        failed_slots_this_call.add(slot.slot_id)
        promoted_reserve = self.key_pool.failover_from_slot(
            slot,
            f"Network/timeout: {net_err}",
            is_rate_limit=False,
            permanent_disable=False,
        )
        last_error = LLMInfrastructureError(
            f"Network/timeout error calling {model_name} via {slot.slot_id} "
            f"(call_tag={call_tag}): {net_err}"
        )
      except LLMResponseValidationError as val_err:
        # Response validation error (`MAX_TOKENS` / schema) is NOT an API key failure;
        # keep the same active key, accumulate burned tokens, and cap retries at
        # `max_retries` (do NOT multiply by `pool_size` reserve keys!).
        validation_failures += 1
        burned_prompt_tokens += val_err.prompt_tokens
        burned_completion_tokens += val_err.completion_tokens
        burned_thoughts_tokens += val_err.thoughts_tokens
        burned_total_tokens += val_err.total_tokens
        val_err.prompt_tokens = burned_prompt_tokens
        val_err.completion_tokens = burned_completion_tokens
        val_err.thoughts_tokens = burned_thoughts_tokens
        val_err.total_tokens = burned_total_tokens
        last_error = val_err
        if validation_failures > self.config.max_retries:
          raise val_err

      if attempt < total_attempts - 1:
        if promoted_reserve:
          # Standby reserve key was just promoted—retry immediately without sleeping!
          self._sleep_with_trial_backoff(0.02)
        else:
          base = (
              self.config.rate_limit_base_backoff_sec
              if is_rate_limit
              else self.config.base_backoff_sec
          )
          backoff = min(
              self.config.max_backoff_sec,
              base * (2 ** min(attempt, 4)) + random.uniform(0.05, 0.35),
          )
          self._sleep_with_trial_backoff(backoff)

    assert last_error is not None
    raise last_error

  def _call_google_rest_once(
      self,
      api_key: str,
      key_slot_id: str,
      tier: ModelTier,
      model_name: str,
      messages: Sequence[ChatMessage],
      system_instruction: str | None,
      temperature: float,
      max_output_tokens: int,
      thinking_budget: int,
      json_mode: bool,
      seed: int | None,
      t0: float,
  ) -> LLMResponse:
    """Calls Google Generative Language REST API with multi-turn `contents` and `x-goog-api-key` header."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent"
    )
    effective_max_output = (
        max_output_tokens + thinking_budget
        if thinking_budget > 0
        else max_output_tokens
    )
    gen_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": effective_max_output,
    }
    if json_mode:
      gen_config["responseMimeType"] = "application/json"
    if seed is not None:
      gen_config["seed"] = int(seed)
    if thinking_budget > 0 and tier not in self._tiers_without_thinking_support:
      gen_config["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

    contents: list[dict[str, Any]] = []
    for msg in messages:
      gemini_role = "model" if msg.role == "assistant" else "user"
      contents.append({"role": gemini_role, "parts": [{"text": msg.content}]})

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": gen_config,
    }
    if system_instruction:
      payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
      body = json.loads(resp.read().decode("utf-8"))

    usage = body.get("usageMetadata", {})
    prompt_tokens = int(usage.get("promptTokenCount", 0))
    completion_tokens = int(usage.get("candidatesTokenCount", 0))
    thoughts_tokens = int(usage.get("thoughtsTokenCount", 0))
    total_tokens = int(
        usage.get(
            "totalTokenCount",
            prompt_tokens + completion_tokens + thoughts_tokens,
        )
    )

    candidates = body.get("candidates") or []
    if not candidates:
      prompt_feedback = body.get("promptFeedback", {})
      raise LLMResponseValidationError(
          f"Gemini returned 0 candidates for {model_name}. promptFeedback={prompt_feedback}",
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          thoughts_tokens=thoughts_tokens,
          total_tokens=total_tokens,
      )

    cand0 = candidates[0]
    finish_reason = str(cand0.get("finishReason", "STOP"))
    if finish_reason == "MAX_TOKENS":
      raise LLMResponseValidationError(
          f"Response truncated (`finishReason=MAX_TOKENS`) on {model_name} "
          f"(effective maxOutputTokens={effective_max_output}).",
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          thoughts_tokens=thoughts_tokens,
          total_tokens=total_tokens,
      )
    if finish_reason not in VALID_FINISH_REASONS:
      raise LLMResponseValidationError(
          f"Abnormal finishReason={finish_reason!r} from {model_name}.",
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          thoughts_tokens=thoughts_tokens,
          total_tokens=total_tokens,
      )

    parts = cand0.get("content", {}).get("parts", [])
    text_chunks: list[str] = []
    for p in parts:
      if not p.get("thought", False) and "text" in p:
        text_chunks.append(str(p["text"]))
    content = "".join(text_chunks)
    latency_ms = (time.monotonic() - t0) * 1000.0

    return LLMResponse(
        content=content,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thoughts_tokens=thoughts_tokens,
        total_tokens=total_tokens,
        finish_reason=finish_reason,
        latency_ms=latency_ms,
        seed_used=seed,
        key_slot_id=key_slot_id,
    )

  def _call_openai_compat_once(
      self,
      api_key: str,
      key_slot_id: str,
      model_name: str,
      messages: Sequence[ChatMessage],
      system_instruction: str | None,
      temperature: float,
      max_output_tokens: int,
      json_mode: bool,
      seed: int | None,
      t0: float,
  ) -> LLMResponse:
    """Optional OpenAI-compatible `/chat/completions` endpoint support."""
    assert self.config.api_base is not None
    url = self.config.api_base.rstrip("/") + "/chat/completions"
    oai_msgs: list[dict[str, str]] = []
    if system_instruction:
      oai_msgs.append({"role": "system", "content": system_instruction})
    for m in messages:
      oai_msgs.append({"role": m.role, "content": m.content})

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": oai_msgs,
        "temperature": temperature,
        "max_tokens": max_output_tokens,
    }
    if json_mode:
      payload["response_format"] = {"type": "json_object"}
    if seed is not None:
      payload["seed"] = int(seed)

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
      body = json.loads(resp.read().decode("utf-8"))

    usage = body.get("usage", {})
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    total_tokens = int(
        usage.get("total_tokens", prompt_tokens + completion_tokens)
    )

    choices = body.get("choices") or []
    if not choices:
      raise LLMResponseValidationError(
          f"0 choices returned from {url}",
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          total_tokens=total_tokens,
      )
    choice0 = choices[0]
    finish_reason_raw = str(choice0.get("finish_reason", "stop")).upper()
    if finish_reason_raw == "LENGTH":
      raise LLMResponseValidationError(
          f"Response truncated (`finish_reason=length`) on {model_name}.",
          prompt_tokens=prompt_tokens,
          completion_tokens=completion_tokens,
          total_tokens=total_tokens,
      )
    content = str(choice0.get("message", {}).get("content", ""))
    latency_ms = (time.monotonic() - t0) * 1000.0
    return LLMResponse(
        content=content,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thoughts_tokens=0,
        total_tokens=total_tokens,
        finish_reason="STOP",
        latency_ms=latency_ms,
        seed_used=seed,
        key_slot_id=key_slot_id,
    )

  def summarize_usage(self) -> dict[str, Any]:
    summary: dict[str, dict[str, Any]] = {}
    with self._lock:
      history_snapshot = list(self.call_history)
    for rec in history_snapshot:
      t = rec["tier"]
      if t not in summary:
        summary[t] = {
            "model_name": rec["model_name"],
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "thoughts_tokens": 0,
            "total_tokens": 0,
        }
      summary[t]["calls"] += 1
      summary[t]["prompt_tokens"] += rec["prompt_tokens"]
      summary[t]["completion_tokens"] += rec["completion_tokens"]
      summary[t]["thoughts_tokens"] += rec["thoughts_tokens"]
      summary[t]["total_tokens"] += rec["total_tokens"]
    return {
        "by_tier": summary,
        "api_key_pool": self.key_pool.summary(),
        "worker_shards": self.key_pool.worker_shards_summary(),
        "failover_events": list(self.key_pool.failover_events),
        "task_rotation_events": list(self.key_pool.task_rotation_events),
    }


class TierScopedLLMProvider(LLMProvider):
  """Harness-facing `LLMProvider` adapter scoped to a single role tier (default: `rollout`)."""

  def __init__(self, router: GeminiTieredRouter, tier: ModelTier = "rollout"):
    self._router = router
    self._tier: ModelTier = normalize_model_tier(tier)

  def begin_task_session(self, task_label: str = "") -> str | None:
    """Leases a dedicated worker shard (or rotates active key) at task boundaries."""
    return self._router.key_pool.begin_task_session(task_label=task_label)

  def end_task_session(self) -> None:
    """Releases the calling worker thread's shard lease at task completion."""
    self._router.key_pool.end_task_session()

  def begin_trial_telemetry(self) -> TrialBackoffTracker:
    return self._router.begin_trial_telemetry()

  def peek_trial_telemetry(self) -> list[dict[str, Any]]:
    return self._router.peek_trial_telemetry()

  def end_trial_telemetry(self) -> list[dict[str, Any]]:
    return self._router.end_trial_telemetry()

  def backoff_wait_for_thread(self, thread_id: int) -> float:
    return self._router.backoff_wait_for_thread(thread_id)

  @property
  def backoff_wait_sec(self) -> float:
    return self._router.current_trial_backoff_wait_sec()

  @property
  def context_window_tokens(self) -> int:
    return self._router.config.flash_context_window_tokens

  @property
  def max_output_tokens(self) -> int:
    return self._router.resolve_default_max_output_tokens(self._tier)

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
    return self._router.chat_for_tier(
        tier=self._tier,
        messages=messages,
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        json_mode=json_mode,
        required_json_keys=required_json_keys,
        seed=seed,
        call_tag=call_tag,
    )
