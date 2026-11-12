"""Unit tests for Stateless Gemini Client & Sequential Reserve API Key Pool (`llm_client.py`)."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
import urllib.error

from rrsi_exp.contracts import (
    ChatMessage,
    LLMConfigurationError,
    LLMContextOverflowError,
    LLMInfrastructureError,
    LLMResponseValidationError,
)
from rrsi_exp.llm_client import (
    GeminiModelConfig,
    GeminiTieredRouter,
    SequentialReserveKeyPool,
    parse_api_keys_text,
)


def _make_google_http_response(
    text: str = '{"ok": true}',
    finish_reason: str = "STOP",
    prompt_tokens: int = 40,
    candidates_tokens: int = 15,
    thoughts_tokens: int = 25,
) -> io.BytesIO:
  payload = {
      "candidates": [{
          "content": {"parts": [{"text": text}]},
          "finishReason": finish_reason,
      }],
      "usageMetadata": {
          "promptTokenCount": prompt_tokens,
          "candidatesTokenCount": candidates_tokens,
          "thoughtsTokenCount": thoughts_tokens,
      },
  }
  return io.BytesIO(json.dumps(payload).encode("utf-8"))


class TestSequentialReserveClient(unittest.TestCase):

  def test_parse_api_keys_text_and_file(self) -> None:
    raw = """
    # Primary & 6 reserve keys
    AIzaSyKeyOne1111
    GEMINI_API_KEY_2 = "AIzaSyKeyTwo2222" # inline comment
    AIzaSyKeyThree3333, AIzaSyKeyFour4444; AIzaSyKeyOne1111
    """
    parsed = parse_api_keys_text(raw)
    self.assertEqual(
        parsed,
        [
            "AIzaSyKeyOne1111",
            "AIzaSyKeyTwo2222",
            "AIzaSyKeyThree3333",
            "AIzaSyKeyFour4444",
            "AIzaSyKeyOne1111",
        ],
    )
    with tempfile.TemporaryDirectory() as tmp:
      kf = Path(tmp) / "keys.txt"
      kf.write_text(raw, encoding="utf-8")
      cfg = GeminiModelConfig(api_key=None, api_keys_file=kf)
      self.assertEqual(
          cfg.api_keys,
          [
              "AIzaSyKeyOne1111",
              "AIzaSyKeyTwo2222",
              "AIzaSyKeyThree3333",
              "AIzaSyKeyFour4444",
          ],
      )

  def test_single_task_sticks_to_one_key_and_multi_task_rotates_with_failover(
      self,
  ) -> None:
    seven_keys = [f"AIzaSyTestKeyNumber{i:04d}" for i in range(1, 8)]
    pool = SequentialReserveKeyPool(keys=seven_keys, rpm_limit_per_key=100)
    self.assertEqual(pool.active_slot_id, "key#1")
    self.assertEqual(pool.standby_reserve_count(), 6)

    # Task 1 starts on key#1 and sticks to key#1 for all 20 turns when healthy
    self.assertEqual(pool.begin_task_session("task_1"), "key#1")
    for _ in range(20):
      slot = pool.acquire_active_slot()
      self.assertEqual(slot.slot_id, "key#1")
      pool.report_success(slot)

    self.assertEqual(pool.summary()[0]["total_calls"], 20)
    self.assertEqual(pool.failover_events, [])
    self.assertEqual(pool.task_rotation_events, [])

    # Task 2 rotates cleanly to key#2!
    self.assertEqual(pool.begin_task_session("task_2"), "key#2")
    slot_t2_turn1 = pool.acquire_active_slot()
    self.assertEqual(slot_t2_turn1.slot_id, "key#2")
    pool.report_success(slot_t2_turn1)

    # Mid-task failure on key#2 during Task 2 Turn 2 -> promotes key#3 immediately!
    slot_t2_turn2_fail = pool.acquire_active_slot()
    self.assertEqual(slot_t2_turn2_fail.slot_id, "key#2")
    promoted = pool.failover_from_slot(
        slot_t2_turn2_fail, "HTTP 429", is_rate_limit=True
    )
    self.assertTrue(promoted)
    slot_t2_turn2_retry = pool.acquire_active_slot()
    self.assertEqual(slot_t2_turn2_retry.slot_id, "key#3")
    pool.report_success(slot_t2_turn2_retry)

    # Remaining turn of Task 2 stays sticky on key#3
    slot_t2_turn3 = pool.acquire_active_slot()
    self.assertEqual(slot_t2_turn3.slot_id, "key#3")
    pool.report_success(slot_t2_turn3)

    # Task 3 rotates from key#3 to key#4!
    self.assertEqual(pool.begin_task_session("task_3"), "key#4")
    slot_t3 = pool.acquire_active_slot()
    self.assertEqual(slot_t3.slot_id, "key#4")
    pool.report_success(slot_t3)

    self.assertEqual(len(pool.task_rotation_events), 2)
    self.assertEqual(pool.task_rotation_events[0]["to_slot"], "key#2")
    self.assertEqual(pool.task_rotation_events[1]["to_slot"], "key#4")

  def test_mid_task_failover_on_429_preserves_stateless_chat_history(self) -> None:
    seven_keys = [f"AIzaSyReserveKey{i:04d}" for i in range(1, 8)]
    cfg = GeminiModelConfig(
        api_keys=seven_keys,
        rpm_limit=120,
        rate_limit_base_backoff_sec=30.0,
        verbose_failover=False,
    )
    router = GeminiTieredRouter(config=cfg)
    provider = router.scoped_provider("flash")

    observed_calls: list[tuple[str, int]] = []

    def fake_urlopen(req, timeout=180.0):
      del timeout
      headers = {k.lower(): v for k, v in req.header_items()}
      used_key = headers["x-goog-api-key"]
      body = json.loads(req.data.decode("utf-8"))
      observed_calls.append((used_key, len(body["contents"])))

      # Key #1 succeeds on Turns 1 & 2, then hits HTTP 429 mid-task on Turn 3!
      if used_key == seven_keys[0] and len(body["contents"]) >= 5:
        raise urllib.error.HTTPError(
            req.full_url,
            429,
            "Resource Exhausted",
            {},
            io.BytesIO(b'{"error": "quota exceeded"}'),
        )
      return _make_google_http_response(
          text=json.dumps({
              "analysis": "ok",
              "plan": "next",
              "commands": [],
              "task_complete": False,
          })
      )

    messages: list[ChatMessage] = []
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
      for turn in range(1, 5):
        messages.append(ChatMessage(role="user", content=f"Turn {turn} observation"))
        res = provider.chat(messages, call_tag=f"rollout:taskA:t{turn}")
        messages.append(ChatMessage(role="assistant", content=res.content))
        if turn <= 2:
          self.assertEqual(res.key_slot_id, "key#1")
        else:
          # Turn 3 seamlessly failed over to key#2 mid-task, and Turn 4 stayed on key#2!
          self.assertEqual(res.key_slot_id, "key#2")

    # Turn 1 (1 msg, key#1), Turn 2 (3 msgs, key#1), Turn 3 attempt 1 (5 msgs, key#1 -> 429),
    # Turn 3 retry (5 msgs, key#2 -> 200), Turn 4 (7 msgs, key#2 -> 200)
    self.assertEqual(
        observed_calls,
        [
            (seven_keys[0], 1),
            (seven_keys[0], 3),
            (seven_keys[0], 5),
            (seven_keys[1], 5),
            (seven_keys[1], 7),
        ],
    )
    self.assertEqual(len(router.key_pool.failover_events), 1)
    self.assertEqual(router.key_pool.failover_events[0]["from_slot"], "key#1")
    self.assertEqual(router.key_pool.failover_events[0]["to_slot"], "key#2")

    # Keys #3..#7 remained completely untouched in standby reserve!
    for entry in router.key_pool.summary()[2:]:
      self.assertEqual(entry["total_calls"], 0)

  def test_mid_task_failover_on_401_disables_key1_while_400_aborts_immediately(
      self,
  ) -> None:
    keys = ["AIzaSyRevokedKey1111", "AIzaSyHealthyKey2222", "AIzaSyReserveKey3333"]
    cfg = GeminiModelConfig(api_keys=keys, verbose_failover=False)
    router = GeminiTieredRouter(config=cfg)

    def fake_401_then_ok(req, timeout=180.0):
      del timeout
      headers = {k.lower(): v for k, v in req.header_items()}
      if headers["x-goog-api-key"] == keys[0]:
        raise urllib.error.HTTPError(
            req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"invalid key")
        )
      return _make_google_http_response(text='{"ok": true}')

    with patch("urllib.request.urlopen", side_effect=fake_401_then_ok):
      res = router.generate(
          tier="flash",
          prompt="ping",
          json_mode=True,
          required_json_keys=("ok",),
      )
    self.assertEqual(res.key_slot_id, "key#2")
    summary = router.key_pool.summary()
    self.assertFalse(summary[0]["enabled"])
    self.assertTrue(summary[1]["enabled"])
    self.assertEqual(summary[2]["total_calls"], 0)

    # HTTP 400 (bad request payload) must raise LLMConfigurationError immediately without burning key#3
    def fake_400(req, timeout=180.0):
      del timeout
      raise urllib.error.HTTPError(
          req.full_url, 400, "Bad Request", {}, io.BytesIO(b"malformed schema")
      )

    with patch("urllib.request.urlopen", side_effect=fake_400):
      with self.assertRaises(LLMConfigurationError):
        router.generate(tier="flash", prompt="bad", json_mode=False)
    self.assertEqual(router.key_pool.summary()[2]["total_calls"], 0)

  def test_header_security_thinking_tokens_and_max_tokens_detection(self) -> None:
    secret_key = "AIzaSySuperSecret9876"
    cfg = GeminiModelConfig(api_keys=[secret_key], max_retries=0, verbose_failover=False)
    router = GeminiTieredRouter(config=cfg)

    captured_urls: list[str] = []
    captured_headers: list[dict[str, str]] = []

    def fake_ok(req, timeout=180.0):
      del timeout
      captured_urls.append(req.full_url)
      captured_headers.append({k.lower(): v for k, v in req.header_items()})
      return _make_google_http_response(
          text='{"verdict": "clean"}',
          finish_reason="STOP",
          prompt_tokens=100,
          candidates_tokens=30,
          thoughts_tokens=70,
      )

    with patch("urllib.request.urlopen", side_effect=fake_ok):
      res = router.generate(
          tier="pro",
          prompt="audit",
          json_mode=True,
          required_json_keys=("verdict",),
      )

    self.assertNotIn(secret_key, captured_urls[0])
    self.assertNotIn("key=", captured_urls[0])
    self.assertEqual(captured_headers[0].get("x-goog-api-key"), secret_key)
    self.assertEqual(res.prompt_tokens, 100)
    self.assertEqual(res.completion_tokens, 30)
    self.assertEqual(res.thoughts_tokens, 70)
    self.assertEqual(res.total_tokens, 200)

    # Verify MAX_TOKENS raises LLMResponseValidationError instead of silently returning truncated JSON
    def fake_truncated(req, timeout=180.0):
      del req, timeout
      return _make_google_http_response(
          text='{"verdict": "trunc',
          finish_reason="MAX_TOKENS",
      )

    with patch("urllib.request.urlopen", side_effect=fake_truncated):
      with self.assertRaises(LLMResponseValidationError) as ctx:
        router.generate(tier="pro", prompt="audit", json_mode=False)
    self.assertEqual(ctx.exception.prompt_tokens, 40)
    self.assertEqual(ctx.exception.completion_tokens, 15)
    self.assertEqual(ctx.exception.thoughts_tokens, 25)
    self.assertEqual(ctx.exception.total_tokens, 80)

  def test_rollout_http_400_isolation_and_max_tokens_retry_accounting(self) -> None:
    keys = ["AIzaSyActiveKey1111", "AIzaSyStandbyKey2222"]
    cfg = GeminiModelConfig(
        api_keys=keys, max_retries=1, verbose_failover=False
    )
    router = GeminiTieredRouter(config=cfg)

    def fake_400(req, timeout=180.0):
      del timeout
      raise urllib.error.HTTPError(
          req.full_url,
          400,
          "Bad Request",
          {},
          io.BytesIO(b'{"error": "invalid UTF-8 surrogate in terminal dump"}'),
      )

    # 1. Rollout / summarizer HTTP 400 isolates as single-trial LLMInfrastructureError
    # without touching standby key#2 or crashing the whole 20-round run!
    with patch("urllib.request.urlopen", side_effect=fake_400):
      with self.assertRaises(LLMInfrastructureError):
        router.scoped_provider("flash").chat(
            [ChatMessage(role="user", content="binary dump")],
            call_tag="rollout:task1:terminus-2:s0:t3",
        )
      with self.assertRaises(LLMInfrastructureError):
        router.scoped_provider("flash").chat(
            [ChatMessage(role="user", content="summary dump")],
            call_tag="summarize:task1:step1_summary:1",
        )
      # Non-rollout meta calls (`propose:`, `smoke_test_flash`, etc.) still fail fast with LLMConfigurationError
      with self.assertRaises(LLMConfigurationError):
        router.generate(
            tier="argon",
            prompt="bad meta payload",
            call_tag="propose:H0->H1",
        )
    self.assertEqual(router.key_pool.summary()[1]["total_calls"], 0)
    self.assertEqual(router.key_pool.failover_events, [])

    # 2. MAX_TOKENS across retries accumulates billed tokens across all failed attempts
    def fake_max_tokens(req, timeout=180.0):
      del req, timeout
      return _make_google_http_response(
          text="partial output",
          finish_reason="MAX_TOKENS",
          prompt_tokens=500,
          candidates_tokens=200,
          thoughts_tokens=300,
      )

    calls_before = len(router.call_history)
    with patch("urllib.request.urlopen", side_effect=fake_max_tokens):
      with self.assertRaises(LLMResponseValidationError) as ctx:
        router.scoped_provider("flash").chat(
            [ChatMessage(role="user", content="long turn")],
            call_tag="rollout:task1:terminus-2:s0:t4",
        )
    # max_retries=1 -> 2 attempts x (500 + 200 + 300 = 1000) = 2000 billed tokens!
    self.assertEqual(ctx.exception.prompt_tokens, 1000)
    self.assertEqual(ctx.exception.completion_tokens, 400)
    self.assertEqual(ctx.exception.thoughts_tokens, 600)
    self.assertEqual(ctx.exception.total_tokens, 2000)
    self.assertEqual(len(router.call_history) - calls_before, 1)
    self.assertEqual(router.call_history[-1]["total_tokens"], 2000)

    # 3. Rollout HTTP 400 from exceeding input/context token limit raises LLMContextOverflowError
    # immediately with ZERO retries and ZERO reserve-key failover!
    overflow_attempts = 0

    def fake_400_context_overflow(req, timeout=180.0):
      nonlocal overflow_attempts
      del timeout
      overflow_attempts += 1
      raise urllib.error.HTTPError(
          req.full_url,
          400,
          "Bad Request",
          {},
          io.BytesIO(
              b'{"error": {"message": "The input token count (142000) exceeds the maximum number of tokens allowed (128000)."}}'
          ),
      )

    with patch("urllib.request.urlopen", side_effect=fake_400_context_overflow):
      with self.assertRaises(LLMContextOverflowError):
        router.scoped_provider("flash").chat(
            [ChatMessage(role="user", content="huge prompt")],
            call_tag="rollout:task1:terminus-2:s0:t5",
        )
    self.assertEqual(overflow_attempts, 1)
    self.assertEqual(router.key_pool.summary()[1]["total_calls"], 0)

    # 4. Per-trial rate-limit/retry backoff wait tracking (`provider.backoff_wait_sec`)
    single_key_router = GeminiTieredRouter(
        config=GeminiModelConfig(
            api_keys=["AIzaSyOnlyKey0001"],
            max_retries=1,
            rate_limit_base_backoff_sec=0.12,
            verbose_failover=False,
        )
    )
    scoped = single_key_router.scoped_provider("flash")
    holder = scoped.begin_trial_telemetry()
    trial_tid = threading.get_ident()
    rate_calls = 0

    def fake_429_then_ok(req, timeout=180.0):
      nonlocal rate_calls
      del timeout
      rate_calls += 1
      if rate_calls == 1:
        raise urllib.error.HTTPError(
            req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"quota")
        )
      return _make_google_http_response(text='{"ok": true}')

    with patch("urllib.request.urlopen", side_effect=fake_429_then_ok):
      scoped.chat(
          [ChatMessage(role="user", content="hi")],
          call_tag="rollout:task1:terminus-2:s0:t1",
      )
    self.assertGreaterEqual(scoped.backoff_wait_sec, 0.12)

    # Verify a DIFFERENT thread (like `threading.Timer` watchdog) reads the exact
    # accumulated backoff via both `holder.value` and `backoff_wait_for_thread(trial_tid)`!
    other_thread_readings: list[float] = []

    def _inspect_from_timer_thread() -> None:
      other_thread_readings.append(holder.value)
      other_thread_readings.append(scoped.backoff_wait_for_thread(trial_tid))

    inspector = threading.Thread(target=_inspect_from_timer_thread)
    inspector.start()
    inspector.join(timeout=5.0)
    self.assertEqual(len(other_thread_readings), 2)
    self.assertGreaterEqual(other_thread_readings[0], 0.12)
    self.assertEqual(other_thread_readings[0], other_thread_readings[1])

    scoped.end_trial_telemetry()
    self.assertEqual(scoped.backoff_wait_sec, 0.0)
    self.assertEqual(scoped.backoff_wait_for_thread(trial_tid), 0.0)

  def test_five_workers_two_keys_round_robin_and_backup_failover(self) -> None:
    """Verifies 10 API keys split into 5 disjoint 2-key worker shards with round-robin & backup failover."""
    keys = [f"AIzaSyWorkerTestKey{i:02d}" for i in range(1, 11)]
    router = GeminiTieredRouter(
        config=GeminiModelConfig(api_keys=keys, verbose_failover=False)
    )
    shards = router.key_pool.configure_worker_shards(5)
    self.assertEqual(len(shards), 5)
    self.assertEqual(shards[0]["slots"], ["key#1", "key#2"])
    self.assertEqual(shards[1]["slots"], ["key#3", "key#4"])
    self.assertEqual(shards[2]["slots"], ["key#5", "key#6"])
    self.assertEqual(shards[3]["slots"], ["key#7", "key#8"])
    self.assertEqual(shards[4]["slots"], ["key#9", "key#10"])

    # 1. Five concurrent threads each acquire a disjoint `[primary, backup]` shard
    barrier = threading.Barrier(5)
    assigned_primaries: list[str] = []
    lock = threading.Lock()

    def _worker_task(idx: int) -> None:
      prov = router.scoped_provider("flash")
      slot_id = prov.begin_task_session(f"task_{idx}")
      try:
        barrier.wait(timeout=5.0)
        slot_used = router.key_pool.acquire_active_slot()
        with lock:
          assigned_primaries.append(slot_used.slot_id)
        self.assertEqual(slot_used.slot_id, slot_id)
      finally:
        prov.end_task_session()

    threads = [threading.Thread(target=_worker_task, args=(i,)) for i in range(5)]
    for t in threads:
      t.start()
    for t in threads:
      t.join(timeout=5.0)

    self.assertEqual(
        sorted(assigned_primaries),
        ["key#1", "key#3", "key#5", "key#7", "key#9"],
    )

    # 2. Next task on worker#1 round-robins from `key#1` -> `key#2`, and mid-task 429 fails over back to `key#1`!
    prov = router.scoped_provider("flash")
    second_task_slot = prov.begin_task_session("worker1_second_task")
    try:
      self.assertEqual(second_task_slot, "key#2")
      s2 = router.key_pool.acquire_active_slot()
      self.assertEqual(s2.slot_id, "key#2")
      promoted = router.key_pool.failover_from_slot(
          s2, "HTTP 429: quota", is_rate_limit=True
      )
      self.assertTrue(promoted)
      s_backup = router.key_pool.acquire_active_slot()
      self.assertEqual(s_backup.slot_id, "key#1")
    finally:
      prov.end_task_session()


if __name__ == "__main__":
  unittest.main()
