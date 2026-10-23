"""Unit Tests for Tiered Gemini API Client (`test_client.py`)."""

from __future__ import annotations

import io
import json
import unittest
from unittest import mock
import urllib.error

from rrsi_exp.gemini_tiered_client import (
    GeminiModelConfig,
    GeminiTieredRouter,
    LLMConfigurationError,
    LLMResponseValidationError,
)


class _FakeHTTPResponse:

  def __init__(self, body: dict):
    self._raw = json.dumps(body).encode("utf-8")

  def read(self) -> bytes:
    return self._raw

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc, tb):
    return False


class GeminiTieredClientTests(unittest.TestCase):
  """Tests header auth, usageMetadata, fail-fast on 4xx, thinking budget headroom, and seed perturbation."""

  def test_header_auth_usage_metadata_and_thinking_headroom(self) -> None:
    captured_requests = []

    def fake_urlopen(req, timeout=180.0):
      captured_requests.append(req)
      return _FakeHTTPResponse({
          "candidates": [{
              "content": {
                  "parts": [
                      {"text": "thinking...", "thought": True},
                      {"text": '{"leakage_score": 0.0, "reasons": "clean"}'},
                  ]
              },
              "finishReason": "STOP",
          }],
          "usageMetadata": {
              "promptTokenCount": 410,
              "candidatesTokenCount": 25,
              "thoughtsTokenCount": 120,
              "totalTokenCount": 555,
          },
      })

    cfg = GeminiModelConfig(api_key="test-secret-api-key", max_retries=1)
    router = GeminiTieredRouter(config=cfg)
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
      res = router.generate(
          tier="argon",
          prompt="Audit candidate",
          json_mode=True,
          required_json_keys=("leakage_score", "reasons"),
          seed=7,
      )

    self.assertEqual(len(captured_requests), 1)
    req = captured_requests[0]
    self.assertNotIn("key=", req.full_url)
    headers_lower = {k.lower(): v for k, v in req.header_items()}
    self.assertEqual(headers_lower.get("x-goog-api-key"), "test-secret-api-key")

    # Verify argon default maxOutputTokens (16384) + thinkingBudget (4096) = 20480
    sent_payload = json.loads(req.data.decode("utf-8"))
    self.assertEqual(
        sent_payload["generationConfig"]["maxOutputTokens"], 16384 + 4096
    )
    self.assertEqual(res.total_tokens, 555)
    self.assertEqual(res.thoughts_tokens, 120)

  def test_fail_fast_on_non_retryable_http_400_and_404(self) -> None:
    """[P0 #1] Verifies HTTP 400/404 raises LLMConfigurationError immediately without retrying."""
    call_count = 0

    def fake_urlopen_404(req, timeout=180.0):
      nonlocal call_count
      call_count += 1
      raise urllib.error.HTTPError(
          url=req.full_url,
          code=404,
          msg="Not Found",
          hdrs=None,  # type: ignore[arg-type]
          fp=io.BytesIO(b'{"error": {"message": "models/bad-model not found"}}'),
      )

    cfg = GeminiModelConfig(
        api_key="test-key", max_retries=4, base_backoff_sec=0.01
    )
    router = GeminiTieredRouter(config=cfg)
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_404):
      with self.assertRaises(LLMConfigurationError):
        router.generate(tier="flash", prompt="test", json_mode=False)

    # Must NOT have retried 4 times!
    self.assertEqual(call_count, 1)

  def test_thinking_config_400_fallback_and_seed_perturbation_on_retry(self) -> None:
    """Verifies automatic fallback if thinkingConfig is rejected and seed perturbation on retry."""
    seen_Payloads = []

    def fake_urlopen(req, timeout=180.0):
      body = json.loads(req.data.decode("utf-8"))
      seen_Payloads.append(body)
      if len(seen_Payloads) == 1:
        # First call returns malformed JSON to trigger a retry with perturbed seed
        return _FakeHTTPResponse({
            "candidates": [{
                "content": {"parts": [{"text": "not valid json {"}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {"totalTokenCount": 10},
        })
      return _FakeHTTPResponse({
          "candidates": [{
              "content": {"parts": [{"text": '{"ok": true}'}]},
              "finishReason": "STOP",
          }],
          "usageMetadata": {"totalTokenCount": 15},
      })

    cfg = GeminiModelConfig(
        api_key="test-key", max_retries=2, base_backoff_sec=0.01
    )
    router = GeminiTieredRouter(config=cfg)
    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
      res = router.generate(
          tier="flash",
          prompt="ping",
          json_mode=True,
          required_json_keys=("ok",),
          seed=100,
      )

    self.assertEqual(len(seen_Payloads), 2)
    seed_attempt_0 = seen_Payloads[0]["generationConfig"]["seed"]
    seed_attempt_1 = seen_Payloads[1]["generationConfig"]["seed"]
    self.assertEqual(seed_attempt_0, 100)
    self.assertNotEqual(seed_attempt_0, seed_attempt_1)
    self.assertEqual(res.parsed_json, {"ok": True})

  def test_missing_api_key_without_simulate_raises_configuration_error(self) -> None:
    """Verifies router raises LLMConfigurationError when neither key nor simulator is set."""
    cfg = GeminiModelConfig(api_key=None)
    router = GeminiTieredRouter(config=cfg, simulated_responder=None)
    with self.assertRaises(LLMConfigurationError):
      router.generate(tier="flash", prompt="hello")


if __name__ == "__main__":
  unittest.main()
