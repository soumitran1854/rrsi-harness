"""Tiered Gemini API Client & Router for RRSI + AIDE^2 on Terminus-2.

Production-Hardened Implementation (v0.3.0):
1. API key is sent strictly via the `x-goog-api-key` HTTP header (never in URLs).
2. Parses true token usage from `usageMetadata` (`promptTokenCount`,
   `candidatesTokenCount`, `thoughtsTokenCount`, `totalTokenCount`).
3. Inspects `candidates[0].finishReason` (`STOP`, `MAX_TOKENS`, `SAFETY`, etc.)
   and validates required JSON keys before accepting a response.
4. Fails fast with `LLMConfigurationError` on non-retryable HTTP 4xx errors
   (`400`, `401`, `403`, `404`) so bad model IDs or unsupported parameters never
   masquerade as transient `LLMInfrastructureError` or score-0 trials.
5. Automatically adds `thinking_budget` headroom to `maxOutputTokens` (with
   16,384 default output tokens for `argon`) so thinking tokens never starve
   multi-locus JSON proposals.
6. Perturbs `seed` (`seed + attempt * 1009`) across retries so deterministic
   malformed responses do not repeat verbatim.
7. Enforces thread-safe RPM rate limiting (`rpm_limit=60` default) and extended
   429 exponential backoff (`rate_limit_base_backoff_sec=5.0`, `max_retries=5`),
   plus a pre-flight `smoke_test_tiers()` check before starting live runs.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
import random
import threading
import time
from typing import Any, Literal, Sequence
import urllib.error
import urllib.request


ModelTier = Literal["flash", "pro", "argon"]

RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
NON_RETRYABLE_CONFIG_HTTP_CODES = frozenset({400, 401, 403, 404})
VALID_FINISH_REASONS = frozenset({"STOP", " END_TURN", None})


class LLMInfrastructureError(RuntimeError):
  """Raised when an LLM API call fails due to transient network/rate-limit/5xx errors."""


class LLMConfigurationError(RuntimeError):
  """Raised immediately (no retry) on HTTP 400/401/403/404 or missing API credentials."""


class LLMResponseValidationError(RuntimeError):
  """Raised when an LLM response is truncated (MAX_TOKENS), blocked, or fails schema validation."""


@dataclass
class GeminiModelConfig:
  """Configuration for tiered Gemini model identifiers and runtime parameters."""

  flash_model: str = "gemini-3.8-flash"
  pro_model: str = "gemini-3.1-pro"
  argon_model: str = "gemini-4-argon"
  api_key: str | None = field(
      default_factory=lambda: os.environ.get("GEMINI_API_KEY")
  )
  api_base: str | None = field(
      default_factory=lambda: os.environ.get("GEMINI_API_BASE")
  )
  timeout_sec: float = 180.0
  max_retries: int = 5
  base_backoff_sec: float = 2.0
  rate_limit_base_backoff_sec: float = 5.0
  max_backoff_sec: float = 60.0
  rpm_limit: int = 60
  # Default thinking budgets per tier (0 disables thinking on rollout worker)
  flash_thinking_budget: int = 0
  pro_thinking_budget: int = 2048
  argon_thinking_budget: int = 4096
  # Per-tier output token budgets (before adding thinking_budget headroom)
  flash_max_output_tokens: int = 4096
  pro_max_output_tokens: int = 8192
  argon_max_output_tokens: int = 16384


@dataclass
class LLMCallResult:
  """Normalized response and true token accounting from a Gemini API call."""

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


class GeminiTieredRouter:
  """Routes harness rollout vs. meta-improvement calls across Gemini model tiers."""

  def __init__(
      self,
      config: GeminiModelConfig | None = None,
      simulated_responder: Any | None = None,
  ):
    self.config = config or GeminiModelConfig()
    self.simulated_responder = simulated_responder
    self.call_history: list[dict[str, Any]] = []
    self._lock = threading.Lock()
    self._request_timestamps: deque[float] = deque()
    self._tiers_without_thinking_support: set[str] = set()

  def resolve_model(self, tier: ModelTier) -> str:
    if tier == "flash":
      return self.config.flash_model
    if tier == "pro":
      return self.config.pro_model
    if tier == "argon":
      return self.config.argon_model
    raise ValueError(f"Unknown model tier: {tier}")

  def resolve_thinking_budget(self, tier: ModelTier) -> int:
    if tier in self._tiers_without_thinking_support:
      return 0
    if tier == "flash":
      return self.config.flash_thinking_budget
    if tier == "pro":
      return self.config.pro_thinking_budget
    if tier == "argon":
      return self.config.argon_thinking_budget
    return 0

  def resolve_default_max_output_tokens(self, tier: ModelTier) -> int:
    if tier == "flash":
      return self.config.flash_max_output_tokens
    if tier == "pro":
      return self.config.pro_max_output_tokens
    if tier == "argon":
      return self.config.argon_max_output_tokens
    return 4096

  def _throttle_if_needed(self) -> None:
    """Enforces sliding-window requests-per-minute (RPM) rate limit across threads."""
    if self.config.rpm_limit <= 0 or self.simulated_responder is not None:
      return
    while True:
      with self._lock:
        now = time.monotonic()
        while self._request_timestamps and (now - self._request_timestamps[0]) >= 60.0:
          self._request_timestamps.popleft()
        if len(self._request_timestamps) < self.config.rpm_limit:
          self._request_timestamps.append(now)
          return
        wait_for = 60.0 - (now - self._request_timestamps[0]) + 0.05
      if wait_for > 0:
        time.sleep(min(wait_for, 5.0))

  def smoke_test_tiers(
      self, tiers: Sequence[ModelTier] = ("flash", "pro", "argon")
  ) -> dict[str, str]:
    """Makes one lightweight verification call per tier before starting a run.

    Fails fast with `LLMConfigurationError` if any model ID, API key, or
    parameter configuration is invalid.
    """
    verified: dict[str, str] = {}
    for tier in tiers:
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
      verified[tier] = f"{res.model_name} (OK, {res.latency_ms:.0f}ms)"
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
  ) -> LLMCallResult:
    """Executes a tiered Gemini inference call with schema validation and backoff."""
    model_name = self.resolve_model(tier)
    thinking_budget = self.resolve_thinking_budget(tier)
    requested_max_tokens = (
        max_output_tokens
        if max_output_tokens is not None
        else self.resolve_default_max_output_tokens(tier)
    )
    t0 = time.monotonic()

    if self.simulated_responder is not None:
      result = self._call_simulated(
          tier=tier,
          model_name=model_name,
          prompt=prompt,
          system_instruction=system_instruction,
          json_mode=json_mode,
          required_json_keys=required_json_keys,
          seed=seed,
          call_tag=call_tag,
          t0=t0,
      )
    elif self.config.api_key:
      result = self._call_live_with_retries(
          tier=tier,
          model_name=model_name,
          prompt=prompt,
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
          f"Cannot call {model_name} (tier={tier}): Neither GEMINI_API_KEY nor "
          "simulated_responder (--simulate) was provided."
      )

    with self._lock:
      self.call_history.append({
          "tier": tier,
          "model_name": model_name,
          "call_tag": call_tag,
          "prompt_tokens": result.prompt_tokens,
          "completion_tokens": result.completion_tokens,
          "thoughts_tokens": result.thoughts_tokens,
          "total_tokens": result.total_tokens,
          "finish_reason": result.finish_reason,
          "seed_used": result.seed_used,
          "latency_ms": round(result.latency_ms, 2),
      })
    return result

  def _call_simulated(
      self,
      tier: ModelTier,
      model_name: str,
      prompt: str,
      system_instruction: str | None,
      json_mode: bool,
      required_json_keys: Sequence[str] | None,
      seed: int | None,
      call_tag: str,
      t0: float,
  ) -> LLMCallResult:
    content = self.simulated_responder(
        tier=tier,
        model_name=model_name,
        prompt=prompt,
        system_instruction=system_instruction,
        call_tag=call_tag,
        seed=seed,
    )
    latency_ms = (time.monotonic() - t0) * 1000.0
    prompt_tokens = max(1, len(prompt) // 4)
    completion_tokens = max(1, len(content) // 4)
    thoughts_tokens = (
        0 if tier == "flash" else max(0, self.resolve_thinking_budget(tier) // 16)
    )
    total_tokens = prompt_tokens + completion_tokens + thoughts_tokens
    parsed_json = None
    if json_mode:
      parsed_json = self._validate_json_payload(content, required_json_keys)
    return LLMCallResult(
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
      parsed = json.loads(cleaned)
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

  def _call_live_with_retries(
      self,
      tier: ModelTier,
      model_name: str,
      prompt: str,
      system_instruction: str | None,
      temperature: float,
      max_output_tokens: int,
      thinking_budget: int,
      json_mode: bool,
      required_json_keys: Sequence[str] | None,
      seed: int | None,
      call_tag: str,
  ) -> LLMCallResult:
    last_error: Exception | None = None
    total_attempts = max(1, self.config.max_retries + 1)

    for attempt in range(total_attempts):
      # Perturb seed on retry so deterministic bad JSON is not repeated verbatim
      attempt_seed = (seed + attempt * 1009) if seed is not None else None
      attempt_thinking = (
          0 if tier in self._tiers_without_thinking_support else thinking_budget
      )
      t0 = time.monotonic()
      is_rate_limit = False

      try:
        self._throttle_if_needed()
        if self.config.api_base:
          res = self._call_openai_compat_once(
              model_name=model_name,
              prompt=prompt,
              system_instruction=system_instruction,
              temperature=temperature,
              max_output_tokens=max_output_tokens,
              json_mode=json_mode,
              seed=attempt_seed,
              t0=t0,
          )
        else:
          res = self._call_google_rest_once(
              tier=tier,
              model_name=model_name,
              prompt=prompt,
              system_instruction=system_instruction,
              temperature=temperature,
              max_output_tokens=max_output_tokens,
              thinking_budget=attempt_thinking,
              json_mode=json_mode,
              seed=attempt_seed,
              t0=t0,
          )
        if json_mode:
          res.parsed_json = self._validate_json_payload(
              res.content, required_json_keys
          )
        return res

      except LLMConfigurationError:
        # Never retry configuration / 4xx client errors!
        raise
      except urllib.error.HTTPError as http_err:
        err_body = ""
        try:
          err_body = http_err.read().decode("utf-8", errors="replace")[:500]
        except Exception:
          pass

        # If a model endpoint rejects thinkingConfig with HTTP 400, disable
        # thinkingConfig for this tier and immediately retry once.
        if (
            http_err.code == 400
            and attempt_thinking > 0
            and ("thinking" in err_body.lower() or "thinkingconfig" in err_body.lower())
        ):
          self._tiers_without_thinking_support.add(tier)
          continue

        if http_err.code in NON_RETRYABLE_CONFIG_HTTP_CODES:
          raise LLMConfigurationError(
              f"Non-retryable HTTP {http_err.code} from {model_name} "
              f"(call_tag={call_tag}): {http_err.reason}. Body: {err_body}"
          ) from http_err

        is_rate_limit = http_err.code == 429
        last_error = LLMInfrastructureError(
            f"HTTP {http_err.code} from {model_name} (call_tag={call_tag}): "
            f"{http_err.reason}. Body: {err_body}"
        )
        if http_err.code not in RETRYABLE_HTTP_CODES:
          raise last_error from http_err

      except (urllib.error.URLError, TimeoutError) as net_err:
        last_error = LLMInfrastructureError(
            f"Network/timeout error calling {model_name} (call_tag={call_tag}): {net_err}"
        )
      except LLMResponseValidationError as val_err:
        last_error = val_err

      if attempt < total_attempts - 1:
        base = (
            self.config.rate_limit_base_backoff_sec
            if is_rate_limit
            else self.config.base_backoff_sec
        )
        backoff = min(
            self.config.max_backoff_sec,
            base * (2**attempt) + random.uniform(0.05, 0.45),
        )
        time.sleep(backoff)

    assert last_error is not None
    raise last_error

  def _call_google_rest_once(
      self,
      tier: ModelTier,
      model_name: str,
      prompt: str,
      system_instruction: str | None,
      temperature: float,
      max_output_tokens: int,
      thinking_budget: int,
      json_mode: bool,
      seed: int | None,
      t0: float,
  ) -> LLMCallResult:
    """Calls Google Generative Language REST API with `x-goog-api-key` header."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent"
    )
    # Add thinking_budget headroom so thoughtsTokenCount never starves JSON output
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

    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
    }
    if system_instruction:
      payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": str(self.config.api_key),
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
      body = json.loads(resp.read().decode("utf-8"))

    candidates = body.get("candidates") or []
    if not candidates:
      prompt_feedback = body.get("promptFeedback", {})
      raise LLMResponseValidationError(
          f"Gemini returned 0 candidates. promptFeedback={prompt_feedback}"
      )

    first_cand = candidates[0]
    finish_reason = first_cand.get("finishReason", "STOP")
    if finish_reason not in VALID_FINISH_REASONS:
      raise LLMResponseValidationError(
          f"Gemini generation terminated with non-STOP finishReason={finish_reason!r}"
      )

    parts = first_cand.get("content", {}).get("parts", [])
    text_parts = [
        p.get("text", "")
        for p in parts
        if not p.get("thought", False) and "text" in p
    ]
    content = "".join(text_parts)
    if not content and parts:
      content = parts[-1].get("text", "")

    usage = body.get("usageMetadata", {})
    prompt_tokens = int(usage.get("promptTokenCount") or max(1, len(prompt) // 4))
    completion_tokens = int(
        usage.get("candidatesTokenCount") or max(1, len(content) // 4)
    )
    thoughts_tokens = int(usage.get("thoughtsTokenCount") or 0)
    total_tokens = int(
        usage.get("totalTokenCount")
        or (prompt_tokens + completion_tokens + thoughts_tokens)
    )

    latency_ms = (time.monotonic() - t0) * 1000.0
    return LLMCallResult(
        content=content,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thoughts_tokens=thoughts_tokens,
        total_tokens=total_tokens,
        finish_reason=str(finish_reason),
        latency_ms=latency_ms,
        seed_used=seed,
    )

  def _call_openai_compat_once(
      self,
      model_name: str,
      prompt: str,
      system_instruction: str | None,
      temperature: float,
      max_output_tokens: int,
      json_mode: bool,
      seed: int | None,
      t0: float,
  ) -> LLMCallResult:
    base = (self.config.api_base or "").rstrip("/")
    url = f"{base}/chat/completions"
    messages = []
    if system_instruction:
      messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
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
            "Authorization": f"Bearer {self.config.api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
      body = json.loads(resp.read().decode("utf-8"))

    choices = body.get("choices") or []
    if not choices:
      raise LLMResponseValidationError("OpenAI-compatible endpoint returned 0 choices.")
    first = choices[0]
    finish_reason = first.get("finish_reason", "stop")
    if finish_reason not in ("stop", "end_turn", None):
      raise LLMResponseValidationError(
          f"Generation terminated with finish_reason={finish_reason!r}"
      )
    content = first.get("message", {}).get("content", "")
    usage = body.get("usage", {})
    prompt_tokens = int(usage.get("prompt_tokens") or max(1, len(prompt) // 4))
    completion_tokens = int(
        usage.get("completion_tokens") or max(1, len(content) // 4)
    )
    thoughts_tokens = int(
        usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    )
    total_tokens = int(
        usage.get("total_tokens")
        or (prompt_tokens + completion_tokens + thoughts_tokens)
    )
    latency_ms = (time.monotonic() - t0) * 1000.0
    return LLMCallResult(
        content=content,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thoughts_tokens=thoughts_tokens,
        total_tokens=total_tokens,
        finish_reason=str(finish_reason).upper(),
        latency_ms=latency_ms,
        seed_used=seed,
    )

  def summarize_usage(self) -> dict[str, Any]:
    summary: dict[str, dict[str, int]] = {}
    with self._lock:
      history_snapshot = list(self.call_history)
    for entry in history_snapshot:
      m = entry["model_name"]
      if m not in summary:
        summary[m] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "thoughts_tokens": 0,
            "total_tokens": 0,
        }
      summary[m]["calls"] += 1
      summary[m]["prompt_tokens"] += entry["prompt_tokens"]
      summary[m]["completion_tokens"] += entry["completion_tokens"]
      summary[m]["thoughts_tokens"] += entry["thoughts_tokens"]
      summary[m]["total_tokens"] += entry["total_tokens"]
    return summary
