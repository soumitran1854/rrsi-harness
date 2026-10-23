"""Tiered Gemini API Client & Router for RRSI + AIDE^2 on Terminus-2.

Implements multi-tier model routing with production resilience and strict cost/token
accounting:
- Worker / Policy Tier (`gemini-3.8-flash`): Fast inner-loop terminal episodes
  and context summarization subagents.
- Selector Critic / Pruner Tier (`gemini-3.1-pro`): Anti-leakage diff auditing
  and simplicity pruning.
- Proposer / Architect Tier (`gemini-4-argon`): Trajectory failure diagnosis
  and bounded-locus harness mutation.

Security & Statistical Hardening (Remediation of Opus 5.5 Audit):
1. API key is sent strictly via the `x-goog-api-key` HTTP header (never in URLs).
2. Token usage is read directly from `usageMetadata` (`promptTokenCount`,
   `candidatesTokenCount`, `thoughtsTokenCount`, `totalTokenCount`).
3. Thinking parts (`part.get("thought") == True`) are separated from output text.
4. `finishReason` is validated (`SAFETY`, `MAX_TOKENS`, etc.).
5. Exponential backoff + jitter + `Retry-After` handling for HTTP 429/5xx and
   JSON schema validation retries, raising `LLMInfrastructureError` on persistent
   outages so aborted trials are excluded rather than scored as 0.0.
6. Explicit `seed`, `maxOutputTokens`, `thinkingConfig`, and `responseSchema`
   support in `generationConfig`, plus thread-safe per-tier rate limiting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import random
import threading
import time
from typing import Any, Literal
import urllib.error
import urllib.request


ModelTier = Literal["flash", "pro", "argon"]

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}
BLOCKED_FINISH_REASONS = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
}


class LLMInfrastructureError(RuntimeError):
  """Raised when an LLM call fails after all retries due to API/network errors."""


class LLMResponseValidationError(ValueError):
  """Raised when an LLM response violates finishReason or JSON schema rules."""


@dataclass
class GeminiModelConfig:
  """Configuration for tiered Gemini model identifiers and rate/retry policies."""

  flash_model: str = "gemini-3.8-flash"
  pro_model: str = "gemini-3.1-pro"
  argon_model: str = "gemini-4-argon"
  api_key: str | None = field(
      default_factory=lambda: os.environ.get("GEMINI_API_KEY")
  )
  api_base: str | None = field(
      default_factory=lambda: os.environ.get("GEMINI_API_BASE")
  )
  timeout_sec: float = 120.0
  max_retries: int = 4
  base_retry_delay_sec: float = 1.0
  default_max_output_tokens: int = 4096
  # Fixed thinking token budgets per tier so compute budget stays controlled
  flash_thinking_budget: int | None = 0
  pro_thinking_budget: int | None = 2048
  argon_thinking_budget: int | None = 4096
  # Per-tier minimum interval (seconds) between requests for rate limiting
  tier_min_interval_sec: dict[str, float] = field(
      default_factory=lambda: {"flash": 0.0, "pro": 0.0, "argon": 0.0}
  )


@dataclass
class LLMCallResult:
  """Normalized response from a Gemini API call with exact usage metadata."""

  content: str
  model_name: str
  prompt_tokens: int
  completion_tokens: int
  thoughts_tokens: int = 0
  total_tokens: int = 0
  finish_reason: str = "STOP"
  thought_text: str = ""
  latency_ms: float = 0.0
  retries_used: int = 0


def validate_json_against_schema(
    data: Any, schema: dict[str, Any] | None
) -> None:
  """Lightweight recursive validator for Gemini `responseSchema` subsets."""
  if not schema:
    return
  expected_type = schema.get("type", "").upper()
  if expected_type == "OBJECT":
    if not isinstance(data, dict):
      raise LLMResponseValidationError(
          f"Expected JSON object, got {type(data).__name__}"
      )
    for req_key in schema.get("required", []):
      if req_key not in data:
        raise LLMResponseValidationError(
            f"Missing required schema key: {req_key!r}"
        )
    props = schema.get("properties", {})
    for k, v in data.items():
      if k in props:
        validate_json_against_schema(v, props[k])
  elif expected_type == "ARRAY":
    if not isinstance(data, list):
      raise LLMResponseValidationError(
          f"Expected JSON array, got {type(data).__name__}"
      )
    item_schema = schema.get("items")
    if item_schema:
      for item in data:
        validate_json_against_schema(item, item_schema)
  elif expected_type == "STRING":
    if not isinstance(data, str):
      raise LLMResponseValidationError(
          f"Expected string, got {type(data).__name__}"
      )
  elif expected_type in ("NUMBER", "INTEGER"):
    if not isinstance(data, (int, float)) or isinstance(data, bool):
      raise LLMResponseValidationError(
          f"Expected numeric value, got {type(data).__name__}"
      )
  elif expected_type == "BOOLEAN":
    if not isinstance(data, bool):
      raise LLMResponseValidationError(
          f"Expected boolean value, got {type(data).__name__}"
      )


class GeminiTieredRouter:
  """Routes policy vs. meta-improvement calls across Gemini model tiers."""

  def __init__(
      self,
      config: GeminiModelConfig | None = None,
      simulated_responder: Any | None = None,
  ):
    self.config = config or GeminiModelConfig()
    self.simulated_responder = simulated_responder
    self.call_history: list[dict[str, Any]] = []
    self._lock = threading.Lock()
    self._last_call_ts: dict[str, float] = {
        "flash": 0.0,
        "pro": 0.0,
        "argon": 0.0,
    }

  def resolve_model(self, tier: ModelTier) -> str:
    if tier == "flash":
      return self.config.flash_model
    if tier == "pro":
      return self.config.pro_model
    if tier == "argon":
      return self.config.argon_model
    raise ValueError(f"Unknown model tier: {tier}")

  def resolve_thinking_budget(
      self, tier: ModelTier, override: int | None
  ) -> int | None:
    if override is not None:
      return override
    if tier == "flash":
      return self.config.flash_thinking_budget
    if tier == "pro":
      return self.config.pro_thinking_budget
    if tier == "argon":
      return self.config.argon_thinking_budget
    return None

  def _wait_for_rate_limit(self, tier: ModelTier) -> None:
    min_interval = self.config.tier_min_interval_sec.get(tier, 0.0)
    if min_interval <= 0.0:
      return
    with self._lock:
      now = time.monotonic()
      elapsed = now - self._last_call_ts.get(tier, 0.0)
      if elapsed < min_interval:
        time.sleep(min_interval - elapsed)
      self._last_call_ts[tier] = time.monotonic()

  def generate(
      self,
      tier: ModelTier,
      messages: list[dict[str, str]],
      temperature: float = 0.2,
      json_mode: bool = False,
      response_schema: dict[str, Any] | None = None,
      seed: int | None = None,
      max_output_tokens: int | None = None,
      thinking_budget: int | None = None,
      role_tag: str = "general",
  ) -> LLMCallResult:
    """Executes a tiered LLM request with retries, header auth, and schema validation."""
    model_name = self.resolve_model(tier)
    effective_max_tokens = (
        max_output_tokens or self.config.default_max_output_tokens
    )
    effective_thinking_budget = self.resolve_thinking_budget(
        tier, thinking_budget
    )
    self._wait_for_rate_limit(tier)

    start_ts = time.monotonic()
    last_error: Exception | None = None

    for attempt in range(self.config.max_retries + 1):
      try:
        if self.simulated_responder is not None:
          res = self.simulated_responder.respond(
              tier=tier,
              model_name=model_name,
              messages=messages,
              temperature=temperature,
              json_mode=json_mode or (response_schema is not None),
              response_schema=response_schema,
              seed=seed,
              thinking_budget=effective_thinking_budget,
              role_tag=role_tag,
          )
        elif self.config.api_base:
          res = self._call_openai_compat(
              model_name=model_name,
              messages=messages,
              temperature=temperature,
              json_mode=json_mode or (response_schema is not None),
              seed=seed,
              max_output_tokens=effective_max_tokens,
              start_ts=start_ts,
          )
        elif self.config.api_key:
          res = self._call_google_rest(
              model_name=model_name,
              messages=messages,
              temperature=temperature,
              json_mode=json_mode or (response_schema is not None),
              response_schema=response_schema,
              seed=seed,
              max_output_tokens=effective_max_tokens,
              thinking_budget=effective_thinking_budget,
              start_ts=start_ts,
          )
        else:
          raise LLMInfrastructureError(
              "No GEMINI_API_KEY configured and no simulated_responder provided."
          )

        # Validate JSON / Schema if requested
        if json_mode or response_schema is not None:
          try:
            parsed = json.loads(res.content)
          except json.JSONDecodeError as exc:
            raise LLMResponseValidationError(
                f"Model returned invalid JSON (finish_reason={res.finish_reason}): {exc}"
            ) from exc
          if response_schema is not None:
            validate_json_against_schema(parsed, response_schema)

        res.retries_used = attempt
        self._record(tier, role_tag, res, seed=seed)
        return res

      except urllib.error.HTTPError as http_err:
        last_error = http_err
        if (
            http_err.code not in RETRYABLE_HTTP_CODES
            or attempt >= self.config.max_retries
        ):
          raise LLMInfrastructureError(
              f"Gemini HTTP {http_err.code} on {model_name} ({role_tag}) after "
              f"{attempt + 1} attempts."
          ) from http_err
        retry_after = http_err.headers.get("Retry-After") if http_err.headers else None
        delay = self._compute_backoff(attempt, retry_after)
        time.sleep(delay)

      except (urllib.error.URLError, TimeoutError, OSError) as net_err:
        last_error = net_err
        if attempt >= self.config.max_retries:
          raise LLMInfrastructureError(
              f"Network/timeout error on {model_name} ({role_tag}) after "
              f"{attempt + 1} attempts: {net_err}"
          ) from net_err
        time.sleep(self._compute_backoff(attempt))

      except LLMResponseValidationError as val_err:
        last_error = val_err
        if attempt >= self.config.max_retries:
          raise
        time.sleep(self._compute_backoff(attempt))

    raise LLMInfrastructureError(
        f"Exhausted retries for {model_name} ({role_tag}): {last_error}"
    )

  def _compute_backoff(
      self, attempt: int, retry_after_header: str | None = None
  ) -> float:
    if retry_after_header:
      try:
        return max(0.1, float(retry_after_header))
      except ValueError:
        pass
    base = self.config.base_retry_delay_sec * (2**attempt)
    jitter = random.uniform(0.0, 0.5 * max(0.1, self.config.base_retry_delay_sec))
    return float(base + jitter)

  def _call_google_rest(
      self,
      model_name: str,
      messages: list[dict[str, str]],
      temperature: float,
      json_mode: bool,
      response_schema: dict[str, Any] | None,
      seed: int | None,
      max_output_tokens: int,
      thinking_budget: int | None,
      start_ts: float,
  ) -> LLMCallResult:
    """Calls Google Generative Language REST API with `x-goog-api-key` header."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent"
    )
    contents = []
    system_instruction = None
    for msg in messages:
      if msg["role"] == "system":
        system_instruction = {"parts": [{"text": msg["content"]}]}
      else:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    gen_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if seed is not None:
      gen_config["seed"] = int(seed)
    if json_mode:
      gen_config["responseMimeType"] = "application/json"
    if response_schema is not None:
      gen_config["responseMimeType"] = "application/json"
      gen_config["responseSchema"] = response_schema
    if thinking_budget is not None:
      gen_config["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": gen_config,
    }
    if system_instruction:
      payload["systemInstruction"] = system_instruction

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": self.config.api_key or "",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
      raw = json.loads(resp.read().decode("utf-8"))

    return self._parse_google_response(
        raw=raw,
        model_name=model_name,
        messages=messages,
        start_ts=start_ts,
        require_complete_json=json_mode or (response_schema is not None),
    )

  def _parse_google_response(
      self,
      raw: dict[str, Any],
      model_name: str,
      messages: list[dict[str, str]],
      start_ts: float,
      require_complete_json: bool = False,
  ) -> LLMCallResult:
    """Parses Gemini response, separating thought parts and reading usageMetadata."""
    prompt_feedback = raw.get("promptFeedback", {})
    if prompt_feedback.get("blockReason"):
      raise LLMResponseValidationError(
          f"Prompt blocked by API: {prompt_feedback.get('blockReason')}"
      )

    candidates = raw.get("candidates", [])
    if not candidates:
      raise LLMResponseValidationError("Gemini API returned empty candidates list.")

    cand = candidates[0]
    finish_reason = str(cand.get("finishReason", "STOP"))
    if finish_reason in BLOCKED_FINISH_REASONS:
      raise LLMResponseValidationError(
          f"Candidate blocked with finishReason={finish_reason}"
      )
    if require_complete_json and finish_reason == "MAX_TOKENS":
      raise LLMResponseValidationError(
          "Structured JSON response truncated due to finishReason=MAX_TOKENS."
      )

    parts = cand.get("content", {}).get("parts", [])
    text_chunks: list[str] = []
    thought_chunks: list[str] = []
    for p in parts:
      if p.get("thought") is True:
        thought_chunks.append(str(p.get("text", "")))
      elif "text" in p:
        text_chunks.append(str(p.get("text", "")))

    text = "".join(text_chunks)
    thought_text = "".join(thought_chunks)

    usage = raw.get("usageMetadata", {})
    fallback_prompt = max(1, sum(len(m["content"]) for m in messages) // 4)
    fallback_cand = max(1, len(text) // 4)
    prompt_tokens = int(usage.get("promptTokenCount", fallback_prompt))
    candidates_tokens = int(usage.get("candidatesTokenCount", fallback_cand))
    thoughts_tokens = int(usage.get("thoughtsTokenCount", 0))
    completion_tokens = candidates_tokens + thoughts_tokens
    total_tokens = int(
        usage.get("totalTokenCount", prompt_tokens + completion_tokens)
    )

    return LLMCallResult(
        content=text,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thoughts_tokens=thoughts_tokens,
        total_tokens=total_tokens,
        finish_reason=finish_reason,
        thought_text=thought_text,
        latency_ms=(time.monotonic() - start_ts) * 1000.0,
    )

  def _call_openai_compat(
      self,
      model_name: str,
      messages: list[dict[str, str]],
      temperature: float,
      json_mode: bool,
      seed: int | None,
      max_output_tokens: int,
      start_ts: float,
  ) -> LLMCallResult:
    base = (self.config.api_base or "").rstrip("/")
    url = f"{base}/chat/completions"
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_output_tokens,
    }
    if seed is not None:
      payload["seed"] = int(seed)
    if json_mode:
      payload["response_format"] = {"type": "json_object"}

    headers = {"Content-Type": "application/json"}
    if self.config.api_key:
      headers["Authorization"] = f"Bearer {self.config.api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
      raw = json.loads(resp.read().decode("utf-8"))

    choices = raw.get("choices", [])
    if not choices:
      raise LLMResponseValidationError("OpenAI-compat API returned no choices.")
    choice = choices[0]
    text = choice.get("message", {}).get("content", "") or ""
    finish_reason = str(choice.get("finish_reason", "stop")).upper()

    usage = raw.get("usage", {})
    prompt_tokens = int(
        usage.get(
            "prompt_tokens",
            max(1, sum(len(m["content"]) for m in messages) // 4),
        )
    )
    completion_tokens = int(
        usage.get("completion_tokens", max(1, len(text) // 4))
    )
    total_tokens = int(
        usage.get("total_tokens", prompt_tokens + completion_tokens)
    )

    return LLMCallResult(
        content=text,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thoughts_tokens=0,
        total_tokens=total_tokens,
        finish_reason=finish_reason,
        latency_ms=(time.monotonic() - start_ts) * 1000.0,
    )

  def _record(
      self,
      tier: ModelTier,
      role_tag: str,
      res: LLMCallResult,
      seed: int | None = None,
  ) -> None:
    with self._lock:
      self.call_history.append({
          "tier": tier,
          "model": res.model_name,
          "role_tag": role_tag,
          "prompt_tokens": res.prompt_tokens,
          "completion_tokens": res.completion_tokens,
          "thoughts_tokens": res.thoughts_tokens,
          "total_tokens": res.total_tokens,
          "finish_reason": res.finish_reason,
          "retries_used": res.retries_used,
          "seed": seed,
          "latency_ms": round(res.latency_ms, 2),
      })

  def summary_by_tier(self) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    with self._lock:
      for item in self.call_history:
        m = item["model"]
        if m not in stats:
          stats[m] = {
              "calls": 0,
              "prompt_tokens": 0,
              "completion_tokens": 0,
              "thoughts_tokens": 0,
              "total_tokens": 0,
          }
        stats[m]["calls"] += 1
        stats[m]["prompt_tokens"] += item["prompt_tokens"]
        stats[m]["completion_tokens"] += item["completion_tokens"]
        stats[m]["thoughts_tokens"] += item.get("thoughts_tokens", 0)
        stats[m]["total_tokens"] += item.get(
            "total_tokens",
            item["prompt_tokens"] + item["completion_tokens"],
        )
    return stats
