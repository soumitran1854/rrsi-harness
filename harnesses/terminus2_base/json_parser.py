"""Terminus-2 Plain JSON Response Parser (`json_parser.py`).

Faithful implementation of open-source Harbor `TerminusJSONPlainParser`
(`laude-institute/harbor`, `agents/terminus_2/terminus_json_plain_parser.py`):
- Balanced-brace JSON object extractor tolerating markdown fences or extra text
  before/after JSON (recording warnings instead of crashing).
- Two-stage auto-repair (`_fix_incomplete_json` for missing closing braces and
  `_fix_mixed_content` regex fallback).
- Validates required fields (`analysis`, `plan`, `commands`), field order
  (`analysis -> plan -> commands`), command `keystrokes`/`duration` defaults
  (`1.0s`), and warns when batched commands omit a trailing newline (`\\n`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any


@dataclass
class ParsedCommand:
  keystrokes: str
  duration: float


@dataclass
class ParseResult:
  commands: list[ParsedCommand]
  is_task_complete: bool
  error: str
  warning: str
  analysis: str = ""
  plan: str = ""
  compact_context: bool = False


class TerminusJSONPlainParser:
  """Parser for the Terminus-2 JSON plain response format."""

  def __init__(self) -> None:
    self.required_fields = ["analysis", "plan", "commands"]

  def parse_response(self, response: str) -> ParseResult:
    result = self._try_parse_response(response)
    if result.error:
      for fix_name, fix_fn in self._get_auto_fixes():
        corrected_response, was_fixed = fix_fn(response, result.error)
        if was_fixed:
          corrected_result = self._try_parse_response(corrected_response)
          if corrected_result.error == "":
            auto_warning = (
                f"AUTO-CORRECTED: {fix_name} - please fix this in future responses"
            )
            corrected_result.warning = self._combine_warnings(
                auto_warning, corrected_result.warning
            )
            return corrected_result
    return result

  def _try_parse_response(self, response: str) -> ParseResult:
    warnings: list[str] = []
    json_content, extra_warnings = self._extract_json_content(response)
    warnings.extend(extra_warnings)

    if not json_content:
      return ParseResult(
          commands=[],
          is_task_complete=False,
          error="No valid JSON found in response",
          warning="- " + "\n- ".join(warnings) if warnings else "",
      )

    try:
      parsed_data = json.loads(json_content, strict=False)
    except json.JSONDecodeError as exc:
      error_msg = f"Invalid JSON: {exc}"
      if len(json_content) < 200:
        error_msg += f" | Content: {json_content!r}"
      else:
        error_msg += f" | Content preview: {json_content[:100]!r}..."
      return ParseResult(
          commands=[],
          is_task_complete=False,
          error=error_msg,
          warning="- " + "\n- ".join(warnings) if warnings else "",
      )

    validation_error = self._validate_json_structure(
        parsed_data, json_content, warnings
    )
    if validation_error:
      return ParseResult(
          commands=[],
          is_task_complete=False,
          error=validation_error,
          warning="- " + "\n- ".join(warnings) if warnings else "",
      )

    is_complete = parsed_data.get("task_complete", False)
    if isinstance(is_complete, str):
      is_complete = is_complete.lower() in ("true", "1", "yes")
    else:
      is_complete = bool(is_complete)

    raw_compact = parsed_data.get("compact_context", False)
    if isinstance(raw_compact, str):
      compact_ctx = raw_compact.lower() in ("true", "1", "yes")
    else:
      compact_ctx = bool(raw_compact)

    analysis = str(parsed_data.get("analysis", ""))
    plan = str(parsed_data.get("plan", ""))

    commands_data = parsed_data.get("commands", [])
    commands, parse_error = self._parse_commands(commands_data, warnings)
    if parse_error:
      if is_complete:
        warnings.append(parse_error)
        return ParseResult(
            commands=[],
            is_task_complete=True,
            error="",
            warning="- " + "\n- ".join(warnings) if warnings else "",
            analysis=analysis,
            plan=plan,
            compact_context=compact_ctx,
        )
      return ParseResult(
          commands=[],
          is_task_complete=False,
          error=parse_error,
          warning="- " + "\n- ".join(warnings) if warnings else "",
          analysis=analysis,
          plan=plan,
          compact_context=compact_ctx,
      )

    return ParseResult(
        commands=commands,
        is_task_complete=is_complete,
        error="",
        warning="- " + "\n- ".join(warnings) if warnings else "",
        analysis=analysis,
        plan=plan,
        compact_context=compact_ctx,
    )

  @staticmethod
  def _unwrap_outer_markdown_fence(response: str) -> str:
    """Cleanly strips a single outer ```json ... ``` or ``` ... ``` markdown code fence if present."""
    stripped = response.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
      first_nl = stripped.find("\n")
      if first_nl != -1:
        opening_tag = stripped[3:first_nl].strip().lower()
        if opening_tag in ("", "json", "jsonc", "javascript", "js"):
          inner = stripped[first_nl + 1 : -3].strip()
          if inner:
            return inner
    return response

  def _extract_json_content(self, response: str) -> tuple[str, list[str]]:
    response = self._unwrap_outer_markdown_fence(response)
    warnings: list[str] = []
    json_start = -1
    json_end = -1
    brace_count = 0
    in_string = False
    escape_next = False

    for i, char in enumerate(response):
      if escape_next:
        escape_next = False
        continue
      if char == "\\":
        escape_next = True
        continue
      if char == '"':
        in_string = not in_string
        continue
      if not in_string:
        if char == "{":
          if brace_count == 0:
            json_start = i
          brace_count += 1
        elif char == "}":
          brace_count -= 1
          if brace_count == 0 and json_start != -1:
            json_end = i + 1
            break

    if json_start == -1 or json_end == -1:
      first_brace = response.find("{")
      last_brace = response.rfind("}")
      if first_brace != -1 and last_brace > first_brace:
        json_start = first_brace
        json_end = last_brace + 1
      else:
        return "", ["No valid JSON object found"]

    before_text = response[:json_start].strip()
    after_text = response[json_end:].strip()
    if before_text:
      warnings.append("Extra text detected before JSON object")
    if after_text:
      warnings.append("Extra text detected after JSON object")

    return response[json_start:json_end], warnings

  def _validate_json_structure(
      self, data: Any, json_content: str, warnings: list[str]
  ) -> str:
    if not isinstance(data, dict):
      return "Response must be a JSON object"

    missing = [f for f in self.required_fields if f not in data]
    if missing:
      return f"Missing required fields: {', '.join(missing)}"

    if not isinstance(data.get("analysis", ""), str):
      warnings.append("Field 'analysis' should be a string")
    if not isinstance(data.get("plan", ""), str):
      warnings.append("Field 'plan' should be a string")

    commands = data.get("commands", [])
    if not isinstance(commands, list):
      return "Field 'commands' must be an array"

    self._check_field_order(json_content, warnings)

    task_complete = data.get("task_complete")
    if task_complete is not None and not isinstance(task_complete, (bool, str)):
      warnings.append("Field 'task_complete' should be a boolean or string")

    compact_context = data.get("compact_context")
    if compact_context is not None and not isinstance(
        compact_context, (bool, str)
    ):
      warnings.append("Field 'compact_context' should be a boolean or string")

    return ""

  def _parse_commands(
      self, commands_data: list[Any], warnings: list[str]
  ) -> tuple[list[ParsedCommand], str]:
    commands: list[ParsedCommand] = []
    for i, cmd_data in enumerate(commands_data):
      if not isinstance(cmd_data, dict):
        return [], f"Command {i + 1} must be an object"
      mapped_typo_key: str | None = None
      if "keystrokes" not in cmd_data:
        str_candidates = [
            k
            for k, v in cmd_data.items()
            if k != "duration" and isinstance(v, str)
        ]
        if len(str_candidates) == 1 and str_candidates[0].lower().startswith(
            ("ke", "cmd", "command")
        ):
          mapped_typo_key = str_candidates[0]
          warnings.append(
              f"Command {i + 1}: Auto-mapped typo field '{mapped_typo_key}' to 'keystrokes'"
          )
        else:
          return [], f"Command {i + 1} missing required 'keystrokes' field"

      keystrokes = (
          cmd_data[mapped_typo_key]
          if mapped_typo_key is not None
          else cmd_data["keystrokes"]
      )
      if not isinstance(keystrokes, str):
        return [], f"Command {i + 1} 'keystrokes' must be a string"

      if "duration" in cmd_data:
        raw_dur = cmd_data["duration"]
        if not isinstance(raw_dur, (int, float)) or isinstance(raw_dur, bool):
          warnings.append(
              f"Command {i + 1}: Invalid duration value, using default 1.0"
          )
          duration = 1.0
        else:
          duration = max(0.0, float(raw_dur))
      else:
        warnings.append(
            f"Command {i + 1}: Missing duration field, using default 1.0"
        )
        duration = 1.0

      allowed_cmd_keys = {"keystrokes", "duration"}
      if mapped_typo_key is not None:
        allowed_cmd_keys.add(mapped_typo_key)
      unknown_fields = set(cmd_data.keys()) - allowed_cmd_keys
      if unknown_fields:
        warnings.append(
            f"Command {i + 1}: Unknown fields: {', '.join(sorted(unknown_fields))}"
        )

      if (
          i < len(commands_data) - 1
          and keystrokes
          and not keystrokes.endswith("\n")
      ):
        warnings.append(
            f"Command {i + 1} should end with newline when followed by another "
            "command. Otherwise the two commands will be concatenated together "
            "on the same line."
        )

      commands.append(ParsedCommand(keystrokes=keystrokes, duration=duration))
    return commands, ""

  def _get_auto_fixes(self):
    return [
        (
            "Escaped invalid backslashes or inner quotes inside JSON strings",
            self._fix_invalid_escapes_and_inner_quotes,
        ),
        (
            "Fixed incomplete JSON by adding missing closing brace",
            self._fix_incomplete_json,
        ),
        ("Extracted JSON from mixed content", self._fix_mixed_content),
    ]

  def _fix_invalid_escapes_and_inner_quotes(
      self, response: str, error: str
  ) -> tuple[str, bool]:
    """Decoder-guided repair for invalid JSON backslash escapes (`\\x`, `\\d`, `\\'`) and unescaped inner quotes."""
    del error
    unwrapped = self._unwrap_outer_markdown_fence(response)
    first_brace = unwrapped.find("{")
    last_brace = unwrapped.rfind("}")
    if first_brace == -1 or last_brace <= first_brace:
      return response, False

    prefix = unwrapped[:first_brace]
    suffix = unwrapped[last_brace + 1 :]
    cur = unwrapped[first_brace : last_brace + 1]
    changed = False

    for _ in range(256):
      try:
        parsed = json.loads(cur, strict=False)
        if isinstance(parsed, dict):
          return (f"{prefix}{cur}{suffix}", True) if changed else (response, False)
        return response, False
      except json.JSONDecodeError as err:
        pos = err.pos
        msg = err.msg
        if "Invalid \\escape" in msg and 0 <= pos < len(cur) and cur[pos] == "\\":
          nxt = cur[pos + 1] if (pos + 1) < len(cur) else ""
          if nxt == "\n":
            cur = cur[:pos] + "\\n" + cur[pos + 2 :]
          else:
            cur = cur[:pos] + "\\" + cur[pos:]
          changed = True
          continue

        if msg.startswith(("Expecting ',' delimiter", "Expecting ':' delimiter")):
          q = pos - 1
          while q >= 0 and cur[q] in " \t\r\n":
            q -= 1
          if q >= 0 and cur[q] == '"':
            cur = cur[:q] + '\\"' + cur[q + 1 :]
            changed = True
            continue

        if msg.startswith("Expecting property name enclosed in double quotes"):
          q = pos - 1
          while q >= 0 and cur[q] in " \t\r\n":
            q -= 1
          if q >= 0 and cur[q] == ",":
            q2 = q - 1
            while q2 >= 0 and cur[q2] in " \t\r\n":
              q2 -= 1
            if q2 >= 0 and cur[q2] == '"':
              cur = cur[:q2] + '\\"' + cur[q2 + 1 :]
              changed = True
              continue

        if msg.startswith("Extra data"):
          q = pos - 1
          while q >= 0 and cur[q] in " \t\r\n}]":
            q -= 1
          if q >= 0 and cur[q] == '"':
            cur = cur[:q] + '\\"' + cur[q + 1 :]
            changed = True
            continue

        break

    return response, False

  def _fix_incomplete_json(self, response: str, error: str) -> tuple[str, bool]:
    if any(
        tok in error
        for tok in ("Invalid JSON", "Expecting", "Unterminated", "No valid JSON found")
    ):
      brace_diff = response.count("{") - response.count("}")
      if brace_diff > 0:
        return response + ("}" * brace_diff), True
    return response, False

  def _fix_mixed_content(self, response: str, error: str) -> tuple[str, bool]:
    del error
    json_pattern = r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}"
    for match in re.findall(json_pattern, response, re.DOTALL):
      try:
        json.loads(match, strict=False)
        return match, True
      except json.JSONDecodeError:
        continue
    return response, False

  def _combine_warnings(self, auto_warning: str, existing_warning: str) -> str:
    if existing_warning:
      return f"- {auto_warning}\n{existing_warning}"
    return f"- {auto_warning}"

  def _check_field_order(self, response: str, warnings: list[str]) -> None:
    expected_order = ["analysis", "plan", "commands"]
    positions: dict[str, int] = {}
    for field in expected_order:
      match = re.search(rf'"({field})"\s*:', response)
      if match:
        positions[field] = match.start()

    if len(positions) < 2:
      return
    present = [(f, positions[f]) for f in expected_order if f in positions]
    actual_order = [f for f, _ in sorted(present, key=lambda x: x[1])]
    expected_present = [f for f in expected_order if f in positions]
    if actual_order != expected_present:
      warnings.append(
          f"Fields appear in wrong order. Found: {' -> '.join(actual_order)}, "
          f"expected: {' -> '.join(expected_present)}"
      )
