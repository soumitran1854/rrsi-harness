"""Open-Source Terminus-2 Multi-Turn Agent Loop (`agent_loop.py`).

Faithful implementation of `laude-institute/harbor`'s `Terminus2` agent
(`agents/terminus_2/terminus_2.py`), parameterized by the 5 editable components
in `editable_dir/`:
  1. `1_prompt/system_prompt.txt`          (Initial task + JSON protocol prompt)
  2. `2_control_flow/completion_gate.txt`  (Two-step `task_complete` confirmation gate)
  3. `3_output_plumbing/interceptor.py`    (Subprocess-isolated terminal observation filter)
  4. `4_context_mgmt/summarizer_prompts.json` (3-step subagent QA handoff compaction)
  5. `5_skills/<skill_name>/SKILL.md`      (Environment skills indexed in `<available_skills>`)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any
from xml.etree.ElementTree import Element, SubElement, indent, tostring

from rrsi_exp.contracts import (
    ChatMessage,
    LLMConfigurationError,
    LLMContextOverflowError,
    LLMInfrastructureError,
    LLMProvider,
    LLMResponseValidationError,
    RolloutArtifact,
    RolloutStep,
    SandboxEnvironment,
)

from .interceptor_sandbox import (
    limit_output_length,
    run_isolated_interceptor,
)
from .json_parser import ParsedCommand, TerminusJSONPlainParser
from .tmux_session import TmuxSession

UPSTREAM_TIMEOUT_TEMPLATE = """Previous command:
{command}

The previous command timed out after {timeout_sec} seconds

It is possible that the command is not yet finished executing. If that is the case, then do nothing. It is also possible that you have entered an interactive shell and should continue sending keystrokes as normal.

Here is the current state of the terminal:

{terminal_state}"""


@dataclass(frozen=True)
class SkillEntry:
  name: str
  description: str
  body_markdown: str

  def to_skill_md(self) -> str:
    return (
        f"---\nname: {self.name}\ndescription: {self.description}\n---\n\n"
        f"{self.body_markdown.strip()}\n"
    )


def parse_skill_md_file(skill_md_path: Path) -> SkillEntry:
  """Parses `<skill_name>/SKILL.md` YAML frontmatter (`name`, `description`) and body."""
  text = skill_md_path.read_text(encoding="utf-8", errors="replace")
  name = skill_md_path.parent.name
  description = f"Skill {name}"
  body = text

  if text.startswith("---\n"):
    parts = text.split("\n---\n", 1)
    if len(parts) == 2:
      frontmatter, body = parts[0][4:], parts[1]
      for raw_line in frontmatter.splitlines():
        if ":" in raw_line:
          k, v = raw_line.split(":", 1)
          k = k.strip().lower()
          v = v.strip().strip('"').strip("'")
          if k == "name" and v:
            name = v
          elif k == "description" and v:
            description = v
  return SkillEntry(
      name=name,
      description=description,
      body_markdown=body.strip(),
  )


def load_skills_from_editable_dir(editable_dir: Path) -> list[SkillEntry]:
  skills_root = editable_dir / "5_skills"
  if not skills_root.is_dir():
    return []
  skills: list[SkillEntry] = []
  for skill_md in sorted(skills_root.rglob("SKILL.md")):
    if skill_md.is_file():
      skills.append(parse_skill_md_file(skill_md))
  return skills


def build_available_skills_xml(
    skills: list[SkillEntry], remote_skills_dir: str
) -> str:
  """Builds the exact `<available_skills>` XML block from upstream `Terminus2._build_skills_section`."""
  if not skills:
    return ""
  base = remote_skills_dir.rstrip("/")
  root = Element("available_skills")
  for s in skills:
    safe_dir = "".join(
        ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in s.name
    ).strip("_") or "skill"
    skill_el = SubElement(root, "skill")
    SubElement(skill_el, "name").text = s.name
    SubElement(skill_el, "description").text = s.description
    SubElement(skill_el, "location").text = f"{base}/{safe_dir}/SKILL.md"
  indent(root, space="  ")
  return (
      "\n\nYou have access to the following skills in the environment:\n"
      + tostring(root, encoding="unicode")
  )


logger = logging.getLogger(__name__)


class Terminus2AgentLoop:
  """Executes one complete Terminus-2 task rollout inside `SandboxEnvironment`."""

  def __init__(
      self,
      *,
      proactive_summarization_threshold: int = 8_000,
      summarization_turn_threshold: int = 0,
      pane_width: int = 160,
      pane_height: int = 40,
      temperature: float = 0.2,
  ):
    self.proactive_summarization_threshold = proactive_summarization_threshold
    self.summarization_turn_threshold = summarization_turn_threshold
    self.pane_width = pane_width
    self.pane_height = pane_height
    self.temperature = temperature
    self.parser = TerminusJSONPlainParser()

  @staticmethod
  def _estimate_text_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 1

  @classmethod
  def _estimate_chat_tokens(cls, messages: list[ChatMessage]) -> int:
    return sum(cls._estimate_text_tokens(m.content) for m in messages)

  @classmethod
  def _count_chat_tokens(
      cls, messages: list[ChatMessage], msg_tokens: list[int] | None = None
  ) -> int:
    if msg_tokens is not None and len(msg_tokens) == len(messages):
      return sum(msg_tokens)
    return cls._estimate_chat_tokens(messages)

  @classmethod
  def _unwind_messages_to_free_tokens(
      cls,
      messages: list[ChatMessage],
      msg_tokens: list[int],
      *,
      context_limit: int,
      target_free_tokens: int = 4_000,
  ) -> tuple[list[ChatMessage], list[int]]:
    """Upstream `Terminus2._unwind_messages_to_free_tokens` (`terminus_2.py:783-807`).

    Drops the most recent `(user, assistant)` pairs until at least `target_free_tokens`
    are free in the context window.
    """
    unwound = list(messages)
    unwound_toks = (
        list(msg_tokens)
        if len(msg_tokens) == len(unwound)
        else [cls._estimate_text_tokens(m.content) for m in unwound]
    )
    while len(unwound) > 1:
      current_tokens = cls._count_chat_tokens(unwound, unwound_toks)
      free_tokens = context_limit - current_tokens
      if free_tokens >= target_free_tokens:
        break
      if len(unwound) >= 2:
        unwound = unwound[:-2]
        unwound_toks = unwound_toks[:-2]
      else:
        break
    return unwound, unwound_toks

  def _stage_skills_into_sandbox(
      self, sandbox: SandboxEnvironment, editable_dir: Path, skills: list[SkillEntry]
  ) -> str:
    if not skills:
      return ""
    remote_skills_dir = f"{sandbox.workdir.rstrip('/')}/.skills"
    skills_src = editable_dir / "5_skills"
    if skills_src.is_dir():
      sandbox.upload_dir(skills_src, remote_skills_dir)
    return build_available_skills_xml(skills, remote_skills_dir)

  def _render_initial_prompt(
      self,
      system_prompt_template: str,
      instruction: str,
      terminal_state: str,
      skills_xml: str,
  ) -> str:
    if "{skills_section}" in system_prompt_template:
      rendered = system_prompt_template.replace("{skills_section}", skills_xml)
      rendered = rendered.replace("{instruction}", instruction)
      return rendered.replace("{terminal_state}", terminal_state)

    augmented_instruction = instruction + skills_xml if skills_xml else instruction
    rendered = system_prompt_template.replace(
        "{instruction}", augmented_instruction
    )
    return rendered.replace("{terminal_state}", terminal_state)

  def _execute_commands(
      self,
      commands: list[ParsedCommand],
      session: TmuxSession,
      interceptor_code: str,
      turn_idx: int,
      deadline: float | None = None,
  ) -> tuple[str, str]:
    """Executes parsed commands in `tmux` and returns `(raw_output, intercepted_limited_output)`."""
    for cmd in commands:
      if deadline is not None and time.monotonic() >= deadline:
        raw_out = session.get_incremental_output()
        intercepted = run_isolated_interceptor(interceptor_code, raw_out, turn_idx)
        limited = limit_output_length(intercepted)
        return (
            raw_out,
            f"Task wall-clock timeout reached before running `{cmd.keystrokes}`.\n{limited}",
        )
      capped_duration = min(max(0.0, cmd.duration), 60.0)
      if deadline is not None:
        capped_duration = min(
            capped_duration, max(0.0, deadline - time.monotonic())
        )
      try:
        session.send_keys(
            cmd.keystrokes,
            block=False,
            min_timeout_sec=capped_duration,
        )
      except TimeoutError:
        raw_out = session.get_incremental_output()
        intercepted = run_isolated_interceptor(interceptor_code, raw_out, turn_idx)
        limited = limit_output_length(intercepted)
        formatted = UPSTREAM_TIMEOUT_TEMPLATE.format(
            command=cmd.keystrokes,
            timeout_sec=capped_duration,
            terminal_state=limited,
        )
        return raw_out, formatted

    raw_out = session.get_incremental_output()
    intercepted = run_isolated_interceptor(interceptor_code, raw_out, turn_idx)
    return raw_out, limit_output_length(intercepted)

  def _run_three_step_summarization(
      self,
      messages: list[ChatMessage],
      msg_tokens: list[int],
      original_instruction: str,
      session: TmuxSession,
      llm: LLMProvider,
      summarizer_cfg: dict[str, str],
      seed: int | None,
      task_id: str,
      sum_idx: int,
      token_sink: list[int] | None = None,
  ) -> tuple[list[ChatMessage], list[int], str, int]:
    """Upstream `Terminus2._summarize` (`terminus_2.py:955-1170`): 3-step subagent QA compaction.

    Step 1 (Summary Generator): Summarizes work from `messages`.
    Step 2 (Fresh-Context Question Asker): Sees `instruction + summary + screen` and asks questions.
    Step 3 (Answer Provider): Answers Step 2's questions using full history.
    Returns `(compacted_messages, compacted_msg_tokens, handoff_prompt, subagent_tokens_used)`.
    Does NOT mutate caller `messages` if any subagent step fails.
    """
    if not messages:
      return [], [], original_instruction, 0

    sub_tokens = 0

    def _record_sub_usage(res: Any) -> None:
      nonlocal sub_tokens
      tot = int(getattr(res, "total_tokens", 0) or 0)
      inp = int(getattr(res, "prompt_tokens", 0) or 0)
      out = int(getattr(res, "completion_tokens", 0) or 0) + int(
          getattr(res, "thoughts_tokens", 0) or 0
      )
      sub_tokens += tot
      if token_sink is not None:
        token_sink[0] += tot
        if len(token_sink) >= 3:
          token_sink[1] += inp
          token_sink[2] += out

    # Step 1: Summary Generation
    s_prompt = summarizer_cfg["summary_prompt"].replace(
        "{instruction}", original_instruction
    )
    res_summary = llm.chat(
        list(messages) + [ChatMessage(role="user", content=s_prompt)],
        temperature=0.2,
        json_mode=False,
        seed=(seed + 700 + sum_idx) if seed is not None else None,
        call_tag=f"summarize:{task_id}:step1_summary:{sum_idx}",
    )
    _record_sub_usage(res_summary)

    # Step 2: Question Asking (fresh context!)
    current_screen = limit_output_length(
        session.capture_pane(capture_entire=False), max_bytes=4000
    )
    q_prompt = (
        summarizer_cfg["question_prompt"]
        .replace("{instruction}", original_instruction)
        .replace("{summary}", res_summary.content)
        .replace("{current_screen}", current_screen)
    )
    res_questions = llm.chat(
        [ChatMessage(role="user", content=q_prompt)],
        temperature=0.2,
        json_mode=False,
        seed=(seed + 701 + sum_idx) if seed is not None else None,
        call_tag=f"summarize:{task_id}:step2_questions:{sum_idx}",
    )
    _record_sub_usage(res_questions)

    # Step 3: Answer Providing (full context + summary)
    a_prompt = summarizer_cfg["answer_prompt"].replace(
        "{questions}", res_questions.content
    )
    extended_history = list(messages) + [
        ChatMessage(role="user", content=s_prompt),
        ChatMessage(role="assistant", content=res_summary.content),
        ChatMessage(role="user", content=a_prompt),
    ]
    res_answers = llm.chat(
        extended_history,
        temperature=0.2,
        json_mode=False,
        seed=(seed + 702 + sum_idx) if seed is not None else None,
        call_tag=f"summarize:{task_id}:step3_answers:{sum_idx}",
    )
    _record_sub_usage(res_answers)

    compacted_messages = [
        messages[0],
        ChatMessage(role="user", content=q_prompt),
        ChatMessage(role="assistant", content=res_questions.content),
    ]
    first_tok = (
        msg_tokens[0]
        if msg_tokens
        else self._estimate_text_tokens(messages[0].content)
    )
    q_tok = max(
        1, res_questions.prompt_tokens or self._estimate_text_tokens(q_prompt)
    )
    ans_q_tok = max(
        1,
        res_questions.completion_tokens
        or self._estimate_text_tokens(res_questions.content),
    )
    compacted_msg_tokens = [first_tok, q_tok, ans_q_tok]
    handoff_prompt = summarizer_cfg["handoff_prompt"].replace(
        "{answers}", res_answers.content
    )
    return compacted_messages, compacted_msg_tokens, handoff_prompt, sub_tokens

  def _build_dynamic_budget_hud(
      self,
      *,
      turn_idx: int,
      max_turns: int,
      trial_input_tokens: int,
      max_input_tokens: int,
      trial_output_tokens: int,
      max_output_tokens: int,
      total_used_tokens: int,
      max_trial_tokens: int,
      active_ctx_tokens: int,
      context_window_tokens: int,
  ) -> str:
    """Builds a quantile-gated ephemeral budget HUD (`<50%` silent; `50% / 75% / 90%` progressive).

    Keeping turns `< 50%` utilization completely silent avoids Parkinson's-law turn inflation
    on quick tasks, while exposing exact live turn, input-token, output-token, and active-context
    gauges (plus voluntary `"compact_context": true`) once budget pressure becomes material.
    """
    turns_used = max(0, turn_idx - 1)
    eff_max_turns = max(1, int(max_turns))
    eff_max_tot = max(1, int(max_trial_tokens))
    eff_max_in = (
        min(int(max_input_tokens), eff_max_tot)
        if max_input_tokens > 0
        else eff_max_tot
    )
    eff_max_out = (
        min(int(max_output_tokens), eff_max_tot)
        if max_output_tokens > 0
        else eff_max_tot
    )
    ctx_limit = max(1, int(context_window_tokens or 128_000))

    turn_ratio = turns_used / eff_max_turns
    in_ratio = trial_input_tokens / max(1, eff_max_in)
    out_ratio = trial_output_tokens / max(1, eff_max_out)
    tot_ratio = total_used_tokens / eff_max_tot
    ctx_ratio = (
        (active_ctx_tokens / ctx_limit) if ctx_limit >= 16_000 else 0.0
    )
    utilization = max(turn_ratio, in_ratio, out_ratio, tot_ratio, ctx_ratio)

    # Quantile 0 (< 50%): completely silent so short tasks finish naturally without wasting turns
    if utilization < 0.50:
      return ""

    turns_rem = max(0, eff_max_turns - turns_used)
    in_rem = max(0, eff_max_in - trial_input_tokens)
    out_rem = max(0, eff_max_out - trial_output_tokens)

    gauges = (
        f"- Turns: {turns_used}/{eff_max_turns} used ({turns_rem} remaining)\n"
        f"- Session Input Budget: {trial_input_tokens:,}/{eff_max_in:,} tokens used "
        f"({in_rem:,} remaining) | Active Context: ~{active_ctx_tokens:,}/{ctx_limit:,} tokens\n"
        f"- Session Output Budget: {trial_output_tokens:,}/{eff_max_out:,} tokens used "
        f"({out_rem:,} remaining)"
    )

    compaction_useful = turns_rem >= 5 and (
        active_ctx_tokens >= 8_000
        or in_rem < turns_rem * max(active_ctx_tokens, 1)
    )

    if utilization >= 0.90:
      return (
          "[CRITICAL BUDGET ALERT — >=90% SESSION BUDGET USED (HARD CUTOFF IMMINENT)]\n"
          f"{gauges}\n"
          "- Urgent Strategy: Hard session cutoff is imminent. Stop all open-ended exploration immediately. "
          "Ensure your best working solution and required output files/daemons are saved cleanly on disk, "
          "run a fast verification check, and set \"task_complete\": true before budget runs out "
          "(remember completion requires two consecutive \"task_complete\": true turns if not already pending)."
      )

    if utilization >= 0.75:
      compact_hint = (
          " If active context bloat threatens your remaining input budget while turns remain, "
          "include \"compact_context\": true in your JSON response to compact history via 3-step QA handoff."
          if compaction_useful
          else ""
      )
      return (
          "[SESSION BUDGET WARNING — >=75% SESSION BUDGET USED]\n"
          f"{gauges}\n"
          "- Strategy: Converge on your strongest fix now rather than exploring new branches. "
          "Batch shell checks into single commands, keep \"analysis\" and \"plan\" concise to conserve output tokens, "
          f"and verify end-to-end.{compact_hint}"
      )

    compact_hint = (
        " If you have many turns left and active context is growing large, you may optionally include "
        "\"compact_context\": true in your JSON response to trigger 3-step context compaction and conserve "
        "remaining input token budget."
        if compaction_useful
        else ""
    )
    return (
        "[SESSION BUDGET TELEMETRY — >=50% SESSION BUDGET USED]\n"
        f"{gauges}\n"
        "- Optimization Hint: Batch related terminal commands per turn to conserve turns, and keep "
        f"\"analysis\"/\"plan\" focused to conserve output budget.{compact_hint}"
    )

  def run(
      self,
      *,
      instruction: str,
      sandbox: SandboxEnvironment,
      llm: LLMProvider,
      editable_dir: Path,
      seed: int | None = None,
      max_turns: int = 60,
      max_trial_tokens: int = 2_500_000,
      max_input_tokens: int = 2_000_000,
      max_output_tokens: int = 500_000,
      timeout_sec: float | None = None,
      task_id: str = "",
      on_step: Any = None,
  ) -> RolloutArtifact:
    """Executes the full Terminus-2 loop and returns a `RolloutArtifact`."""
    base_deadline = (
        time.monotonic() + float(timeout_sec)
        if (timeout_sec is not None and float(timeout_sec) > 0)
        else None
    )

    def _effective_deadline() -> float | None:
      if base_deadline is None:
        return None
      return base_deadline + float(getattr(llm, "backoff_wait_sec", 0.0) or 0.0)

    system_prompt_template = (
        editable_dir / "1_prompt" / "system_prompt.txt"
    ).read_text(encoding="utf-8")
    completion_gate_template = (
        editable_dir / "2_control_flow" / "completion_gate.txt"
    ).read_text(encoding="utf-8")
    interceptor_code = (
        editable_dir / "3_output_plumbing" / "interceptor.py"
    ).read_text(encoding="utf-8")
    summarizer_cfg: dict[str, str] = json.loads(
        (editable_dir / "4_context_mgmt" / "summarizer_prompts.json").read_text(
            encoding="utf-8"
        )
    )
    skills = load_skills_from_editable_dir(editable_dir)

    session = TmuxSession(
        sandbox=sandbox,
        session_name=f"t2_{task_id or 'task'}",
        pane_width=self.pane_width,
        pane_height=self.pane_height,
    )
    session.start()

    steps: list[RolloutStep] = []
    messages: list[ChatMessage] = []
    msg_tokens: list[int] = []
    policy_tokens = 0
    subagent_tokens = 0
    trial_input_tokens = 0
    trial_output_tokens = 0
    premature_completions = 0
    summarization_count = 0
    pending_completion = False
    pending_voluntary_compaction = False
    hit_token_cap = False
    last_terminal_output = ""

    def _budget_exceeded() -> bool:
      if (policy_tokens + subagent_tokens) >= max_trial_tokens:
        return True
      if max_input_tokens > 0 and trial_input_tokens >= max_input_tokens:
        return True
      if max_output_tokens > 0 and trial_output_tokens >= max_output_tokens:
        return True
      return False

    try:
      skills_xml = self._stage_skills_into_sandbox(sandbox, editable_dir, skills)
      raw_initial = session.get_incremental_output()
      intercepted_initial = limit_output_length(
          run_isolated_interceptor(interceptor_code, raw_initial, 0)
      )
      last_terminal_output = intercepted_initial

      prompt = self._render_initial_prompt(
          system_prompt_template=system_prompt_template,
          instruction=instruction,
          terminal_state=intercepted_initial,
          skills_xml=skills_xml,
      )

      for episode in range(max(1, int(max_turns))):
        turn_idx = episode + 1
        cur_deadline = _effective_deadline()
        if cur_deadline is not None and time.monotonic() >= cur_deadline:
          break
        if not session.is_session_alive():
          break

        if _budget_exceeded():
          hit_token_cap = True
          break

        summarization_ran_this_turn = False
        turn_subagent_tags: list[str] = []
        requested_voluntary_this_turn = pending_voluntary_compaction
        pending_voluntary_compaction = False
        # Proactive OR model-requested (`"compact_context": true`) 3-step context summarization:
        if messages and (
            self.proactive_summarization_threshold > 0
            or requested_voluntary_this_turn
        ):
          est_tokens = self._count_chat_tokens(messages, msg_tokens)
          free_tokens = llm.context_window_tokens - est_tokens
          auto_summarize = (
              self.proactive_summarization_threshold > 0
              and (
                  free_tokens < self.proactive_summarization_threshold
                  or (
                      self.summarization_turn_threshold > 0
                      and turn_idx > 1
                      and (turn_idx - 1) % self.summarization_turn_threshold == 0
                  )
              )
          )
          voluntary_summarize = (
              requested_voluntary_this_turn
              and len(messages) >= 4
              and est_tokens >= 4_000
          )
          if auto_summarize or voluntary_summarize:
            next_sum_idx = summarization_count + 1
            sub_sink = [0, 0, 0]
            prev_turn_obs = prompt
            try:
              new_msgs, new_toks, new_prompt, _ = (
                  self._run_three_step_summarization(
                      messages=messages,
                      msg_tokens=msg_tokens,
                      original_instruction=instruction,
                      session=session,
                      llm=llm,
                      summarizer_cfg=summarizer_cfg,
                      seed=seed,
                      task_id=task_id,
                      sum_idx=next_sum_idx,
                      token_sink=sub_sink,
                  )
              )
              subagent_tokens += sub_sink[0]
              trial_input_tokens += sub_sink[1]
              trial_output_tokens += sub_sink[2]
              messages = new_msgs
              msg_tokens = new_toks
              if (
                  voluntary_summarize
                  and not auto_summarize
                  and prev_turn_obs.strip()
              ):
                prompt = (
                    f"{new_prompt}\n\n"
                    f"Latest terminal output before compaction:\n{prev_turn_obs}"
                )
              else:
                prompt = new_prompt
              summarization_count = next_sum_idx
              summarization_ran_this_turn = True
              turn_subagent_tags = [
                  f"summarize:{task_id}:step1_summary:{next_sum_idx}",
                  f"summarize:{task_id}:step2_questions:{next_sum_idx}",
                  f"summarize:{task_id}:step3_answers:{next_sum_idx}",
              ]
            except LLMConfigurationError:
              raise
            except Exception as sum_exc:
              subagent_tokens += sub_sink[0]
              trial_input_tokens += sub_sink[1]
              trial_output_tokens += sub_sink[2]
              logger.warning(
                  "Error in summarization on %s turn %d: %s",
                  task_id,
                  turn_idx,
                  sum_exc,
              )

            if _budget_exceeded():
              hit_token_cap = True
              break

        turn_seed = (seed * 100 + turn_idx) if seed is not None else None
        call_tag = (
            f"rollout:{task_id or 'task'}:t2:s{seed or 0}:t{turn_idx}"
        )
        clean_turn_prompt = prompt
        active_ctx_est = self._count_chat_tokens(
            messages, msg_tokens
        ) + self._estimate_text_tokens(clean_turn_prompt)
        budget_hud = self._build_dynamic_budget_hud(
            turn_idx=turn_idx,
            max_turns=max_turns,
            trial_input_tokens=trial_input_tokens,
            max_input_tokens=max_input_tokens,
            trial_output_tokens=trial_output_tokens,
            max_output_tokens=max_output_tokens,
            total_used_tokens=policy_tokens + subagent_tokens,
            max_trial_tokens=max_trial_tokens,
            active_ctx_tokens=active_ctx_est,
            context_window_tokens=llm.context_window_tokens,
        )
        prompt_sent_this_turn = (
            f"{clean_turn_prompt}\n\n{budget_hud}"
            if budget_hud
            else clean_turn_prompt
        )
        turn_request_messages = messages + [
            ChatMessage(role="user", content=prompt_sent_this_turn)
        ]
        ctx_msg_count = len(turn_request_messages)
        ctx_char_count = sum(len(m.content) for m in turn_request_messages)

        llm_res = None
        try:
          llm_res = llm.chat(
              turn_request_messages,
              temperature=self.temperature,
              json_mode=False,
              seed=turn_seed,
              call_tag=call_tag,
          )
        except LLMConfigurationError:
          raise
        except LLMContextOverflowError:
          # Upstream `Terminus2._query_llm` (`terminus_2.py:1228-1300`) reactive recovery ladder:
          # 1. Unwind most recent `(user, assistant)` pairs until >= 4000 tokens are free.
          # 2. Fallback 1: 3-step subagent QA summary (`_summarize`).
          # 3. Fallback 2: Short summary (`"Briefly continue this task..."` + last 1000 screen chars).
          # 4. Fallback 3: Instruction + last 1000 chars of current screen.
          # Score trial as failed (`hit_token_cap = True`) ONLY if all fallbacks fail.
          messages, msg_tokens = self._unwind_messages_to_free_tokens(
              messages,
              msg_tokens,
              context_limit=llm.context_window_tokens,
              target_free_tokens=4_000,
          )
          summary_prompt: str | None = None
          used_full_3step = False

          # Fallback 1: Full 3-step summary
          next_sum_idx = summarization_count + 1
          sub_sink = [0, 0, 0]
          try:
            if messages:
              new_msgs, new_toks, new_prompt, _ = (
                  self._run_three_step_summarization(
                      messages=messages,
                      msg_tokens=msg_tokens,
                      original_instruction=instruction,
                      session=session,
                      llm=llm,
                      summarizer_cfg=summarizer_cfg,
                      seed=seed,
                      task_id=task_id,
                      sum_idx=next_sum_idx,
                      token_sink=sub_sink,
                  )
              )
              subagent_tokens += sub_sink[0]
              trial_input_tokens += sub_sink[1]
              trial_output_tokens += sub_sink[2]
              messages = new_msgs
              msg_tokens = new_toks
              summary_prompt = new_prompt
              summarization_count = next_sum_idx
              summarization_ran_this_turn = True
              used_full_3step = True
              turn_subagent_tags = [
                  f"summarize:{task_id}:step1_summary:{next_sum_idx}",
                  f"summarize:{task_id}:step2_questions:{next_sum_idx}",
                  f"summarize:{task_id}:step3_answers:{next_sum_idx}",
              ]
          except LLMConfigurationError:
            raise
          except Exception as fb1_exc:
            subagent_tokens += sub_sink[0]
            trial_input_tokens += sub_sink[1]
            trial_output_tokens += sub_sink[2]
            logger.warning(
                "Context-overflow Fallback 1 (3-step summary) failed on %s turn %d: %s",
                task_id,
                turn_idx,
                fb1_exc,
            )

          # Fallback 2: Short summary with last 1000 chars of terminal screen
          if summary_prompt is None:
            try:
              current_screen = session.capture_pane(capture_entire=False)
              limited_screen = current_screen[-1000:] if current_screen else ""
              short_prompt = (
                  f"Briefly continue this task: {instruction}\n\n"
                  f"Current state: {limited_screen}\n\n"
                  "Next steps (2-3 sentences):"
              )
              short_tag = f"summarize:{task_id}:fallback_short:{turn_idx}"
              short_res = llm.chat(
                  [ChatMessage(role="user", content=short_prompt)],
                  temperature=0.2,
                  json_mode=False,
                  seed=(seed + 750 + turn_idx) if seed is not None else None,
                  call_tag=short_tag,
              )
              subagent_tokens += short_res.total_tokens
              trial_input_tokens += int(short_res.prompt_tokens or 0)
              trial_output_tokens += int(short_res.completion_tokens or 0) + int(
                  short_res.thoughts_tokens or 0
              )
              summary_prompt = f"{instruction}\n\nSummary: {short_res.content}"
              summarization_count += 1
              summarization_ran_this_turn = True
              turn_subagent_tags = [short_tag]
            except LLMConfigurationError:
              raise
            except Exception as fb2_exc:
              logger.warning(
                  "Context-overflow Fallback 2 (short summary) failed on %s turn %d: %s",
                  task_id,
                  turn_idx,
                  fb2_exc,
              )

          # Fallback 3: Ultimate fallback (instruction + last 1000 chars of screen, no LLM call)
          if summary_prompt is None:
            try:
              current_screen = session.capture_pane(capture_entire=False)
            except Exception:
              current_screen = ""
            limited_screen = current_screen[-1000:] if current_screen else ""
            summary_prompt = f"{instruction}\n\nCurrent state: {limited_screen}"
            summarization_ran_this_turn = True
            turn_subagent_tags = [
                f"summarize:{task_id}:fallback_screen:{turn_idx}"
            ]

          if _budget_exceeded():
            hit_token_cap = True
            break

          clean_turn_prompt = summary_prompt
          active_ctx_est = self._count_chat_tokens(
              messages, msg_tokens
          ) + self._estimate_text_tokens(clean_turn_prompt)
          budget_hud = self._build_dynamic_budget_hud(
              turn_idx=turn_idx,
              max_turns=max_turns,
              trial_input_tokens=trial_input_tokens,
              max_input_tokens=max_input_tokens,
              trial_output_tokens=trial_output_tokens,
              max_output_tokens=max_output_tokens,
              total_used_tokens=policy_tokens + subagent_tokens,
              max_trial_tokens=max_trial_tokens,
              active_ctx_tokens=active_ctx_est,
              context_window_tokens=llm.context_window_tokens,
          )
          prompt_sent_this_turn = (
              f"{clean_turn_prompt}\n\n{budget_hud}"
              if budget_hud
              else clean_turn_prompt
          )
          turn_request_messages = messages + [
              ChatMessage(role="user", content=prompt_sent_this_turn)
          ]
          ctx_msg_count = len(turn_request_messages)
          ctx_char_count = sum(len(m.content) for m in turn_request_messages)
          try:
            llm_res = llm.chat(
                turn_request_messages,
                temperature=self.temperature,
                json_mode=False,
                seed=turn_seed,
                call_tag=f"{call_tag}:overflow_recovered",
            )
          except LLMConfigurationError:
            raise
          except LLMContextOverflowError:
            # If Fallback 2/3 still overflowed because unwound `messages` underestimated tokens,
            # try once with bare `[summary_prompt]` (`messages = []`) before failing the trial.
            if not used_full_3step and messages:
              messages = []
              msg_tokens = []
              turn_request_messages = [
                  ChatMessage(role="user", content=prompt_sent_this_turn)
              ]
              ctx_msg_count = 1
              ctx_char_count = len(prompt_sent_this_turn)
              try:
                llm_res = llm.chat(
                    turn_request_messages,
                    temperature=self.temperature,
                    json_mode=False,
                    seed=turn_seed,
                    call_tag=f"{call_tag}:overflow_minimal",
                )
              except LLMConfigurationError:
                raise
              except LLMInfrastructureError as infra_exc2:
                return RolloutArtifact(
                    steps=steps,
                    total_turns=len(steps),
                    policy_tokens=policy_tokens,
                    subagent_tokens=subagent_tokens,
                    total_tokens=policy_tokens + subagent_tokens,
                    premature_completion_attempts=premature_completions,
                    summarization_count=summarization_count,
                    hit_token_cap=hit_token_cap,
                    infra_error=True,
                    infra_error_message=str(infra_exc2),
                    final_terminal_output=last_terminal_output,
                )
              except Exception:
                hit_token_cap = True
                break
            else:
              hit_token_cap = True
              break
          except LLMInfrastructureError as infra_exc:
            return RolloutArtifact(
                steps=steps,
                total_turns=len(steps),
                policy_tokens=policy_tokens,
                subagent_tokens=subagent_tokens,
                total_tokens=policy_tokens + subagent_tokens,
                premature_completion_attempts=premature_completions,
                summarization_count=summarization_count,
                hit_token_cap=hit_token_cap,
                infra_error=True,
                infra_error_message=str(infra_exc),
                final_terminal_output=last_terminal_output,
            )
          except LLMResponseValidationError as val_exc:
            val_p = int(getattr(val_exc, "prompt_tokens", 0))
            val_c = int(getattr(val_exc, "completion_tokens", 0))
            val_th = int(getattr(val_exc, "thoughts_tokens", 0))
            val_tot = int(getattr(val_exc, "total_tokens", val_p + val_c + val_th))
            policy_tokens += val_tot
            trial_input_tokens += val_p
            trial_output_tokens += val_c + val_th
            u_tok = self._estimate_text_tokens(clean_turn_prompt)
            a_tok = self._estimate_text_tokens("[TRUNCATED OUTPUT]")
            messages.append(ChatMessage(role="user", content=clean_turn_prompt))
            messages.append(
                ChatMessage(role="assistant", content="[TRUNCATED OUTPUT]")
            )
            msg_tokens.extend([u_tok, a_tok])
            prompt = (
                "ERROR!! NONE of the actions you just requested were performed "
                f"because your output was invalid or exceeded {llm.max_output_tokens} tokens "
                f"({val_exc}). Re-issue this request in smaller valid JSON chunks."
            )
            steps.append(
                RolloutStep(
                    turn_idx=turn_idx,
                    analysis="",
                    plan="",
                    commands=[],
                    raw_terminal_output="",
                    intercepted_terminal_output=prompt,
                    requested_complete=False,
                    prompt_tokens=val_p,
                    completion_tokens=val_c,
                    thoughts_tokens=val_th,
                    total_tokens=val_tot,
                    parser_feedback=str(val_exc),
                    call_tag=call_tag,
                    prompt_sent=prompt_sent_this_turn,
                    raw_llm_response="[TRUNCATED OUTPUT]",
                    finish_reason="MAX_TOKENS",
                    context_message_count=ctx_msg_count,
                    context_char_count=ctx_char_count,
                    summarization_triggered=summarization_ran_this_turn,
                    subagent_call_tags=turn_subagent_tags,
                )
            )
            if callable(on_step):
              on_step(steps[-1])
            if _budget_exceeded():
              hit_token_cap = True
              break
            continue
          except Exception:
            hit_token_cap = True
            break
        except LLMInfrastructureError as infra_exc:
          return RolloutArtifact(
              steps=steps,
              total_turns=len(steps),
              policy_tokens=policy_tokens,
              subagent_tokens=subagent_tokens,
              total_tokens=policy_tokens + subagent_tokens,
              premature_completion_attempts=premature_completions,
              summarization_count=summarization_count,
              hit_token_cap=hit_token_cap,
              infra_error=True,
              infra_error_message=str(infra_exc),
              final_terminal_output=last_terminal_output,
          )
        except LLMResponseValidationError as val_exc:
          # Mirror upstream `OutputLengthExceededError` recovery on MAX_TOKENS,
          # while counting all tokens actually billed on the truncated attempt(s).
          val_p = int(getattr(val_exc, "prompt_tokens", 0))
          val_c = int(getattr(val_exc, "completion_tokens", 0))
          val_th = int(getattr(val_exc, "thoughts_tokens", 0))
          val_tot = int(getattr(val_exc, "total_tokens", val_p + val_c + val_th))
          policy_tokens += val_tot
          trial_input_tokens += val_p
          trial_output_tokens += val_c + val_th
          u_tok = self._estimate_text_tokens(clean_turn_prompt)
          a_tok = self._estimate_text_tokens("[TRUNCATED OUTPUT]")
          messages.append(ChatMessage(role="user", content=clean_turn_prompt))
          messages.append(
              ChatMessage(role="assistant", content="[TRUNCATED OUTPUT]")
          )
          msg_tokens.extend([u_tok, a_tok])
          prompt = (
              "ERROR!! NONE of the actions you just requested were performed "
              f"because your output was invalid or exceeded {llm.max_output_tokens} tokens "
              f"({val_exc}). Re-issue this request in smaller valid JSON chunks."
          )
          steps.append(
              RolloutStep(
                  turn_idx=turn_idx,
                  analysis="",
                  plan="",
                  commands=[],
                  raw_terminal_output="",
                  intercepted_terminal_output=prompt,
                  requested_complete=False,
                  prompt_tokens=val_p,
                  completion_tokens=val_c,
                  thoughts_tokens=val_th,
                  total_tokens=val_tot,
                  parser_feedback=str(val_exc),
                  call_tag=call_tag,
                  prompt_sent=prompt_sent_this_turn,
                  raw_llm_response="[TRUNCATED OUTPUT]",
                  finish_reason="MAX_TOKENS",
                  context_message_count=ctx_msg_count,
                  context_char_count=ctx_char_count,
                  summarization_triggered=summarization_ran_this_turn,
                  subagent_call_tags=turn_subagent_tags,
              )
          )
          if callable(on_step):
            on_step(steps[-1])
          if _budget_exceeded():
            hit_token_cap = True
            break
          continue

        prev_hist_toks = self._count_chat_tokens(messages, msg_tokens)
        hud_tok_est = (
            self._estimate_text_tokens(budget_hud) if budget_hud else 0
        )
        user_msg_toks = (
            max(1, llm_res.prompt_tokens - prev_hist_toks - hud_tok_est)
            if llm_res.prompt_tokens > (prev_hist_toks + hud_tok_est)
            else self._estimate_text_tokens(clean_turn_prompt)
        )
        asst_msg_toks = max(
            1,
            llm_res.completion_tokens
            or self._estimate_text_tokens(llm_res.content),
        )
        messages.append(ChatMessage(role="user", content=clean_turn_prompt))
        messages.append(ChatMessage(role="assistant", content=llm_res.content))
        msg_tokens.extend([user_msg_toks, asst_msg_toks])
        policy_tokens += llm_res.total_tokens
        trial_input_tokens += int(llm_res.prompt_tokens or 0)
        trial_output_tokens += int(llm_res.completion_tokens or 0) + int(
            llm_res.thoughts_tokens or 0
        )

        parse_res = self.parser.parse_response(llm_res.content)
        feedback = ""
        if parse_res.error:
          feedback = f"ERROR: {parse_res.error}"
          if parse_res.warning:
            feedback += f"\nWARNINGS: {parse_res.warning}"
        elif parse_res.warning:
          feedback = f"WARNINGS: {parse_res.warning}"

        # Upstream parse-error recovery: ask model to fix JSON on next turn instead of crashing
        if parse_res.error:
          prompt = (
              f"Previous response had parsing errors:\n{feedback}\n\n"
              "Please fix these issues and provide a proper JSON response."
          )
          steps.append(
              RolloutStep(
                  turn_idx=turn_idx,
                  analysis=parse_res.analysis,
                  plan=parse_res.plan,
                  commands=[],
                  raw_terminal_output="",
                  intercepted_terminal_output=prompt,
                  requested_complete=False,
                  prompt_tokens=llm_res.prompt_tokens,
                  completion_tokens=llm_res.completion_tokens,
                  thoughts_tokens=llm_res.thoughts_tokens,
                  total_tokens=llm_res.total_tokens,
                  parser_feedback=feedback,
                  key_slot_id=llm_res.key_slot_id or "",
                  call_tag=call_tag,
                  prompt_sent=prompt_sent_this_turn,
                  raw_llm_response=llm_res.content,
                  model_name=llm_res.model_name,
                  finish_reason=llm_res.finish_reason,
                  llm_latency_ms=round(llm_res.latency_ms, 2),
                  context_message_count=ctx_msg_count,
                  context_char_count=ctx_char_count,
                  summarization_triggered=summarization_ran_this_turn,
                  subagent_call_tags=turn_subagent_tags,
              )
          )
          if callable(on_step):
            on_step(steps[-1])
          if _budget_exceeded():
            hit_token_cap = True
            break
          continue

        t_exec0 = time.monotonic()
        raw_out, terminal_output = self._execute_commands(
            commands=parse_res.commands,
            session=session,
            interceptor_code=interceptor_code,
            turn_idx=turn_idx,
            deadline=_effective_deadline(),
        )
        cmd_exec_ms = round((time.monotonic() - t_exec0) * 1000.0, 2)
        last_terminal_output = terminal_output

        was_pending_completion = pending_completion
        gate_fired_this_turn = False
        if parse_res.is_task_complete:
          if was_pending_completion:
            observation = terminal_output
          else:
            pending_completion = True
            premature_completions += 1
            gate_fired_this_turn = True
            observation = completion_gate_template.replace(
                "{terminal_output}", terminal_output
            )
        else:
          pending_completion = False
          if parse_res.compact_context:
            pending_voluntary_compaction = True
          if feedback and "WARNINGS:" in feedback:
            observation = (
                f"Previous response had warnings:\n{feedback}\n\n{terminal_output}"
            )
          else:
            observation = terminal_output

        steps.append(
            RolloutStep(
                turn_idx=turn_idx,
                analysis=parse_res.analysis,
                plan=parse_res.plan,
                commands=[
                    {
                        "keystrokes": c.keystrokes,
                        "duration": min(max(0.0, c.duration), 60.0),
                    }
                    for c in parse_res.commands
                ],
                raw_terminal_output=raw_out,
                intercepted_terminal_output=observation,
                requested_complete=parse_res.is_task_complete,
                prompt_tokens=llm_res.prompt_tokens,
                completion_tokens=llm_res.completion_tokens,
                thoughts_tokens=llm_res.thoughts_tokens,
                total_tokens=llm_res.total_tokens,
                parser_feedback=feedback,
                key_slot_id=llm_res.key_slot_id or "",
                call_tag=call_tag,
                prompt_sent=prompt_sent_this_turn,
                raw_llm_response=llm_res.content,
                model_name=llm_res.model_name,
                finish_reason=llm_res.finish_reason,
                llm_latency_ms=round(llm_res.latency_ms, 2),
                command_exec_ms=cmd_exec_ms,
                context_message_count=ctx_msg_count,
                context_char_count=ctx_char_count,
                completion_gate_triggered=gate_fired_this_turn,
                summarization_triggered=summarization_ran_this_turn,
                subagent_call_tags=turn_subagent_tags,
            )
        )
        if callable(on_step):
          on_step(steps[-1])

        if parse_res.is_task_complete and was_pending_completion:
          break

        prompt = observation
        if _budget_exceeded():
          hit_token_cap = True
          break

      return RolloutArtifact(
          steps=steps,
          total_turns=len(steps),
          policy_tokens=policy_tokens,
          subagent_tokens=subagent_tokens,
          total_tokens=policy_tokens + subagent_tokens,
          premature_completion_attempts=premature_completions,
          summarization_count=summarization_count,
          hit_token_cap=hit_token_cap,
          infra_error=False,
          infra_error_message="",
          final_terminal_output=last_terminal_output,
      )
    except Exception:
      session.stop()
      raise
