"""Terminus-2 `AgentHarness` Plugin (`harnesses/terminus2_base/harness.py`).

Implements the agreed `rrsi_exp.contracts.AgentHarness` contract so `rrsi_exp`
can execute and evolve `Terminus-2` as an external, self-contained harness
package without importing any `Terminus-2` internals inside `src/rrsi_exp/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Sequence

from rrsi_exp.contracts import (
    AgentHarness,
    EditableComponentSpec,
    LLMProvider,
    RolloutArtifact,
    SandboxEnvironment,
)

from .agent_loop import (
    SkillEntry,
    Terminus2AgentLoop,
    load_skills_from_editable_dir,
)
from .interceptor_sandbox import validate_interceptor_ast

PROMPT_REL = Path("1_prompt") / "system_prompt.txt"
GATE_REL = Path("2_control_flow") / "completion_gate.txt"
INTERCEPTOR_REL = Path("3_output_plumbing") / "interceptor.py"
SUMMARIZER_REL = Path("4_context_mgmt") / "summarizer_prompts.json"
SKILLS_REL_DIR = Path("5_skills")

TERMINUS2_EDITABLE_SPECS: tuple[EditableComponentSpec, ...] = (
    EditableComponentSpec(
        locus_id="system_prompt",
        rel_path=PROMPT_REL.as_posix(),
        rrsi_component="prompt",
        description=(
            "Main Terminus-2 system/initial prompt (`terminus-json-plain.txt`). "
            "Must preserve `{instruction}` and `{terminal_state}`."
        ),
        json_schema_hint="string containing `{instruction}` and `{terminal_state}`",
    ),
    EditableComponentSpec(
        locus_id="completion_gate",
        rel_path=GATE_REL.as_posix(),
        rrsi_component="control_flow",
        description=(
            "Two-step completion confirmation prompt shown when the agent sets "
            "`\"task_complete\": true` for the first time. Must preserve `{terminal_output}`."
        ),
        json_schema_hint="string containing `{terminal_output}`",
    ),
    EditableComponentSpec(
        locus_id="output_interceptor",
        rel_path=INTERCEPTOR_REL.as_posix(),
        rrsi_component="output_plumbing",
        description=(
            "Subprocess-isolated Python module defining "
            "`def intercept_observation(terminal_output: str, turn_idx: int) -> str:` "
            "(allowed stdlib imports: `re`, `json`, `math`, `collections`, `itertools`, `string`)."
        ),
        json_schema_hint="string of valid Python defining `intercept_observation(terminal_output: str, turn_idx: int) -> str`",
    ),
    EditableComponentSpec(
        locus_id="summarizer_prompts",
        rel_path=SUMMARIZER_REL.as_posix(),
        rrsi_component="context_mgmt",
        description=(
            "JSON object configuring Terminus-2's 3-step subagent QA handoff compaction: "
            "`summary_prompt` (`{instruction}`), `question_prompt` (`{instruction}`, `{summary}`, "
            "`{current_screen}`), `answer_prompt` (`{questions}`), and `handoff_prompt` (`{answers}`)."
        ),
        json_schema_hint='JSON object with keys "summary_prompt", "question_prompt", "answer_prompt", "handoff_prompt"',
    ),
    EditableComponentSpec(
        locus_id="skills",
        rel_path=f"{SKILLS_REL_DIR.as_posix()}/<skill_name>/SKILL.md",
        rrsi_component="skill",
        description=(
            "Reusable procedural `<skill_name>/SKILL.md` playbooks uploaded into "
            "`<workdir>/.skills/` and indexed in `<available_skills>`."
        ),
        json_schema_hint='array of objects `[{"name": str, "description": str, "body_markdown": str}]`',
    ),
)


class Terminus2Harness(AgentHarness):
  """Self-contained open-source `Terminus-2` implementation of `AgentHarness`."""

  def __init__(self, pkg_dir: Path):
    self._pkg_dir = pkg_dir.resolve()
    self._loop = Terminus2AgentLoop()

  @property
  def name(self) -> str:
    return "terminus-2"

  @property
  def package_dir(self) -> Path:
    return self._pkg_dir

  def editable_components(self) -> Sequence[EditableComponentSpec]:
    return TERMINUS2_EDITABLE_SPECS

  def validate_editable_state(self, editable_dir: Path) -> tuple[bool, str]:
    root = editable_dir.resolve()
    prompt_path = root / PROMPT_REL
    if not prompt_path.is_file():
      return False, f"Missing {PROMPT_REL.as_posix()}"
    prompt_txt = prompt_path.read_text(encoding="utf-8")
    for req in ("{instruction}", "{terminal_state}"):
      if req not in prompt_txt:
        return False, f"system_prompt is missing required placeholder {req!r}"

    gate_path = root / GATE_REL
    if not gate_path.is_file():
      return False, f"Missing {GATE_REL.as_posix()}"
    gate_txt = gate_path.read_text(encoding="utf-8")
    if "{terminal_output}" not in gate_txt:
      return (
          False,
          "completion_gate is missing required placeholder '{terminal_output}'",
      )

    inter_path = root / INTERCEPTOR_REL
    if not inter_path.is_file():
      return False, f"Missing {INTERCEPTOR_REL.as_posix()}"
    ok_ast, msg_ast = validate_interceptor_ast(
        inter_path.read_text(encoding="utf-8")
    )
    if not ok_ast:
      return False, msg_ast

    sum_path = root / SUMMARIZER_REL
    if not sum_path.is_file():
      return False, f"Missing {SUMMARIZER_REL.as_posix()}"
    try:
      sum_cfg = json.loads(sum_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
      return False, f"Invalid JSON in {SUMMARIZER_REL.as_posix()}: {exc}"
    if not isinstance(sum_cfg, dict):
      return False, f"{SUMMARIZER_REL.as_posix()} must be a JSON object"

    required_sum_placeholders: dict[str, tuple[str, ...]] = {
        "summary_prompt": ("{instruction}",),
        "question_prompt": ("{instruction}", "{summary}", "{current_screen}"),
        "answer_prompt": ("{questions}",),
        "handoff_prompt": ("{answers}",),
    }
    for key, reqs in required_sum_placeholders.items():
      val = sum_cfg.get(key)
      if not isinstance(val, str) or not val.strip():
        return False, f"summarizer_prompts missing non-empty string key {key!r}"
      for placeholder in reqs:
        if placeholder not in val:
          return (
              False,
              f"summarizer_prompts[{key!r}] missing required placeholder {placeholder!r}",
          )

    if not (root / SKILLS_REL_DIR).is_dir():
      return False, f"Missing directory {SKILLS_REL_DIR.as_posix()}"

    return True, "OK"

  def serialize_editable_state(self, editable_dir: Path) -> dict[str, Any]:
    root = editable_dir.resolve()
    skills = load_skills_from_editable_dir(root)
    return {
        "system_prompt": (root / PROMPT_REL).read_text(encoding="utf-8"),
        "completion_gate": (root / GATE_REL).read_text(encoding="utf-8"),
        "output_interceptor": (root / INTERCEPTOR_REL).read_text(
            encoding="utf-8"
        ),
        "summarizer_prompts": json.loads(
            (root / SUMMARIZER_REL).read_text(encoding="utf-8")
        ),
        "skills": [
            {
                "name": s.name,
                "description": s.description,
                "body_markdown": s.body_markdown,
            }
            for s in skills
        ],
    }

  def _write_skills_dir(
      self, editable_dir: Path, raw_skills: list[dict[str, Any]], cap: int
  ) -> None:
    skills_dir = editable_dir / SKILLS_REL_DIR
    readme_text = ""
    if (skills_dir / "README.md").is_file():
      readme_text = (skills_dir / "README.md").read_text(encoding="utf-8")
    if skills_dir.exists():
      shutil.rmtree(skills_dir)
    skills_dir.mkdir(parents=True, exist_ok=True)
    if readme_text:
      (skills_dir / "README.md").write_text(readme_text, encoding="utf-8")

    for item in raw_skills[:cap]:
      if not isinstance(item, dict):
        continue
      entry = SkillEntry(
          name=str(item.get("name", "skill")).strip() or "skill",
          description=str(item.get("description", "")).strip(),
          body_markdown=str(item.get("body_markdown", "")).strip(),
      )
      safe_dir = "".join(
          ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in entry.name
      ).strip("_") or "skill"
      sdir = skills_dir / safe_dir
      sdir.mkdir(parents=True, exist_ok=True)
      (sdir / "SKILL.md").write_text(entry.to_skill_md(), encoding="utf-8")

  def apply_edits(
      self,
      parent_editable_dir: Path,
      target_editable_dir: Path,
      proposal: dict[str, Any],
      allowed_loci: Sequence[str],
      max_skills_cap: int = 5,
  ) -> list[str]:
    self.clone_editable_dir(parent_editable_dir, target_editable_dir)
    allowed = set(allowed_loci)

    # Accept both canonical locus names and legacy aliases cleanly
    updates = proposal.get("updates") if isinstance(proposal.get("updates"), dict) else proposal

    if "system_prompt" in allowed:
      val = updates.get("system_prompt") or updates.get("system_prompt_template")
      if isinstance(val, str) and val.strip():
        (target_editable_dir / PROMPT_REL).write_text(val, encoding="utf-8")

    if "completion_gate" in allowed:
      val = updates.get("completion_gate") or updates.get("completion_gate_prompt")
      if isinstance(val, str) and val.strip():
        (target_editable_dir / GATE_REL).write_text(val, encoding="utf-8")

    if "output_interceptor" in allowed:
      val = updates.get("output_interceptor") or updates.get(
          "observation_interceptor_code"
      )
      if isinstance(val, str) and val.strip():
        (target_editable_dir / INTERCEPTOR_REL).write_text(val, encoding="utf-8")

    if "summarizer_prompts" in allowed:
      val = updates.get("summarizer_prompts")
      if isinstance(val, dict):
        merged = json.loads(
            (parent_editable_dir / SUMMARIZER_REL).read_text(encoding="utf-8")
        )
        for k in ("summary_prompt", "question_prompt", "answer_prompt", "handoff_prompt"):
          if isinstance(val.get(k), str) and val[k].strip():
            merged[k] = val[k]
        (target_editable_dir / SUMMARIZER_REL).write_text(
            json.dumps(merged, indent=2) + "\n", encoding="utf-8"
        )

    if "skills" in allowed and isinstance(updates.get("skills"), list):
      self._write_skills_dir(
          target_editable_dir, updates["skills"], cap=max_skills_cap
      )

    return self.detect_changed_loci(parent_editable_dir, target_editable_dir)

  def revert_locus(
      self,
      candidate_editable_dir: Path,
      parent_editable_dir: Path,
      locus_id: str,
  ) -> None:
    rel_map = {
        "system_prompt": PROMPT_REL,
        "completion_gate": GATE_REL,
        "output_interceptor": INTERCEPTOR_REL,
        "summarizer_prompts": SUMMARIZER_REL,
    }
    if locus_id in rel_map:
      rel = rel_map[locus_id]
      shutil.copy2(parent_editable_dir / rel, candidate_editable_dir / rel)
    elif locus_id == "skills":
      dst = candidate_editable_dir / SKILLS_REL_DIR
      if dst.exists():
        shutil.rmtree(dst)
      shutil.copytree(parent_editable_dir / SKILLS_REL_DIR, dst)

  def compress_locus_for_simplicity(
      self,
      editable_dir: Path,
      locus_id: str,
      pruner_fn: Any,
  ) -> bool:
    if locus_id != "completion_gate":
      return False
    gate_file = editable_dir / GATE_REL
    current_text = gate_file.read_text(encoding="utf-8")
    compressed = pruner_fn(
        locus_id="completion_gate",
        current_text=current_text,
        required_placeholders=("{terminal_output}",),
    )
    if (
        isinstance(compressed, str)
        and compressed.strip()
        and "{terminal_output}" in compressed
    ):
      gate_file.write_text(compressed.strip() + "\n", encoding="utf-8")
      return True
    return False

  def solve(
      self,
      instruction: str,
      sandbox: SandboxEnvironment,
      llm: LLMProvider,
      editable_dir: Path,
      *,
      seed: int | None = None,
      max_turns: int = 60,
      max_trial_tokens: int = 2_500_000,
      max_input_tokens: int = 2_000_000,
      max_output_tokens: int = 500_000,
      timeout_sec: float | None = None,
      task_id: str = "",
      on_step: Any = None,
  ) -> RolloutArtifact:
    return self._loop.run(
        instruction=instruction,
        sandbox=sandbox,
        llm=llm,
        editable_dir=editable_dir,
        seed=seed,
        max_turns=max_turns,
        max_trial_tokens=max_trial_tokens,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        timeout_sec=timeout_sec,
        task_id=task_id,
        on_step=on_step,
    )


def create_harness(package_dir: Path) -> AgentHarness:
  """Plugin entrypoint called by `rrsi_exp.contracts.load_harness_plugin`."""
  return Terminus2Harness(package_dir)
