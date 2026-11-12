# `terminus2_base`: Self-Contained Open-Source Terminus-2 Harness Package

This directory contains the **complete, self-contained `Terminus-2` agent harness** (ported faithfully from the open-source [`laude-institute/harbor`](https://github.com/laude-institute/harbor) `agents/terminus_2/` codebase) implementing the `rrsi_exp.contracts.AgentHarness` contract.

Nothing inside `src/rrsi_exp/` hardcodes `Terminus-2` internals. Instead, `rrsi_exp` loads `harness.py` via `load_harness_plugin(...)`, hands it:
1. `instruction` (the natural-language task prompt — never the grading tests),
2. `sandbox` (`SandboxEnvironment` isolated Docker container where it may execute commands),
3. `llm` (`LLMProvider` stateless chat client with automatic standby API key failover), and
4. `editable_dir` (path to the current round's editable component state).

## Package Layout

```text
harnesses/terminus2_base/
├── harness.py               # Implements `AgentHarness` contract (`create_harness`)
├── agent_loop.py            # Multi-turn Terminus-2 loop, parse-error recovery, 2-step completion gate, 3-step QA summarization
├── json_parser.py           # Upstream `TerminusJSONPlainParser` (brace extractor, auto-fixes, field-order & newline warnings)
├── tmux_session.py          # Upstream `TmuxSession` (160x40 pane, 10M scrollback, incremental diff, >16KB base64 paste-buffer)
├── interceptor_sandbox.py   # Subprocess-isolated `python3 -I` runner for `interceptor.py` + 10KB head/tail byte limiter
└── editable/                # Baseline H0 state of the 5 RRSI-editable components:
    ├── 1_prompt/
    │   └── system_prompt.txt          # [prompt] Verbatim upstream `terminus-json-plain.txt`
    ├── 2_control_flow/
    │   └── completion_gate.txt        # [control_flow] Verbatim upstream 2-turn completion confirmation gate
    ├── 3_output_plumbing/
    │   └── interceptor.py             # [output_plumbing] Terminal observation preprocessor
    ├── 4_context_mgmt/
    │   └── summarizer_prompts.json    # [context_mgmt] Upstream 3-step subagent QA handoff prompts
    └── 5_skills/                      # [skill] `<skill_name>/SKILL.md` reusable playbooks
```

For a deep architectural walkthrough of the original open-source `Terminus-2` harness, see `docs/TERMINUS2_ORIGINAL_HARNESS_EXPLAINED.md`.
