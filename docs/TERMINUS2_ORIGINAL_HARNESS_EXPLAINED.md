# Inside the Original Open-Source `Terminus-2` Harness

> **Purpose of this Document:** Give you a complete, presentation-ready understanding of what is inside the official open-source **`Terminus-2`** agent harness ([`laude-institute/harbor`](https://github.com/laude-institute/harbor), `agents/terminus_2/`), why each engineering piece exists, and how `harnesses/terminus2_base/` packages it cleanly behind the `rrsi_exp` contract.

---

## 1. What Makes a Stateless LLM API an "Agent"? (The Core Mental Model)

An LLM endpoint (such as Gemini `generateContent`) is **completely stateless**:
- You send a list of tokens (`messages`) in an HTTP request.
- You receive completion tokens back.
- The API forgets everything the instant the HTTP response finishes.

An **Agent Harness** is the deterministic software system wrapped *around* that stateless API that turns token prediction into multi-step environment action:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                        AGENT HARNESS (Terminus-2)                          │
│                                                                            │
│  1. State Builder    : Renders prompt + maintains `messages[]` array       │
│  2. Stateless API    : Sends `messages[]` -> receives JSON action string   │
│  3. Output Parser    : Extracts & validates `{analysis, plan, commands}`   │
│  4. Action Actuator  : Types keystrokes into a persistent `tmux` shell     │
│  5. Observation Pipe : Diffs `tmux` scrollback + truncates interior bytes  │
│  6. Control & Memory : 2-turn completion gate + 3-step QA summarization    │
└────────────────────────────────────────────────────────────────────────────┘
```

**Why Stateless API + Local `messages[]` Enables Mid-Task API Key Failover:**
Because the conversation history `messages[]` and the `tmux` container live locally inside the harness/sandbox—*not* on the LLM server—if `API Key #1` hits a `429` rate/quota limit on Turn 14 of a 25-turn task, `SequentialReserveKeyPool` simply promotes standby `API Key #2` and resends the exact same `messages[]` array for Turn 14. The task continues seamlessly without restarting.

---

## 2. Philosophy of Open-Source `Terminus-2`

Unlike heavy coding harnesses (e.g., SWE-agent, OpenHands, Claude Code) that invent dozens of custom tools (`str_replace_editor`, `search_files`, `ast_grep`, `python_repl`), **Terminus-2** (created by the Terminal-Bench / Laude Institute team) was designed around a minimalist principle:

> **Give the LLM a real, persistent Linux `tmux` terminal—the exact interface a human systems engineer uses—and zero bespoke tool wrappers.**

Instead of native function-calling APIs (which behave inconsistently across model families), Terminus-2 asks the model to emit a single plain JSON object every turn containing raw terminal keystrokes and wait durations. Because the agent controls a genuine `tmux` PTY (`bash`), it can run `vim`/`ed`/heredocs, inspect processes, interrupt hung commands with `C-c`, send EOF with `C-d`, or poll background jobs.

---

## 3. File-by-File Map: Upstream Harbor vs. `harnesses/terminus2_base/`

| Upstream Open-Source File (`harbor/agents/terminus_2/`) | Self-Contained File in `harnesses/terminus2_base/` | Role in the Harness |
| :--- | :--- | :--- |
| `terminus_2.py` (`Terminus2`) | `agent_loop.py` (`Terminus2AgentLoop`) & `harness.py` (`Terminus2Harness`) | Multi-turn chat loop, `<available_skills>` discovery, parse-error recovery, 2-step completion gate, and 3-step QA context compaction |
| `terminus_json_plain_parser.py` | `json_parser.py` (`TerminusJSONPlainParser`) | Brace-balanced JSON extractor, missing-brace auto-repair, schema/order checks, and missing-`\n` batch warnings |
| `tmux_session.py` (`TmuxSession`) | `tmux_session.py` (`TmuxSession`) | Persistent `160x40` `tmux` pane, `10M`-line scrollback diffing, `C-c`/`C-d` key handling, and `>16KB` base64 `paste-buffer` staging |
| `templates/terminus-json-plain.txt` | `editable/1_prompt/system_prompt.txt` | **Editable Locus 1 (`prompt`)**: Verbatim 54-line Terminus-2 system/initial prompt |
| `_get_completion_confirmation_message` | `editable/2_control_flow/completion_gate.txt` | **Editable Locus 2 (`control_flow`)**: Verbatim 2-turn completion confirmation prompt |
| `_limit_output_length` + hook | `interceptor_sandbox.py` + `editable/3_output_plumbing/interceptor.py` | **Editable Locus 3 (`output_plumbing`)**: Subprocess-isolated terminal observation filter + 10KB head/tail byte limiter |
| `_summarize` (Subagents 1, 2, 3) | `editable/4_context_mgmt/summarizer_prompts.json` | **Editable Locus 4 (`context_mgmt`)**: Prompts for the 3-step subagent QA handoff compaction |
| `_build_skills_section` | `editable/5_skills/<name>/SKILL.md` | **Editable Locus 5 (`skill`)**: Reusable procedural `SKILL.md` files staged into `<workdir>/.skills/` |

---

## 4. The 7 Core Mechanisms Inside Original `Terminus-2`

### Mechanism 1: The Turn-1 Prompt & Keystroke Batching Protocol (`system_prompt.txt`)
On **Turn 1**, Terminus-2 sends `terminus-json-plain.txt` populated with `{instruction}` (plus `<available_skills>` XML if skills exist) and `{terminal_state}` (the initial `tmux` screen). Every turn, the model must respond with:

```json
{
  "analysis": "Analyze current terminal output and progress so far.",
  "plan": "Explain the next commands and what each is expected to accomplish.",
  "commands": [
    {"keystrokes": "ls -la\n", "duration": 0.1},
    {"keystrokes": "pytest -q\n", "duration": 5.0}
  ],
  "task_complete": false
}
```

Key design subtleties in the original prompt:
1. **Reasoning-Before-Action Ordering (`analysis` $\rightarrow$ `plan` $\rightarrow$ `commands`):** Forces chain-of-thought grounding on the terminal output *before* generating keystrokes (even when extended thinking is disabled on fast worker models like `flash`).
2. **Explicit Verbatim Keystrokes:** Nothing adds an automatic newline—commands must end with `\n` to execute, or use `tmux` key names (`C-c` for SIGINT, `C-d` for EOF).
3. **Non-Blocking Polling Pattern (`duration` capped at `60.0s`):** For fast commands (`ls`, `cd`, `cat`), the model sets `0.1s`. If a build or test is still running after `duration` elapses, Terminus-2 does *not* kill it—it captures the current terminal output and lets the model poll again using `{"keystrokes": "", "duration": 10.0}`!

---

### Mechanism 2: Interactive `TmuxSession` & The `>16KB` Paste-Buffer Trick (`tmux_session.py`)
Terminus-2 starts a detached `tmux` session inside the container:
```bash
tmux new-session -x 160 -y 40 -d -s <session> 'bash --login'
tmux set-option -g history-limit 10000000
```
*(Inside `DockerSandbox`, `TmuxSession.start()` runs `'bash --login'` matching upstream Harbor `tmux_session.py:402` so container `/etc/profile` toolchains like `conda`, `uv`, `cargo`, and `nvm` are on `PATH`; inside `HostSubprocessSandbox` unit tests, it uses `'bash --norc --noprofile'` to avoid sourcing developer host dotfiles.)*
- **Why `160x40`?** Standard `80x24` terminals wrap long compiler/stacktrace lines aggressively, confusing LLMs. A `160x40` geometry keeps log lines intact.
- **How `send-keys` handles both commands and `C-c`:** Terminus-2 runs `tmux send-keys -t <session> -- <keystrokes>`. Passing `--` stops flag parsing (so commands starting with `-` don't confuse `tmux`), while allowing `tmux` to interpret `"C-c"` as Ctrl+C and `"ls -la\n"` as literal text followed by Enter.
- **Why Upstream Added `_paste_key` (Base64 `load-buffer` + `paste-buffer`):**
  `tmux` has a hard internal C message-buffer ceiling of **~16 KB** (`command too long`). When an LLM writes a large file via `cat << 'EOF' > fix.py ...`, `tmux send-keys` silently fails if the payload exceeds 16 KB! Original `Terminus-2` solves this by checking UTF-8 byte length: if `> 16,000` bytes, it stages the text into `/tmp` in base64 chunks via `docker exec` (bypassing `tmux`'s socket limit) and injects it with `tmux load-buffer` + `tmux paste-buffer -d`.

---

### Mechanism 3: Incremental Scrollback Diffing (`get_incremental_output`)
If an agent runs a command that prints 200 lines of output, a `40`-row visible terminal pane (`tmux capture-pane -p`) would lose the top 160 lines! Conversely, sending the entire `10,000,000`-line scrollback on every turn would explode token cost.

Original `Terminus-2` solves both problems in `TmuxSession.get_incremental_output()`:
1. It captures the entire scrollback (`tmux capture-pane -p -S -`) and compares it against `self._previous_buffer`.
2. If the previous buffer is found as a prefix, it slices **only the newly appended lines** since the previous turn and labels the observation:
   `New Terminal Output:\n<new lines>`
3. If nothing new was printed, or if the screen was cleared / entered an interactive TUI (`vim`, `top`), it falls back to the `160x40` visible pane:
   `Current Terminal Screen:\n<visible 40 rows>`

---

### Mechanism 4: Head + Tail `10,000`-Byte Output Limiter (`_limit_output_length`)
What if a single command (`find /` or verbose compiler output) dumps 500 KB of text in one turn?
Instead of tail-only truncation (which loses the command's initial error message) or head-only truncation (which loses the final Python `Traceback` and exit prompt), original `Terminus-2` splits at **10,000 UTF-8 bytes**:
- Keeps the **first 5,000 bytes**
- Inserts `[... output limited to 10000 bytes; <N> interior bytes omitted ...]`
- Keeps the **last 5,000 bytes**

In our harness, `editable/3_output_plumbing/interceptor.py` runs right before this limiter inside a sandboxed `python3 -I` subprocess, allowing RRSI to evolve smarter log filters, compiler error extractors, or deduplicators!

---

### Mechanism 5: `TerminusJSONPlainParser` Auto-Repair & In-Loop Recovery (`json_parser.py`)
LLMs occasionally wrap JSON in ` ```json ... ``` ` prose, drop a final `}` brace, or forget `\n` between two batched commands. Instead of crashing the trial:
1. **Balanced-Brace Extractor:** Scans character-by-character tracking string quotes and `\` escapes to pull out the JSON object even if the LLM wrote text before/after it (attaching a `WARNINGS:` note).
2. **Auto-Fix Pipeline:** If `json.loads` fails, `_fix_incomplete_json` counts unmatched `{` vs `}` braces and appends missing closing braces automatically (`AUTO-CORRECTED: Fixed incomplete JSON...`).
3. **Missing-Newline Warning:** If `commands[0]` does not end with `\n` and is followed by `commands[1]`, the parser warns the LLM that the two commands concatenated onto the same bash line!
4. **In-Loop Error Recovery:** If the response is *still* unparseable, `Terminus-2` does **not** abort—it sends:
   ```text
   Previous response had parsing errors:
   ERROR: Missing required fields: commands

   Please fix these issues and provide a proper JSON response.
   ```
   as the next user message so the agent self-corrects on the very next turn.

---

### Mechanism 6: Two-Turn `_pending_completion` Confirmation Gate (`completion_gate.txt`)
One of the most impactful failure modes in coding agents is **premature completion**: the agent writes a script, assumes it worked without checking the output file, and sets `"task_complete": true` in the same batch.

Original `Terminus-2` uses a stateful boolean `_pending_completion`:
1. **First `"task_complete": true`:** Terminus-2 executes any commands in that batch, captures the resulting terminal state, sets `_pending_completion = True`, and replies with `completion_gate.txt`:
   > *"Current terminal state: `{terminal_output}` — Are you sure you want to mark the task as complete? This will trigger your solution to be graded and you won't be able to make any further corrections. If so, include `"task_complete": true` in your JSON response again."*
2. **If the agent spots a bug** and replies with `"task_complete": false` to run a fix, `_pending_completion` resets to `False`.
3. **Only when `"task_complete": true` is emitted twice in a row** does `Terminus-2` exit the loop!

*(Notice why `2_control_flow/completion_gate.txt` is such a high-leverage RRSI editable component: baseline `H0` only asks passively "Are you sure?", whereas RRSI frequently evolves it into an active self-verification checklist!)*

---

### Mechanism 7: Three-Step Subagent QA Context Summarization & Overflow Recovery (`summarizer_prompts.json`)
When a long debugging trajectory approaches the model's context window (`free_tokens < 8,000`; note upstream has **no** turn-count trigger, so `summarization_turn_threshold = 0` by default), naive single-pass summarization often drops crucial file paths, port numbers, or error details.

Original `Terminus-2` (`_summarize` & `_query_llm`, `terminus_2.py:955-1300`) implements a **3-Subagent Handoff Protocol** plus a reactive overflow recovery ladder:
1. **Subagent 1 (Summary Generator — sees full history):** Writes a structured summary covering Major Actions Completed, Important Information Learned, Challenging Problems Addressed, and Current Status.
2. **Subagent 2 (Fresh-Context Question Asker — sees ONLY `Original Task + Summary + Current Terminal Screen`):** Because Subagent 2 has *zero* access to the old chat history, it immediately notices any blind spots or missing specifics in the summary and asks $\ge 5$ clarifying questions!
3. **Subagent 3 (Answer Provider — sees full history + Summary):** Answers Subagent 2's questions in detail from the full transcript.
4. **Compacted Handoff & Failure Fidelity:** The main agent's `messages[]` array is replaced with `[Turn_1_Prompt, Question_Prompt, Questions]` followed by `Handoff_Prompt(Answers)`. If proactive summarization fails, `Terminus-2` logs the error and continues with `messages[]` unchanged. If an LLM call still hits `ContextLengthExceededError` (`LLMContextOverflowError`), `Terminus-2` unwinds the most recent `(user, assistant)` pairs until `>= 4,000` tokens are free and tries: (1) the 3-step summary above, (2) a short summary with the last `1,000` chars of the screen, or (3) `instruction + last 1,000 chars of screen`, failing the trial only if every fallback fails. *(Note: `rrsi_exp` sets `max_turns = 30` as an explicit episode budget cap vs. upstream Harbor's unbounded `1,000,000`-episode default.)*

---

## 5. Clean Architectural Boundary: `harnesses/terminus2_base/` vs. `src/rrsi_exp/`

```text
  src/rrsi_exp/ (Harness-Agnostic RRSI Engine)         harnesses/terminus2_base/ (Self-Contained Harness)
 ┌─────────────────────────────────────────────┐      ┌──────────────────────────────────────────────────┐
 │ 1. Creates isolated DockerSandbox           │      │                                                  │
 │    (stages ONLY task/workspace/, NO tests!) │─────▶│ harness.solve(instruction, sandbox, llm,         │
 │ 2. Wraps Gemini + Reserve API Key Failover  │      │               editable_dir)                      │
 │    into stateless `LLMProvider`             │      │   ├── Reads 5 editable files from `editable_dir` │
 │ 3. Passes current round's `editable_dir`    │◀─────│   ├── Runs Terminus-2 loop + tmux + parser       │
 │                                             │      │   └── Returns `RolloutArtifact`                  │
 │ 4. Kills lingering procs & copies in        │      └──────────────────────────────────────────────────┘
 │    `task/tests/verify.sh` AFTER solve()     │
 │ 5. Collects pass/fail + `verifier_failure`  │
 │ 6. Runs cached Analyst `F_t` (`pro`),       │
 │    Proposer (`argon`), & Leakage Critic     │
 │    (`pro`; Pruner off by default)           │
 │ 7. Runs RRSI Algorithm 2 Gate & saves next  │
 │    round's `champion_editable/` snapshot!   │
 └─────────────────────────────────────────────┘
```

Any future harness (`harnesses/my_new_harness/harness.py`) that subclasses `AgentHarness` in `src/rrsi_exp/contracts.py` is immediately compatible with the entire RRSI training, checkpointing, leakage-checking, and blind-test pipeline without changing a single line of `src/rrsi_exp/`.
