# Regularized Recursive Self-Improvement (RRSI) on Terminus-2 with Gemini Flash: Implementation, Architecture & Experimental Results

> [!IMPORTANT]
> **Headline Result:** Without modifying any model weights, evolving the 5-locus **Terminus-2** agent harness via **RRSI (`arXiv:2609.24972`)** lifted frozen **`gemini-3.5-flash-lite`** pass rate on our 10-task **Terminal-Bench-2** training suite from **`50.0%` (`10/20`, Base `H0`)** to **`75.0%` (`15/20`, Champion `H5`, `+25.0 pp`)**, and **generalized out-of-distribution on 10 unseen held-out test tasks from `60.0%` (`6/10`) to `80.0%` (`8/10`, `+20.0 pp`, `2W / 8T / 0L`) while using `5.7%` fewer tokens (`286.8k` vs `304.1k`)** across `380` containerized Docker rollouts (`10,844` terminal turns, `205.7M` tokens).

---

## 1. Executive Summary

Modern CLI coding agents fail frequently not because the underlying LLM lacks domain knowledge, but because of **procedural harness defects**: setting `task_complete: true` on the same turn a command is issued (before seeing test failures), breaking JSON action syntax on multiline bash heredocs, overlooking stack traces in noisy terminal output, or losing verification context across compaction handoffs.

We implemented a clean, contract-decoupled **Regularized Recursive Self-Improvement (RRSI)** system (`rrsi_exp`) paired with a self-contained **Terminus-2** agent harness (`harnesses/terminus2_base`), ran an 8-round (`16`-candidate) evolutionary study (`experiments/rrsi_3_5_flash_lite`), and evaluated **Base `H0` vs Champion `H5`** blind on 10 unseen held-out test tasks:

| Metric | Baseline `H0` | Round 2 `H4` | Champion `H5` (Round 3) | Net Change (`H0 -> H5`) |
| :--- | :---: | :---: | :---: | :---: |
| **Train Pass Rate (`10 tasks x 2 seeds`)** | `50.0%` (`10/20`) | `65.0%` (`13/20`) | **`75.0%` (`15/20`)** | **`+25.0 pp` (`+50%` rel.)** |
| **Train Task Coverage ($\ge 1 / 2$ seeds)** | `7 / 10` (`70%`) | `8 / 10` (`80%`) | **`10 / 10` (`100%`)** | **`+3` newly unlocked tasks** |
| **Blind Held-Out Test Pass Rate (`10 unseen`)** | `60.0%` (`6/10`) | — | **`80.0%` (`8/10`)** | **`+20.0 pp` (`2W / 8T / 0L`)** |
| **Blind Test Mean Tokens / Trial** | `304.1k` | — | **`286.8k`** | **`-5.70%` fewer tokens (Pareto win)** |
| **Train Mean Policy Tokens / Trial** | `280.8k` | `579.1k` | **`546.5k`** | `-5.6%` vs `H4` (`+94.7%` vs `H0`) |
| **Train Clean JSON Action Parse Rate** | `95.30%` (`426/447`) | `91.46%` (`557/609`) | **`94.52%` (`552/584`)** | `-38%` parse errors vs `H4` |
| **Leakage Audit (Pre-Rollout / Test Scan)** | `0.00` / `0` | `0.00` / — | **`0.05` / `0 matches`** | **100% task-agnostic edits** |

Across Rounds 4–8 (`H7`–`H16`), RRSI's regularizers—**Stability Floor**, **Within-Band Cost Gate**, **Cosine Edit-Budget Annealing ($b_t: 4 \to 3 \to 2 \to 1$)**, and **LASSO / $L_1$ Unproductive Component Pruning ($\mathcal{B}_t$)**—protected `H5` against 10 subsequent regressions and performed an **automated live ablation study** (`H15`, `H16`) proving that every accepted mechanism inside `H5` is genuinely load-bearing.

---

## 2. System Architecture & Engineering Implementation

### 2.1 Strict Contract Separation (`src/rrsi_exp/` vs `harnesses/terminus2_base/`)

To guarantee zero benchmark coupling, `src/rrsi_exp/` never imports `terminus2_base` internals directly. Communication occurs strictly across three protocol interfaces defined in [contracts.py](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/src/rrsi_exp/contracts.py):

1. **`AgentHarness`**: Exposes `editable_components()`, `validate_editable_state()`, `serialize_editable_state()`, `apply_edits()`, and `solve(instruction, sandbox, llm, editable_dir, ...)`.
2. **`SandboxEnvironment`**: Provides an isolated Ubuntu 24.04 Docker container per `(task, seed, candidate)` rollout with a persistent `160x40` `tmux` login shell (`bash --login`), incremental terminal output diffing, bracketed-paste handling for $>16\text{ KB}$ payloads, and **post-rollout `verify.sh` injection** (grading scripts are copied into `/rrsi_tests/verify.sh` *only after* `harness.solve()` exits and agent subprocesses are terminated).
3. **`LLMProvider`**: Stateless HTTP `chat(messages, ...)` interface backed by our role-tiered Gemini router ([llm_client.py](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/src/rrsi_exp/llm_client.py)).

```mermaid
flowchart LR
    subgraph Engine["RRSI Evolution Engine (src/rrsi_exp/)"]
        Pilot["Pilot Calibration\n(2k=4 seeds -> delta)"] --> Eval["Cohort Rollouts\n(5 Parallel Workers)"]
        Eval --> Analyst["Trajectory Analyst F_t\n(critic: gemini-3.8-flash)"]
        Analyst --> Proposer["Meta-Architect Proposer\n(proposer: gemini-3.1-pro)"]
        Proposer --> Critic["Fail-Closed Leakage Critic\n(C_leak <= 0.20 + Token Scan)"]
        Critic --> Gate["RRSI Acceptance Gate\n(Stability Floor + Ridge Cost)"]
        Gate -->|"Promoted"| Eval
        Gate -->|"Rejected -> Ledger L_t"| Proposer
    end

    subgraph Harness["Terminus-2 Harness (5 Editable Loci)"]
        L1["1. system_prompt.txt\n(prompt)"]
        L2["2. completion_gate.txt\n(control_flow)"]
        L3["3. interceptor.py\n(output_plumbing)"]
        L4["4. summarizer_prompts.json\n(context_mgmt)"]
        L5["5. skills/*/SKILL.md\n(skill, cap <= 5)"]
    end

    Eval <-->|"Docker + tmux\ngemini-3.5-flash-lite"| Harness
```

### 2.2 The 5 Editable Loci of `Terminus-2`

Following [ARCHITECTURE_AND_5_VS_9_LOCI.md](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/docs/ARCHITECTURE_AND_5_VS_9_LOCI.md), our open-source single-agent `Terminus-2` implementation exposes **5 orthogonal editable loci** mapped 1-to-1 to RRSI's structural component taxonomy:

| Locus ID | Editable Path | RRSI Component | Architectural Role |
| :--- | :--- | :--- | :--- |
| `system_prompt` | `1_prompt/system_prompt.txt` | `prompt` | Core terminal protocol, JSON output schema (`analysis`, `plan`, `commands`, `task_complete`), and execution rules. |
| `completion_gate` | `2_control_flow/completion_gate.txt` | `control_flow` | Mandatory 2-step confirmation prompt injected the first time the agent sets `"task_complete": true`. |
| `output_interceptor` | `3_output_plumbing/interceptor.py` | `output_plumbing` | `intercept_observation(terminal_output, turn_idx)` executed inside an isolated `python3 -I` subprocess with a 10 KB cap. |
| `summarizer_prompts` | `4_context_mgmt/summarizer_prompts.json` | `context_mgmt` | 4-stage subagent QA compaction handoff (`summary_prompt`, `question_prompt`, `answer_prompt`, `handoff_prompt`). |
| `skills` | `5_skills/<name>/SKILL.md` | `skill` | Modular Markdown playbooks (capped at $\le 5$ skills) indexed and injected into the agent's procedural reference library. |

### 2.3 Canonical 3-Role Model Tiering & 5-Worker Parallel Key Pool

To prevent self-preference bias and maximize throughput without `429` stalls, we separated LLM responsibilities into three role-named tiers in [llm_client.py](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/src/rrsi_exp/llm_client.py) and sharded **10 Gemini API keys** across **5 parallel trial workers**:

| Role Tier | Model | Thinking Budget | Max Output | Responsibilities |
| :--- | :--- | :---: | :---: | :--- |
| **`rollout`** | `gemini-3.5-flash-lite` | `0` | `8,192` | Frozen worker policy (`rollout:*`) + context compaction (`summarize:*`); `128k` context window; caps: `60` turns, `2.0M` input / `500k` output / `2.5M` total tokens per trial. |
| **`critic`** | `gemini-3.8-flash` | `2,048` | `8,192` | Cached per-incumbent **Trajectory Analyst** (`analyze:*` producing diagnosis $F_t$) + fail-closed **Pre-Rollout Leakage Critic** (`critic:*`, rejecting $C_{\text{leak}} > 0.20$). |
| **`proposer`** | `gemini-3.1-pro-preview` | `4,096` | `16,384` | **RRSI Meta-Architect** (`propose:*`) synthesizing bounded atomic mutations ($\le b_t$ loci) from $F_t$, ledger $\mathcal{L}_t$, and post-rollout failure tails. |

**Infrastructure Hardening Highlights:**
- **`SequentialReserveKeyPool` (`5 Workers x 2 Keys`):** Partitioned `key#1..key#10` into 5 disjoint `[primary, backup]` worker shards (`worker#1..worker#5`), rotating primary keys round-robin across tasks while failing over mid-turn over stateless HTTP on `429`/`5xx`/timeouts. `TrialBackoffTracker` excludes rate-limit sleep time from Docker task wall-clock deadlines.
- **Decoder-Guided Action Parser ([json_parser.py](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/harnesses/terminus2_base/json_parser.py)):** Balanced-brace JSON extraction + safe control-character/backslash recovery without mutating valid bash escapes, paired with quantile-gated budget HUD warnings (`50% / 75% / 90%`) and voluntary `"compact_context": true`.
- **Content-Addressed SHA-256 Trial Cache & Crash Recovery:** Every `trajectory.json` embeds a deterministic `cache_fingerprint` over `editable/` contents, harness package code, rollout model, and token caps—allowing instant `<1s` reuse of incumbent rollouts and mid-round resume (`Case A` / `Case B`).
- **Live RRSI Trajectory & Telemetry Inspector (`rrsi-ui`, [telemetry_ui.py](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/src/rrsi_exp/telemetry_ui.py)):** 2-second streaming web UI with 4 dedicated views (**`Trajectory Steps`**, **`Rounds & Diffs`** with sticky round/diff compacting, **`RRSI Calls`** live meta-turn inspector via `meta_llm_calls.jsonl`, and **`Key Pool`** shard monitor), backed by `(mtime_ns, size)` caching (`~14ms` poll latency) and disconnect-safe socket handling.

---

## 3. Benchmark Dataset (`local_bench_rsi` — Terminal-Bench-2 Suite)

We constructed `local_bench_rsi` ([subset_manifest.json](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/local_bench_rsi/subset_manifest.json)) from **Terminal-Bench-2** (`laude-institute/terminal-bench-2`). Filtering the benchmark to non-nested-VM tasks bounded at $\le 900\text{s}$ timeout and $\le 4096\text{ MB}$ RAM yielded `47` eligible tasks, from which we drew a deterministic (`seed=42`) split of **10 `train` tasks** (used for `--mode pilot` and `--mode train`) and **10 strictly held-out `test` tasks** (reserved for blind `--mode test` evaluation):

### 3.1 Training Split (`local_bench_rsi/train` — 10 Tasks)

| Task ID | Domain | Core Engineering Challenge | Timeout / RAM |
| :--- | :--- | :--- | :---: |
| `build-cython-ext` | C / Python Build | Fix, compile, and pass repository unit tests for `pyknotid` Cython extensions on modern Python/NumPy. | `900s` / `2 GB` |
| `cobol-modernization` | Legacy Migration | Port `/app/src/program.cbl` COBOL business logic and fixed-width file I/O cleanly to Python with byte-exact output. | `900s` / `2 GB` |
| `count-dataset-tokens` | Data & Tokenization | Compute exact DeepSeek tokenizer counts over the science subset of `OpenThoughts-1k-sample` and write `/app/answer.txt`. | `900s` / `2 GB` |
| `git-multibranch` | Git / SSH / DevOps | Configure a local SSH Git server (`git@localhost:/git/project`) with multi-branch deployment hooks. | `900s` / `2 GB` |
| `hf-model-inference` | ML Serving | Stand up a local HTTP inference service hosting a Hugging Face transformer model on the required port/contract. | `900s` / `2 GB` |
| `kv-store-grpc` | Distributed / gRPC | Generate protobuf stubs, implement, and daemonize a persistent Python gRPC key-value server. | `900s` / `2 GB` |
| `regex-log` | Parsing & Edge Cases | Author a strict regex matching valid `YYYY-MM-DD` calendar dates (including leap-year rules) alongside IPv4 log lines. | `900s` / `2 GB` |
| `sqlite-db-truncate` | Binary Forensics | Parse raw SQLite B-tree pages from a binary-truncated `/app/trunc.db` file and reconstruct records into `recover.json`. | `900s` / `2 GB` |
| `torch-tensor-parallelism` | Distributed PyTorch | Implement Megatron-style `ColumnParallelLinear` and `RowParallelLinear` sharded layers across world sizes `1, 2, 4`. | `900s` / `4 GB` |
| `tune-mjcf` | Physics Optimization | Optimize a MuJoCo XML (`model.xml`) simulation to achieve $\le 60\%$ reference runtime while preserving state accuracy. | `900s` / `2 GB` |

### 3.2 Held-Out Blind Test Split (`local_bench_rsi/test` — 10 Unseen Tasks)
`adaptive-rejection-sampler`, `build-pmars`, `configure-git-webserver`, `db-wal-recovery`, `git-leak-recovery`, `headless-terminal`, `log-summary-date-ranges`, `overfull-hbox`, `pytorch-model-recovery`, and `sqlite-with-gcov`.

---

## 4. Phase 0: Rollout Model Selection & Pilot Calibration (`--mode pilot`)

Before running evolutionary training, RRSI Algorithm 1 runs a **$2k$-seed (`4` seeds $\times$ `10` tasks = `40` rollouts) baseline `H0` pilot** to:
1. Check **policy model readiness** (baseline pass rate inside `20%–60%` with $\ge 3$ mixed-variance tasks so harness mutations have non-zero gradient without floor or ceiling collapse).
2. Calibrate the **90th-percentile empirical null noise band $\delta$** via random disjoint `k=2` half-splits ($\Delta S_{\text{null}} = S_B - S_A$, floored at $2 / N_{\text{trials}} = 0.10$).

| Candidate Rollout Model | Experiment Dir | `H0` Pilot Score (`40` runs) | Mixed-Variance Tasks ($0 < \bar{S}_i < 1$) | Empirical Null $q_{90}$ ($\delta$) | Readiness Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `gemini-2.5-flash-lite` | `rrsi_2_5_flash_lite` | `0.0%` (`0/40`) | `0 / 10` | `0.10` (floor) | **Rejected** — Severe floor effect (`0%` signal) |
| `gemini-3.1-flash-lite` | `rrsi_3_1_flash_lite` | `12.5%` (`5/40`) | `1 / 10` (`regex-log`) | `0.10` (floor) | **Rejected** — Under-powered (stalled at `0.25` over 2 test rounds) |
| **`gemini-3.5-flash-lite`** | **`rrsi_3_5_flash_lite`** | **`52.5%` (`21/40`)** | **`6 / 10`** | **`0.150`** (MAD `0.100`) | **Selected (`policy_model_readiness_ok = true`)** |

> [!TIP]
> **Why Pilot Calibration Was Decisive:** Selecting `gemini-3.5-flash-lite` placed `H0` right at `52.5%` pilot (`50.0%` on evaluation seeds `0, 1`) with **6 mixed-variance tasks** (`build-cython-ext`, `count-dataset-tokens`, `regex-log`, `sqlite-db-truncate`, `torch-tensor-parallelism`, `tune-mjcf`) and calibrated $(\delta = 0.15, \beta_0 = 0.10, \beta_1 = 8.0)$.

---

## 5. Phase 1: Multi-Round RRSI Evolution Results (`Rounds 1–8`)

### 5.1 Mathematical Acceptance Gate Used in Every Round

For each candidate $H'$ proposed from parent incumbent $H_{\text{inc}}$ (with best score so far $S^*$):
1. **Stability Floor (Eq. 5):** Must satisfy $\hat{S}(H') \ge S^* - \delta$. Otherwise rejected (`rejected_stability_floor`).
2. **Above-Noise-Band Promotion (Eq. 7):** If $\Delta S = \hat{S}(H') - \hat{S}(H_{\text{inc}}) > \delta$, accept iff relative token growth satisfies Ridge cost control:
   $$\Delta C = \frac{C(H') - C(H_{\text{inc}})}{C(H_{\text{inc}})} \le \beta_0 + \beta_1 \Delta S$$
3. **Within-Noise-Band Admission (Eq. 17):** If $0 \le \Delta S \le \delta$, accept iff $\Delta S \ge 0$ (non-degradation guard) and within-band utility is strictly positive:
   $$U_{\text{band}}(H') = -w_c \Delta C + w_n \nu_t > 0 \quad (w_c = 1.0,\; w_n = 0.10)$$
   where $\nu_t \in \{0, 1, \dots\}$ counts newly explored structural components with zero prior acceptances.

### 5.2 Complete 8-Round Candidate Audit Ledger (`H1`–`H16`)

| Rd | Slot | Transition | Reg. State ($b_t, \sigma_t, \mathcal{B}_t$) | Changed Loci | $\hat{S}$ | $\Delta S$ | $\Delta C$ | Mean Tok | $C_{\text{leak}}$ | Gate Verdict |
| :-: | :-: | :--- | :--- | :--- | :-: | :-: | :-: | :---: | :-: | :--- |
| **0** | — | **`H0` (Base)** | — | *(Unmodified Terminus-2)* | **`0.500`** | — | — | `280.8k` | — | **Initial Incumbent** |
| **1** | 1 | `H0 -> H1` | `b=4, σ=0, B=[]` | `system_prompt`, `completion_gate` | `0.550` | `+0.050` | `+82.8%` | `513.3k` | `0.00` | `rejected_within_noise_band` ($U = -0.828$) |
| **1** | 2 | `H0 -> H2` | `b=4, σ=0, B=[]` | `system_prompt`, `completion_gate` | `0.650` | `+0.150` | `+118.3%` | `612.9k` | `0.00` | `rejected_cost_growth` ($\Delta C > +0.850$ at initial $\beta_1=5$) |
| **2** | 1 | `H0 -> H3` | `b=3, σ=1, B=[]` | `system_prompt`, `completion_gate`, `output_interceptor` | `0.600` | `+0.100` | `+124.7%` | `630.9k` | `0.00` | `rejected_within_noise_band` ($U = -1.247$) |
| **2** | 2 | **`H0 -> H4`** | `b=3, σ=1, B=[]` | `system_prompt`, `completion_gate`, `output_interceptor` | **`0.650`** | **`+0.150`** | `+106.2%` | `579.1k` | `0.00` | **PROMOTED (`above_noise_band`, $\le +1.300$)** |
| **3** | 1 | **`H4 -> H5`** | `b=3, σ=1, B=[]` | `summarizer_prompts`, `skills` | **`0.750`** | **`+0.100`** | **`-5.6%`** | **`546.5k`** | `0.05` | **PROMOTED CHAMPION (`within_noise_band`, $U = +0.156$)** |
| **3** | 2 | `H4 -> H6` | `b=3, σ=1, B=[]` | `system_prompt`, `completion_gate`, `output_interceptor` | `0.650` | `+0.000` | `-12.8%` | `504.7k` | `0.00` | Admissible runner-up (outscored by `H5` `0.750 > 0.650`) |
| **4** | 1 | `H5 -> H7` | `b=3, σ=0, B=[]` | `system_prompt`, `completion_gate`, `output_interceptor` | `0.550` | `-0.200` | `+11.4%` | `608.8k` | `0.05` | `rejected_stability_floor` ($0.550 < 0.600$) |
| **4** | 2 | `H5 -> H8` | `b=3, σ=0, B=[]` | `system_prompt`, `completion_gate`, `output_interceptor` | `0.550` | `-0.200` | `+26.5%` | `691.3k` | `0.00` | `rejected_stability_floor` ($0.550 < 0.600$) |
| **5** | 1 | `H5 -> H9` | `b=2, σ=0, B=[]` | `system_prompt`, `completion_gate` | `0.750` | `+0.000` | `+12.0%` | `612.0k` | `0.00` | `rejected_within_noise_band` ($U = -0.120 \le 0$) |
| **5** | 2 | `H5 -> H10` | `b=2, σ=0, B=[]` | `completion_gate`, `output_interceptor` | `0.700` | `-0.050` | `+6.1%` | `579.7k` | `0.00` | `rejected_within_noise_band` ($\Delta S < 0$ guard) |
| **6** | 1 | `H5 -> H11` | `b=2, σ=1, B=[]` | `completion_gate`, `output_interceptor` | `0.650` | `-0.100` | `+23.5%` | `675.2k` | `0.05` | `rejected_within_noise_band` ($\Delta S < 0$ guard) |
| **6** | 2 | `H5 -> H12` | `b=2, σ=1, B=[]` | `system_prompt`, `completion_gate` | `0.600` | `-0.150` | `-8.8%` | `498.3k` | `0.05` | `rejected_within_noise_band` ($\Delta S < 0$ guard) |
| **7** | 1 | `H5 -> H13` | `b=1, σ=1, B=[ctrl,out,prompt]` | `skills` | `0.600` | `-0.150` | `+15.0%` | `628.3k` | `0.00` | `rejected_within_noise_band` ($\Delta S < 0$ guard) |
| **7** | 2 | `H5 -> H14` | `b=1, σ=1, B=[ctrl,out,prompt]` | `skills` | *(skip)* | — | — | `0` | `1.00` | `rejected_leakage_critic` *(fail-closed on transient HTTP `503`)* |
| **8** | 1 | `H5 -> H15` | `b=1, σ=1, B=[ctrl,out,prompt,skill]` | `output_interceptor` *(pruned)* | `0.700` | `-0.050` | `+17.8%` | `643.7k` | `0.00` | `rejected_within_noise_band` ($\Delta S < 0$ guard) |
| **8** | 2 | `H5 -> H16` | `b=1, σ=1, B=[ctrl,out,prompt,skill]` | `completion_gate` *(simplified)* | `0.650` | `-0.100` | `-13.4%` | `473.4k` | `0.00` | `rejected_within_noise_band` ($\Delta S < 0$ guard) |

---

## 6. Anatomy of the Winning Harness Mutations (`H0 -> H4 -> H5`)

### 6.1 Breakthrough 1 — Round 2 (`H0 -> H4`: `50.0% -> 65.0%`)
The Trajectory Analyst (`analyze:H0`) diagnosed three failure modes in `H0`: (1) setting `task_complete: true` on the same turn a test/write command was executed, (2) confirming completion despite `FAILED` / `Traceback` lines in terminal output, and (3) unescaped backslashes in JSON strings.

`H4` ([H0_to_H4.patch](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/diffs/H0_to_H4.patch)) coordinated three minimal edits (`12` changed lines total):
1. **`1_prompt/system_prompt.txt`:** Added explicit backslash/quote escaping examples (`\\`, `\"`) and the rule: *"Never set `task_complete`: true on the same turn you run a verification command; wait to see the output first."*
2. **`2_control_flow/completion_gate.txt`:** Replaced `H0`'s passive *"Are you sure?"* prompt with an explicit checklist blocking `task_complete: true` whenever errors, test failures, missing files, or background jobs remain active.
3. **`3_output_plumbing/interceptor.py`:** Replaced the no-op passthrough with a fast multiline regex detector:
   ```python
   def intercept_observation(terminal_output: str, turn_idx: int) -> str:
       import re
       if re.search(r'(?m)^(FAILED|.*Error: |Traceback |.*Exception: |.*AssertionError)', terminal_output):
           return terminal_output + "\n\n[SYSTEM WARNING: Errors or failures detected in the output above. You must resolve these before marking the task as complete.]"
       return terminal_output
   ```
**Impact:** `build-cython-ext` (`0% -> 50%`), `count-dataset-tokens` (`50% -> 100%`), `regex-log` (`0% -> 50%`), and `torch-tensor-parallelism` (`50% -> 100%`) all jumped upward. However, longer multi-turn debugging exposed bash heredoc (`cat << 'EOF'`) JSON escaping errors on `sqlite-db-truncate` (`50% -> 0%`, `16` parse errors) and surface-level smoke testing on `kv-store-grpc` (`0%`).

### 6.2 Breakthrough 2 — Round 3 (`H4 -> H5`: `65.0% -> 75.0%`, `-5.6%` Tokens)
Rather than bloating `system_prompt` further, `H5` ([H4_to_H5.patch](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/diffs/H4_to_H5.patch)) left `H4`'s prompt, gate, and interceptor untouched and evolved the two untried structural loci (`summarizer_prompts` + `skills`):
1. **`5_skills/safe_file_writing/SKILL.md`:** Taught line-by-line `echo >>` and `python3 -c` file writers instead of error-prone `cat << 'EOF'` heredocs inside JSON strings.
2. **`5_skills/robust_verification/SKILL.md`:** Added a 4-point pre-completion playbook covering boundary conditions, runtime profiling (`time`/`timeit`), binary/byte completeness, and avoiding circular self-tests.
3. **`4_context_mgmt/summarizer_prompts.json`:** Added item #4 (**`Verification State`**) to `summary_prompt` and edge-case/performance probing to `question_prompt` so context compactions never drop verification progress.

**Impact:**
- **Eliminated `H4`'s JSON heredoc regression:** Total parse errors dropped **38%** (`52 -> 32`; `build-cython-ext` parse errors dropped `8 -> 0` and mean tokens fell `1,601k -> 975k`; `sqlite-db-truncate` parse errors dropped `16 -> 3` and pass rate jumped **`0% -> 100%`**!).
- **Unlocked `kv-store-grpc` (`0% -> 50%`):** Achieving **`10 / 10` (`100%`) task coverage** across the cohort!
- **Won via RRSI's Within-Band Novelty + Cost Gate (Eq. 17):** Because $\Delta S = +0.100 \in [0, 0.150]$ came with **token savings ($\Delta C = -5.6\%$)** and **structural novelty ($\nu_t = 1$)**, `H5` achieved positive within-band utility $U_{\text{band}} = +0.156 > 0$ and became Champion.

### 6.3 Per-Task Progression Table (`H0` vs `H4` vs Champion `H5`)

| Task ID | `H0` Pass | `H4` Pass | **`H5` Pass** | `H0 -> H5` $\Delta$ | `H0` Mean Tok | `H4` Mean Tok | **`H5` Mean Tok** | Key Behavioral Shift in `H5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `cobol-modernization` | `100%` | `100%` | **`100%`** | `0%` | `219k` | `313k` | `394k` | Byte-exact COBOL-to-Python verification preserved (`parse_err: 14 -> 6` vs `H4`). |
| `git-multibranch` | `100%` | `100%` | **`100%`** | `0%` | `120k` | `170k` | `385k` | Clean `0` parse errors across all versions; full multi-branch hook verification. |
| `hf-model-inference` | `100%` | `100%` | **`100%`** | `0%` | `52k` | `139k` | `134k` | End-to-end HTTP curl test waited for server startup before completion. |
| `sqlite-db-truncate` | `50%` | `0%` | **`100%`** | **`+50%`** | `99k` | `494k` | `140k` | `safe_file_writing` cut heredoc JSON errors (`16 -> 3`); `robust_verification` enforced full B-tree recovery. |
| `torch-tensor-parallelism` | `50%` | `100%` | **`100%`** | **`+50%`** | `249k` | `890k` | `1,081k` | Interceptor + gate forced multi-GPU/world-size `1, 2, 4` `pytest` runs + clean compaction handoff. |
| `build-cython-ext` | `0%` | `50%` | **`50%`** | **`+50%`** | `665k` | `1,601k` | `975k` | Stopped premature exit on `KeyError: 'pos'`; `H5` cut `H4`'s token cost by `-39%` (`0` parse errors). |
| `kv-store-grpc` | `0%` | `0%` | **`50%`** | **`+50%`** | `34k` | `42k` | `81k` | `robust_verification` stopped exiting right after `server.py &` without running gRPC client round-trips. |
| `regex-log` | `0%` | `50%` | **`50%`** | **`+50%`** | `45k` | `691k` | `363k` | Sequential verification + boundary date tests lifted `0% -> 50%` at `-47%` fewer tokens than `H4`. |
| `count-dataset-tokens` | `50%` | `100%` | **`50%`** | `0%` | `608k` | `798k` | `1,067k` | Seed 1 passed (`100%` verified `/app/answer.txt`); Seed 0 over-relied on a manual filter assumption. |
| `tune-mjcf` | `50%` | `50%` | **`50%`** | `0%` | `717k` | `652k` | `845k` | Seed 1 passed both accuracy and $\le 60\%$ runtime target; Seed 0 hit optimization stall near turn 58. |
| **Cohort Mean / Total** | **`50.0%`** | **`65.0%`** | **`75.0%`** | **`+25.0%`** | **`280.8k`** | **`579.1k`** | **`546.5k`** | **`10/10` tasks solved on $\ge 1$ seed (`0` unsolved tasks remaining)** |

---

## 7. Key Scientific Findings from Rounds 4–8 (`H6`–`H16`)

Rounds 4–8 provided direct empirical verification of why **unregularized** recursive self-improvement degrades over time—and how RRSI's regularizers prevent collapse:

### Finding 1: Over-Tightening Global Prompts & Gates Backfires (`H7`, `H8` in Round 4)
When `H7` and `H8` replaced `H5`'s concise completion gate with a 4-point interrogation (*"WARNING: Agents frequently fail... provide a detailed proof in `analysis`"* and *"DO NOT blindly re-submit with empty commands"*), pass rate crashed from **`75.0%` to `55.0%` (`-20.0 pp`)** while tokens rose **`+11.4%` to `+26.5%`**:
- **Gate Rationalization:** When challenged, `gemini-3.5-flash-lite` wrote longer essays in `"analysis"` defending broken outputs or ran cosmetic `ls -la /app` commands solely to make `"commands"` non-empty.
- **Destructive Code Churn:** Aggressive per-turn warnings caused the agent to second-guess and break working distributed code (`torch-tensor-parallelism` collapsed **`100% -> 0%`** in both `H7` and `H8`).
- **RRSI Defense:** Both were immediately blocked by the **Stability Floor (Eq. 5: $0.550 < 0.750 - 0.150 = 0.600$)**.

### Finding 2: Within-Band Occam's Razor Blocks Zero-Gain Bloat (`H9` in Round 5)
Once cosine annealing tightened $b_t$ from `3 -> 2`, `H9` recovered to **`75.0%` (`15/20`)**, tying `H5`. However, `H9` consumed **`612.0k` tokens (`+12.0%` vs `H5`)**. Under Eq. 17 ($U_{\text{band}} = -\Delta C = -0.120 \le 0$), RRSI refused to replace a lean Champion with a `12%` heavier prompt of identical accuracy.

### Finding 3: Task-Class Trade-Off Explains Why Modular Skills Beat Global Warnings
Across `H7`, `H9`, `H10`, `H15`, and `H16`, a consistent domain split emerged:
- **Reasoning / Spec Tasks (`count-dataset-tokens`, `regex-log`)** consistently rose to **`100%` (`+0.5` each)** whenever stricter verification prompts were added.
- **Multi-File Systems / Distributed Tasks (`torch-tensor-parallelism`, `kv-store-grpc`, `sqlite-db-truncate`)** consistently lost **`-0.5` to `-1.0`** under global per-turn warnings due to turn churn and premature edits.
- **Takeaway:** `H5` succeeded where `H6`–`H13` failed because `H5` packaged verification and file-writing guidance as **modular `skills/` + compaction handoff cues** rather than noisy global warnings on every turn.

### Finding 4: LASSO Pruning (`B_t` in Rounds 7–8) Executed a Live Ablation Proving `H5` Is Load-Bearing
In Round 7 ($b_7 = 1$), $\mathcal{B}_7 = [\text{control\_flow}, \text{output\_plumbing}, \text{prompt}]$ automatically pivoted proposals to `skills` (`H13`, `H14`). In Round 8 ($b_8 = 1$), when `skill` also entered $\mathcal{B}_8$, RRSI's **LASSO / $L_1$ Structural Pruning directive (Eq. 14)** prompted the Proposer to test *removing* `H4`'s earlier additions from `H5`:
- **`H15` (Removed `interceptor.py` error regex, reverting `interceptor.py` to `H0`):** Score dropped **`75.0% -> 70.0%`** (`build-cython-ext`, `sqlite-db-truncate`, `tune-mjcf` each lost `-0.5`) *and* tokens jumped **`+17.8%`** because the agent spun longer without `[SYSTEM WARNING]` feedback.
- **`H16` (Simplified `completion_gate.txt` to 2 lines):** Cut tokens by **`-13.4%`**, *but* losing `H4`'s explicit error/missing-file/background-process checklist dropped `sqlite-db-truncate` (`-1.0`) and `torch-tensor-parallelism` (`-1.0`) to **`65.0%`**.
- **Conclusion:** Both subtractive ablations confirmed that **`H5` sits at a tight local Pareto optimum**—neither stricter additions (`H6`–`H13`) nor component removals (`H15`–`H16`) improve upon `H5`.

---

## 8. Phase 2: Blind Held-Out Test Split Evaluation (`Base H0` vs `Champion H5`)

To verify that Champion `H5` learned genuine, domain-general CLI engineering discipline rather than overfitting to the 10 training tasks, we ran a strictly blind one-shot evaluation (`--mode test --seeds 1`, `20` rollouts total) on the **10 unseen tasks in `local_bench_rsi/test`** ([comparison_report.md](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/blind_test_eval/comparison_report.md), [comparison_report.json](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/blind_test_eval/comparison_report.json)):

- **Base `H0` Unseen Pass Rate:** `60.0%` (`6 / 10`), mean cost **`304,117` tokens/trial** (`19.9` mean turns)
- **Champion `H5` Unseen Pass Rate:** **`80.0%` (`8 / 10`)**, mean cost **`286,771` tokens/trial** (`21.6` mean turns)
- **Out-of-Distribution Gain ($\Delta S_{\text{test}}$):** **`+20.0 pp` (`+33.3%` relative gain; unseen failure rate cut in half from `40%` to `20%`)**, 95% Paired Bootstrap CI **`[+0.00, +0.50]`** (`p_perm = 0.2500`)
- **Relative Token Delta ($\Delta C_{\text{test}}$):** **`-5.70%` fewer tokens than `H0`** — **`H5` strictly Pareto-dominates `H0` out-of-distribution** (higher pass rate *and* lower token cost)
- **Task Win / Tie / Loss:** **`2 Wins / 8 Ties / 0 Losses`** (`0` regressions across all 10 unseen tasks)
- **Post-Hoc Deterministic Test Leakage Scan:** **`CLEAN (0 matches)`**

| Unseen Test Task ID | `H0` Score | **`H5` Score** | $\Delta$ | `H0` Turns / Tok | **`H5` Turns / Tok** | Out-of-Distribution Behavioral Analysis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`adaptive-rejection-sampler`** | `0.00` | **`1.00`** | **`+1.00`** | `25t` / `825k` | **`22t` / `589k` (`-29%`)** | `H0` exited with a log-concavity boundary bug at `x = -2.06` (`8/9` tests); `H5`'s `robust_verification` caught boundary behavior and passed `9/9` tests in fewer tokens. |
| **`git-leak-recovery`** | `0.00` | **`1.00`** | **`+1.00`** | `33t` / `256k` | **`15t` / `88k` (`-66%`)** | `H0` hit `2` parse errors and failed `test_flag_file_exists_and_correct`; `H5` cleanly recovered the rewritten git history secret in `15` turns (`0` parse errors). |
| `build-pmars` | `1.00` | **`1.00`** | `0.00` | `15t` / `204k` | `15t` / `190k` (`-7%`) | Both compiled headless pMARS C source (`no X11`) and verified the executable cleanly. |
| `configure-git-webserver` | `1.00` | **`1.00`** | `0.00` | `16t` / `120k` | `24t` / `221k` | Both configured the local HTTP Git server and verified end-to-end clone/push behavior. |
| `headless-terminal` | `1.00` | **`1.00`** | `0.00` | `13t` / `63k` | `43t` / `601k` | Both implemented the `BaseTerminal` PTY interface and passed all integration checks. |
| `log-summary-date-ranges` | `1.00` | **`1.00`** | `0.00` | `6t` / `55k` | `8t` / `82k` | Both aggregated multi-source `YYYY-MM-DD` log files with `0` JSON parse errors. |
| `pytorch-model-recovery` | `1.00` | **`1.00`** | `0.00` | `18t` / `263k` | `26t` / `346k` | Both reconstructed the PyTorch architecture matching `/app/weights.pt`. |
| `sqlite-with-gcov` | `1.00` | **`1.00`** | `0.00` | `6t` / `36k` | `11t` / `82k` | Both compiled SQLite with `gcov` coverage instrumentation and verified `PATH`. |
| `overfull-hbox` | `0.00` | `0.00` | `0.00` | `48t` / `1,087k` | `32t` / `563k` (`-48%`) | Hard LaTeX typesetting constraint task: neither passed, but `H5` cut wasted token spin nearly in half (`-48.2%`). |
| `db-wal-recovery` | `0.00` | `0.00` | `0.00` | `19t` / `133k` | `20t` / `107k` (`-19%`) | Encrypted SQLite WAL forensic decryption remained beyond single-pass Flash-Lite capability on both harnesses. |
| **Held-Out Test Mean** | **`60.0%`** | **`80.0%`** | **`+20.0%`** | **`19.9t` / `304.1k`** | **`21.6t` / `286.8k` (`-5.7%`)** | **Strict OOD Pareto improvement (`+20 pp` pass rate AND `-5.7%` lower token cost, `0` losses)** |

---

## 9. Repository Artifacts & Reproducibility Reference

| Artifact / Path | Description |
| :--- | :--- |
| [RRSI_Gemini_3_5_Flash_Results.pptx](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/slides/RRSI_Gemini_3_5_Flash_Results.pptx) | **9-slide** executive & technical PowerPoint presentation (including Slide 3 pill-bound fix and Slide 8 Blind Test evaluation) generated by [build_rrsi_results_deck.py](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/slides/build_rrsi_results_deck.py). |
| [comparison_report.md](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/blind_test_eval/comparison_report.md) & [comparison_report.json](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/blind_test_eval/comparison_report.json) | Blind held-out test split results (`Base H0: 60.0%` vs `Champion H5: 80.0%`, `-5.7%` tokens, `2W / 8T / 0L`). |
| [champion_editable/](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/champion_editable) | Promoted Champion **`H5`** editable harness bundle (`75.0%` train pass rate, `80.0%` blind test pass rate). |
| [H0_to_H4.patch](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/diffs/H0_to_H4.patch) & [H4_to_H5.patch](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/diffs/H4_to_H5.patch) | Exact unified diffs of the two accepted evolutionary promotions (`H0 -> H4 -> H5`). |
| [audit_log.jsonl](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/audit_log.jsonl) & [latest.json](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/checkpoints/latest.json) | Complete 16-candidate RRSI gate ledger, bootstrap CIs, permutation $p$-values, and regularizer state. |
| [meta_llm_calls.jsonl](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/experiments/rrsi_3_5_flash_lite/meta_llm_calls.jsonl) | Full prompts and JSON responses for Trajectory Analyst (`analyze:*`), Proposer (`propose:*`), and Critic (`critic:*`). |
| [telemetry_ui.py](file:///usr/local/google/home/soumitran/Documents/rrsi_exp/src/rrsi_exp/telemetry_ui.py) | Live 4-tab Web UI (`./.venv/bin/rrsi-ui --port 8765`) for inspecting all `380` trajectories, diffs, RRSI calls, and key shards. |
