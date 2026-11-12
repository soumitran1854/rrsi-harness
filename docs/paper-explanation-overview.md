# RRSI Presentation Guide, Paper Overview & Experimental Strategy (`Step 1`)

This document is your **Step 1 master guide** for understanding the **RRSI** paper, contrasting our **Recursive Harness Improvement** workflow against teammates' **Test-Time Recursive Thinking (TRT) / Subagent Swarms**, answering the critical **"Doesn't evolving on failure logs bias the harness?"** question, and mapping out all **15 presentation pointers** required by your team.

---

## Part 1 — Direct Answer to Your Crucial Question ("The Bias Trap" & How We Fairly Beat Baseline)

Before diving into the 15 presentation slides, let's address the exact strategic question you raised—because **your intuition is 100% right, and it is actually the central thesis of the RRSI paper**:

> **Your Question:** *"The team expects that given an LLM model and a harness, our RSI workflow should achieve a better score than the baseline run of the task... Because as per our workflow, if we run the task once using our pipeline then our harness will already become biased after improving from the initial failure logs, so testing it again on that same task won't make sense—what do you say?"*

### 1.1 Why Your Intuition Is Spot-On
If you take a set of tasks $X$, run `Baseline (Model + H0)` on $X$, feed $X$'s failure logs and unit-test verdicts into the optimizer to produce an updated harness $H^\star$, and then **report your final score on those exact same tasks $X$**, two bad things happen:
1. **Methodological Bias (Data / Feedback Leakage):** You used ground-truth failure information from $X$ to change the system and then re-tested on $X$. That is equivalent to reporting **training accuracy** in machine learning while your teammates (running TRT / subagent swarms) are reporting **zero-shot test accuracy**.
2. **Adaptive Overfitting ("Buying the Evolve Split"):** In Figure 1(a) of the RRSI paper, the authors show that prior harness-evolution methods (`TTHE`, `AHE`, `HarnessX`) boost scores on the tasks they evolve on (`+1.7` to `+3.6` points), **but drop below the original baseline (`-1.7` points!) as soon as they are tested on unseen tasks** because they memorized task quirks and bloated the prompt (`8,500+` words!).

### 1.2 How We Prove Fair, Zero-Bias Improvement Over Baseline (Our Evaluation Protocol)

To make an **apples-to-apples, 100% leak-free comparison** where nobody can claim bias—and where our workflow genuinely beats `Baseline (Model + H0)` on tasks it has **never seen**—we separate tasks into **two strictly disjoint sets** before running anything:

```text
=====================================================================================
             STRICT ZERO-LEAKAGE EVALUATION PROTOCOL FOR OUR TEAM DEMO
=====================================================================================

  Full Task Pool (e.g., 20-30 Real Terminal-Bench 2 / Harbor CLI Coding Tasks)
         |
         +---------------------------+-------------------------------+
         |                           |                               |
         v                           |                               v
  [Set A: D_evolve (e.g. 10-12)]     |                [Set B: D_test (e.g. 12-18)]
  "Training / Evolution Split"       |                "BLIND HELD-OUT TEST SPLIT"
         |                           |                (Locked away during evolution!)
         v                           |                               |
  Run RRSI Evolution (4-6 rounds):   |                               |
  - Run H_t, inspect failure logs    |                               |
  - Propose bounded edits (Argon)    |                               |
  - Screen for task leakage (Pro)    |                               |
  - Accept only statistically solid, |                               |
    token-efficient mechanisms       |                               |
         |                           |                               |
         v                           |                               |
  Produces Frozen Champion H* -------+-----------------------------> |
                                                                     v
                                     +----------------------------------------------+
                                     |   HEAD-TO-HEAD BLIND TEST ON UNSEEN D_test   |
                                     |                                              |
                                     |  Arm 1 (Baseline): Frozen Model + Base H_0   |
                                     |  Arm 2 (Ours)    : Frozen Model + Evolved H* |
                                     |                                              |
                                     |  * Zero updates on D_test!                   |
                                     |  * Zero access to D_test failure logs!       |
                                     |  * Single-agent 1x pass on every test task!  |
                                     +----------------------------------------------+
```

> **Bonus Option (2-Fold Cross-Evolution if our task set is small, e.g., 16–20 tasks):**
> If we want blind test scores across **all 20 tasks** rather than just half of them:
> 1. Evolve $H_A^\star$ on **Fold A (10 tasks)** $\to$ test $H_A^\star$ **blind** on **Fold B (10 tasks)**.
> 2. Evolve $H_B^\star$ on **Fold B (10 tasks)** $\to$ test $H_B^\star$ **blind** on **Fold A (10 tasks)**.
> Every single one of the 20 tasks is evaluated **100% blind** with zero feedback leakage, doubling our statistical power!

### 1.3 Why Does Evolving on `Set A` Make the Frozen Model Beat Baseline on Unseen `Set B`?
This is the **most important slide in your presentation** ("Why do we get real performance gains without touching model weights or running a test-time subagent swarm?").

When `Gemini Flash` + base `Terminus-2` ($H_0$) fails CLI coding tasks on `Set A`, **most failures are NOT because the LLM lacks intelligence**—they are **systemic harness failures** that happen across *every* CLI task:

| Systemic Failure Mode in Base `Terminus-2` ($H_0$) | What RRSI Evolves on `Set A` ($\mathcal{D}_{\text{evolve}}$) | Why It Boosts Score on Unseen `Set B` ($\mathcal{D}_{\text{test}}$) |
|---|---|---|
| **1. Premature "Task Complete" Hallucination** | Upgrades `completion_gate_prompt` (`control_flow`): forces the agent to run an explicit shell verification check (`ls -la`, exit code `$?`, run existing tests, check file non-emptiness) before exiting. | Every unseen task in `Set B` also requires verified deliverables; catching premature exit rescues tasks the model *almost* solved! *(In RRSI Table 8 `Coding R0-A`, this single mechanism gained **+3.93 points** across 89 tasks!)* |
| **2. Interactive / Background Command Hangs** | Adds non-blocking polling & `C-c` recovery rules into `system_prompt_template` / `skills` (`prompt` / `skill`). | Unseen tasks that start servers, compilers, or long scripts no longer hang the `tmux` session or burn all 30 turns waiting. |
| **3. Terminal Output Flood ("Context Rot")** | Evolves `observation_interceptor_code` (`output_plumbing`) to strip progress bars and keep head+tail of huge logs/tracebacks. | Keeps the model's attention sharp and saves thousands of wasted input tokens on unseen noisy tasks. |
| **4. Unstructured Debugging & Lost State** | Evolves reusable `SKILL.md` playbooks (`reproduce -> isolate -> minimal fix -> verify`) and sharper `summarization_prompt` (`context_mgmt`). | Gives a fast, cheap model (`Flash`) the disciplined engineering workflow of a senior developer on every new repository. |

**Real Numbers from the Paper Backing This Up (`Table 3`, p. 9):**
* With frozen **`Gemini 3.5 Flash`** on `Terminus-2`:
  * **Evolve Split (`Terminal-Bench 2.1`, 89 tasks):** `64.6% -> 78.7%` (**`+14.1` points!**)
  * **Completely Unseen OOD Benchmark (`SWE-bench Verified`, 500 GitHub issues, different task format & verifier):** `76.8% -> 79.0%` (**`+2.2` points zero-shot!**)
* **Cross-Model Transfer (`Table 4`, p. 10):** Taking that *exact same* harness evolved under `Gemini 3.5 Flash` and plugging in a tiny unseen model (**`Gemini 3.1 Flash Lite`**) boosted accuracy from `11.2% -> 14.6%` (**`+30.4%` relative improvement**)!

---

## Part 2 — Complete Paper Overview & All 15 Presentation Pointers Mapped Out

Below is the structured blueprint for all **15 items** your team requested, so you have both the deep conceptual understanding now (`Step 1`) and the exact template we will populate with our live Cloudtop numbers (`Steps 2–4`).

---

### 1. Name of RSI Implementation
* **Recommended Presentation Title:**
  **`RRSI: Regularized Recursive Harness Improvement`** *(or "Compile-Time Agent RSI via Regularized Harness Evolution")*
* **Why this name works well:** Calling it **"Regularized Recursive Harness Improvement (RRSI)"** immediately distinguishes your project along *two* axes:
  1. **"Harness Improvement"** contrasts with teammates doing fixed-harness **Test-Time Recursive Thinking (TRT)**.
  2. **"Regularized"** highlights the core scientific insight: naive harness self-improvement overfits and bloats prompts, whereas *regularized* evolution learns compact, generalizable agent mechanisms.

---

### 2. Date of Paper
* **Initial Preprint (`arXiv:2609.24972v1`):** Late September 2026.
* **Published Paper Version (`arXiv:2609.24972v3`):** **October 4, 2026** *(Google Cloud AI Research release date stamp: `2026-10-06`)*.
* *(Optional companion mention)* **Direct Open-World Sequel (`Harness²`, `arXiv:2610.14224`):** **October 2026**, by the same Google Cloud AI Research team.

---

### 3. Link to Paper & Official Code
* **Paper (arXiv Abstract & PDF):** https://arxiv.org/abs/2609.24972 | https://arxiv.org/pdf/2609.24972
* **Authors' Reference Code & Trajectories:** https://github.com/google-research/rrsi | https://regularized-rsi.com
* **Related Follow-up (`Harness²`):** https://arxiv.org/pdf/2610.14224 | https://github.com/google-research/harness2

---

### 4. Executive Summary of the Paper (In Plain English)
* **The Premise:** Modern LLM agents are composite systems $A = (\pi, H)$, combining a **frozen LLM backbone $\pi$** (behind an API) with an **editable harness $H$**—the system prompts, control flow, completion guardrails, tool/output plumbing, context compaction, memory, and `SKILL.md` files around the model. Much of an agent's real-world capability comes from $H$, not just model weights.
* **The Problem with Naive Harness RSI:** Recent methods automate harness engineering by having a meta-LLM inspect failed task trajectories on an evolve set $\mathcal{D}_{\text{evolve}}$ and iteratively rewrite $H$. However, reusing a finite evolve set across 20+ rounds creates severe **adaptive overfitting** through three failure modes:
  1. *Benchmark-specific fitting:* Encoding task hints or scorer/rubric formatting quirks instead of real problem-solving logic.
  2. *Noise chasing:* Promoting lucky random seed fluctuations on stochastic LLM runs as permanent edits.
  3. *Complexity accumulation (prompt/token bloat):* Piling on thousands of words of defensive rules that never get removed, inflating token cost by `2x–2.5x` and hurting out-of-distribution performance.
* **The RRSI Solution:** RRSI keeps the entire harness editable across 9 component types (`prompt`, `control_flow`, `config`, `output_plumbing`, `context_mgmt`, `client_tool`, `skill`, `memory`, `subagent`) while regularizing **both** sides of the evolution loop using ideas analogous to $L_0$, $L_1$ (Lasso), and $L_2$ (Ridge) regularization:
  * **Proposal-Side Regularization (Controls Search Capacity):**
    1. *$L_0$-Style Cosine-Annealed Edit Budget ($b_t$):* Caps how many atomic edits a candidate can bundle per round, shrinking from $b_{\max}=4$ (broad early discovery) down to $b_{\min}=1$ (clean single-edit attribution in late rounds).
    2. *Evidence-Aware Credit Assignment ($\mathcal{L}_t$):* Feeds the full history of accepted *and* rejected edits ($\Delta S, \Delta C$, hypotheses, diffs) to the Proposer so it stops repeating falsified ideas.
    3. *Stall-Triggered Structured Exploration ($\mathcal{E}_t$):* When evolve score stalls within noise $\delta$ for $w=3$ rounds, reserves $m_{\text{draft}}=1$ candidate slot for untouched structural components (e.g., `skill` or `output_plumbing` instead of endlessly rewriting prompts).
  * **Selection-Side Regularization (Controls What Becomes Permanent State):**
    4. *Pre-Evaluation Leakage Critic:* Reads the actual code/prompt diff *before* running rollouts and rejects any task-name, filename, or benchmark-specific hardcoding.
    5. *Empirical Noise-Adjusted Stability Floor ($\hat{S}(H') \ge S^\star - \delta$):* Calibrates stochastic run-to-run variance $\delta$ from repeated $H_0$ trials and blocks cumulative downhill drift.
    6. *Ridge/$L_2$-Style Cost Gate ($\Delta C \le \beta_0 + \beta_1 \Delta S$):* Requires any increase in policy token consumption $\Delta C$ to be paid for by real, above-noise accuracy gain $\Delta S$.
    7. *Lasso/$L_1$-Style Structural Pruning ($\mathcal{B}_t$):* Tracks a rolling window ($n_{\text{prune}}=4$ rounds) and flags any component with recent gain $\le 0$ for deletion/reversion.
* **Bottom-Line Result:** Across **8 benchmarks in 3 domains**, RRSI achieves up to **+6.0 points** (`Opus 4.8`) and **+14.1 points** (`Gemini 3.5 Flash`) on the evolve split, improves **every single held-out & OOD benchmark** (up to **+4.7 points OOD**, outperforming prior harness-evolution methods by up to **+12.5% relative**), and cuts policy token cost by **~30%–36%** compared to unregularized evolution.

---

### 5. Step-by-Step Overview of Our Implementation (`rrsi_exp` Workflow)
*(How to explain your codebase to the team in 2 minutes—architectural level, not line-by-line)*

We built a contract-decoupled, Docker-isolated Python system (`rrsi_exp`, `v0.6.0`) separating **open-source `Terminus-2`** (`harnesses/terminus2_base/`) from a **harness-agnostic RRSI optimization engine** (`src/rrsi_exp/`):

```text
+-----------------------------------------------------------------------------------+
|                     OUR `rrsi_exp` IMPLEMENTATION WORKFLOW                        |
+-----------------------------------------------------------------------------------+
|  Tiered Frozen Models (`SequentialReserveKeyPool`: sticky rotation + failover):   |
|   - Rollout Policy (pi)     : `gemini-3.1-flash-lite` (or `--flash-model` choice) |
|   - Analyst & Critic        : `gemini-3.1-pro-preview` (F_t + leakage screening)  |
|   - Meta-Proposer           : `gemini-4-argon`        (failure diagnosis & edits) |
+-----------------------------------------------------------------------------------+
                                        |
  [Step 0: 2k-Seed Pilot (`--mode pilot`) & Independent Base H_0 (`--mode train`)]
   - Start from unmodified open-source `Terminus-2` (`H_0`) behind `AgentHarness`.
   - Expose 5 validated physical editable folders:
       1. `1_prompt/system_prompt.txt`           (`prompt`)
       2. `2_control_flow/completion_gate.txt`   (`control_flow`)
       3. `3_output_plumbing/interceptor.py`     (`output_plumbing`, AST-sandboxed)
       4. `4_context_mgmt/summarizer_prompts.json` (`context_mgmt`, 3-step QA)
       5. `5_skills/<name>/SKILL.md`             (`skill`, modular CLI playbooks)
   - Run 2k-seed (`>=4` seeds) `pilot` on `train/` -> calibrate 90th-pct null delta
     (floor `2/N_trials`) and verify 20-60% H0 pass rate + >=3 mixed-variance tasks.
   - Evaluate independent training `H_0` across `local_bench_rsi/train/` (k=2 seeds).
                                        |
                                        v
  [Step 1: Post-Rollout Verification & Cached Trajectory Analyst (`F_t`)]
   - Run `harness.solve()` inside Docker (`workspace/` only, never `tests/`).
   - After exit, stage `tests/verify.sh`, record pass/fail {0.0, 1.0} + failure logs.
   - `pro` Trajectory Analyst digests `first 2 + last 6` turns across all train trials
     to synthesize per-task & systemic failure modes `F_t` (cached per incumbent).
                                        |
                                        v
  [Step 2: Regularized Candidate Proposal (`gemini-4-argon`)]
   - Compute cosine edit budget b_t (anneals 4 -> 1), stall flag sigma_t, and
     unproductive pruning targets B_t from clean rollout ledger L_t (+ older summary).
   - Generate m=2 candidate `editable/` states; enforce at most b_t changed loci.
                                        |
                                        v
  [Step 3: Pre-Rollout No-Op, Integrity, & Evolve-Only Leakage Critic (`pro`)]
   - Block empty diffs (`rejected_noop`), validate AST/placeholders, and run boundary
     regex + `pro` diff review against `D_evolve` BEFORE spending rollout tokens.
                                        |
                                        v
  [Step 4: RRSI Cohort-Scaled Noise-Band & Cost-Aware Selection Gate (Algorithm 2)]
   - Drop infra-error pairs (abort if >20% infra); compute Delta C over total_tokens.
   - Check stability floor (S_hat >= S* - delta) and either Above-Band Ridge Cost
     Gate (delta_C <= 0.10 + (0.25 * N_trials) * delta_S) or Within-Band Non-Degrading
     Novelty/Cost Gate (0 <= delta_S <= delta and -w_c*delta_C + w_n*nu_t > 0).
   - Promote winning state -> `champion_editable/`; save round checkpoint & diffs.
                                        |
                                        v
  [Step 5: Zero-Shot Blind Evaluation on Held-Out `local_bench_rsi/test/`]
   - Lock `champion_editable/` and compare archived `Base H_0` vs `Champion H*`!
```

---

### 6. What Makes RRSI Different from Teammates' Test-Time Recursive Thinking (TRT) Workflows?

Your teammates are largely exploring **Test-Time Recursive Thinking (TRT)**—keeping the model $\pi$ and harness $H$ fixed, and using orchestration at test time to spawn **fresh-context subagents / verification swarms** so a clean-context reviewer catches mistakes without context contamination.

Here is the crystal-clear distinction to present to the team:

| Dimension | Teammates: Test-Time Recursive Thinking (TRT / Subagent Swarm) | Ours: Regularized Recursive Harness Improvement (RRSI) |
|---|---|---|
| **Core Equation** | $A = (\pi_{\text{fixed}}, H_{\text{fixed}}) + \text{N}\times \text{Test-Time Compute}$ | $A_0 = (\pi_{\text{fixed}}, H_0) \xrightarrow{\text{RRSI}} A^\star = (\pi_{\text{fixed}}, H^\star)$ |
| **Where Intelligence Is Added** | **Ephemeral per-task thinking:** Spends extra subagent turns *during* Task $i$ to re-verify Task $i$'s output in a clean context window. | **Persistent structural upgrades:** Rewrites the harness's prompts, verification gate, output plumbing, context summarizer, and `SKILL.md` library. |
| **Cross-Task Memory ("Does Task 100 learn from Task 1?")** | **Zero (Amnesic).** If the base harness has a blind spot on Task 1, it makes the *exact same mistake* on Task 100 and pays the full subagent swarm tax again every single time. | **Compounding.** Failure modes diagnosed on $\mathcal{D}_{\text{evolve}}$ become permanent guardrails/skills in $H^\star$; Task 100 gets the fix on Turn 1 automatically. |
| **Inference Latency & Token Cost in Production** | **High ongoing tax ($2\times\text{–}6\times$ tokens & latency on every task)** due to spawning multiple solver/verifier subagents per run. | **Amortized (~$1\times\text{–}1.3\times$ single-agent cost at test time).** Evolution compute is paid *once* upfront, then $H^\star$ runs lightweight and fast forever. |
| **Context Contamination Handling** | Spawns a fresh subagent with clean context to re-verify deliverables. | Fixes contamination *inside* the harness via **Observation Interceptors** (filtering noisy stdout before it enters context) + **Structured Context Compaction** + **Pre-Completion Verification Gates**. |
| **Main Risk** | Diminishing returns if the base harness lacks the right tools/plumbing, plus high token cost per task. | **Adaptive Overfitting** to the evolution tasks—which is the *exact* problem RRSI's 7 regularizers solve! |

> **Punchline for the Team:**
> *"TRT and RRSI are **orthogonal, not competing**: TRT scales **test-time compute per task** (like hiring 3 code reviewers for every PR), whereas RRSI is **compile-time system evolution** (like upgrading your repo's linter, test runner, and engineering playbook once so every future PR succeeds faster and cheaper). In fact, RRSI can **discover and regularize** TRT-style verification gates automatically!"*

---

### 7. Pros of RRSI
1. **Works Strictly with Frozen API Models:** Zero weight access, zero RL/fine-tuning GPU clusters needed.
2. **Amortized Deployment Cost (30%+ Lighter Than Unregularized Evolution):** Once $H^\star$ is evolved, every future unseen task benefits without paying a heavy multi-agent swarm tax on every query.
3. **True Out-of-Distribution & Cross-Model Generalization:** Because of leakage screening, annealed $L_0$ sparsity, noise-band floors, and Lasso pruning, improvements transfer across **unseen benchmarks** (`Terminal-Bench 2.1 -> SWE-bench Verified`) and even **unseen smaller models** (`Gemini 3.5 Flash -> Gemini 3.1 Flash Lite`, `+30.4%` relative gain).
4. **100% Auditable, Human-Readable Diffs:** Unlike opaque neural weights or ephemeral swarm chats, every improvement in $H^\star$ is a clean text/Python diff (`candidate_diff.patch`) that engineers can read, version-control in Git, or cherry-pick.
5. **Immune to Silent Regression:** The noise-adjusted floor $\hat{S}(H') \ge S^\star - \delta$ and Ridge cost rule prevent prompt bloat and downhill drift across rounds.

---

### 8. Cons / Limitations of RRSI
1. **Upfront Evolution Compute Cost:** Running $T=5\text{–}20$ rounds with $m=2$ candidates and $k=2$ seeds across an evolve set requires hundreds of sandboxed rollouts upfront before deployment.
2. **Requires a Ground-Truth Verifier / Reward Signal on $\mathcal{D}_{\text{evolve}}$:** During the offline evolution phase, RRSI needs unit tests (`tests/test.sh`), a deterministic simulator, or a rubric judge to measure $\Delta S$. *(Solving unverified open-world tasks online requires extending RRSI with `Harness²`'s contrastive Propose–Probe–Compose.)*
3. **Static at Deployment Time:** Once frozen as $H^\star$, pure RRSI does not mutate mid-task if it encounters a completely alien tool API at test time.
4. **Bounded by Base Policy Ceiling:** While a better harness dramatically unlocks latent model capability (`+14.1` points on `Gemini 3.5 Flash`), it cannot invent raw mathematical or domain knowledge that the frozen model $\pi$ fundamentally lacks.
5. **Requires Calibration of $\delta$:** The empirical noise band $\delta$ must be measured via repeated $H_0$ runs on the target evolve cohort; if $\delta$ is set too small on a tiny task set, the gate can chase noise, and if set too large, it becomes overly conservative.

---

### 9. Domains Where RRSI Is Best Suited
1. **CLI Software Engineering, DevOps & Automated Bug Fixing (`Terminal-Bench`, `SWE-bench`):** Deterministic unit tests (`pytest`, bash exit codes) provide clean binary rewards, and agents suffer heavily from fixable harness flaws (premature exit, noisy logs, hanging commands).
2. **High-Volume Enterprise & Knowledge-Work Pipelines (`Harvey LAB`, `JobBench`, `GDPval`, `APEX-Agents`):** Legal, financial, and spreadsheet workflows where deliverables share structural invariants (completeness checks, cross-checking numbers against source files, exact output filenames) and where low per-query token cost matters at scale.
3. **Engineering Design & Simulation Optimization (`EngDesign`, `Frontier-Eng`):** CAD, circuit, or systems optimization graded by deterministic physics/testbench simulators.
4. **Cost-Distillation Setups ("Strong Proposer $\to$ Fast Flash Policy"):** Using a frontier reasoning model (`gemini-4-argon`) offline to evolve a hardened harness around a fast, cheap production model (`gemini-3.1-flash-lite` or Flash-tier policy).

---

### 10. List & Analysis of Tasks / Benchmarks Implemented in the RRSI Paper
The RRSI paper evaluates across **8 benchmarks spanning 3 domains** (`3` evolve suites + `6` unseen held-out/OOD suites, totaling **1,600+ tasks**):

| Domain | Benchmark | Role in Paper | Task Count & Nature of Tasks | Grading / Verifier | Paper Result (`Opus 4.8`: $H_0 \to \text{RRSI}$) | Paper Result (`Gemini 3.5 Flash`: $H_0 \to \text{RRSI}$) |
|---|---|---|---|---|---|---|
| **1. Coding** | **Terminal-Bench 2.1** | **Evolve Split** | **89 containerized Linux CLI tasks** (system debugging, compiling, git recovery, data pipelines, server config) using `Terminus-2`. | Exact hidden in-container unit tests (`tests/test.sh`, binary pass/fail). | `74.2% -> 80.2%` (**`+6.0`**, 95% CI `[+4.3, +9.3]`) | `64.6% -> 78.7%` (**`+14.1` pts!**) *(and `11.2% -> 14.6%` on unseen `Flash Lite`)* |
| **1. Coding** | **SWE-bench Verified** | **Unseen OOD Test** | **500 real GitHub issues** paired with repo snapshots requiring bug-fixing patches. Never seen during evolution! | Repository `fail-to-pass` + `pass-to-pass` unit test suites. | `82.0% -> 83.8%` (**`+1.8`**, 95% CI `[+1.1, +4.0]`) | `76.8% -> 79.0%` (**`+2.2` pts OOD**) |
| **2. Agentic Workspace** | **Harvey LAB** | **Evolve (120) + ID Held-Out (40)** | **160 professional legal tasks** across 25 practice areas (Word/Excel/PDF source folders $\to$ exact deliverable files). | Fine-grained per-criterion rubric (~14,000 criterion verdicts via `Gemini-3.5-Flash`). | Evolve: `89.4 -> 90.5` (`+1.1`)<br>ID Held-out: `86.9 -> 89.2` (**`+2.3`**) | — |
| **2. Agentic Workspace** | **JobBench** | **Unseen OOD Test** | Real professional office workflows with withheld reference info requiring grounded web search + code execution for PDF/Office files. | Weighted benchmark rubric (avg of `Gemini-3.5-Flash` & `Opus 4.8`). | `36.0 -> 40.7` (**`+4.7`**, 95% CI `[+2.9, +7.4]`) | — |
| **2. Agentic Workspace** | **GDPval** | **Unseen OOD Test** | **185 economically valuable real-world tasks** compared side-by-side against human-expert deliverables. | 3-model judge panel (`Qwen3.6-35B`, `Sonnet 4.6`, `Gemini-3.1 Pro`) majority vote win-rate vs. human expert. | `48.8% -> 52.3%` (**`+3.5`**, crossing `>50%` human-expert parity!) | — |
| **2. Agentic Workspace** | **APEX-Agents** | **Unseen OOD Test** | **480 sandboxed MCP tasks** across mail, chat, calendar, spreadsheets, PDFs, and code across 3 professional domains. | Strict `pass@1` rubric (`Gemini-3.5-Flash` judge). | `34.2% -> 37.9%` (**`+3.7`**, 95% CI `[+1.4, +7.5]`) | — |
| **3. Engineering Design** | **EngDesign** | **Evolve Split** | **61 license-free engineering design tasks** with explicit physical/design constraints. | Deterministic task-specific simulation / testbench (zero LLM-judge variance). | `50.0% -> 54.9%` (**`+4.9`**, 95% CI `[+1.8, +9.8]`) | — |
| **3. Engineering Design** | **Frontier-Eng** | **Unseen OOD Test** | **47 real-world engineering optimization problems** across 26 domains (38 non-overlapping evaluated). | Deterministic simulator continuous Medal Score (Gold/Silver/Bronze thresholds). | `17.7 -> 22.0` (**`+4.3` Medal pts**, **+24.3% relative!**) | — |

**Key Analytical Insight from the Paper's Qualitative Case Study (`Tables 8 & 9`, pp. 25–27):**
* Why did prior methods (`Meta-Harness`, `TTHE`) fail to transfer while RRSI succeeded? On `Harvey LAB`, `TTHE` accumulated **10 protocol blocks (~8,500 words)** tailored to legal "redline/tracked-changes" documents—dead weight that hurt `JobBench`/`APEX-Agents` (`-1.7` pts). By contrast, RRSI accepted **only 4 compact edits out of 32 candidates**, including 3 general Python standard-library pre-finalize checks (verifying no unexpanded arithmetic shorthand or missing source numbers in written files) that fired cleanly across *all* OOD benchmarks!

---

### 11. Did We Implement It in Jetski?
* **Answer:** **No — intentionally implemented as a standalone Dockerized harness (`rrsi_exp`) rather than inside Jetski.**
* **Clear Reason for the Presentation:**
  * Teammates studying **TRT** can use Jetski's built-in `swarm` / subagent tools directly because TRT keeps the host harness fixed and only orchestrates extra agent turns at runtime.
  * **RRSI**, by contrast, treats **the harness source/configuration itself as the mutable optimization variable** ($H_0 \to H_1 \to \dots \to H_T$). It must programmatically mutate system prompts, completion gates, AST-sandboxed observation interceptors, context summarizers, and `SKILL.md` directories, evaluate multiple candidate harnesses in parallel inside clean tear-down Docker containers, and run hidden post-loop `test.sh` verifiers without host contamination. Building a clean standalone `Terminus-2` harness on Cloudtop gives exact control over every editable component and zero cross-trial state leakage.

---

### 12. Did We Implement It in Cloudtop Local Env Using API Keys?
* **Answer:** **Yes (`/usr/local/google/home/soumitran/Documents/rrsi_exp`, `v0.6.0`).**
* **Current Engineering Status (Ready for Live Experiment Runs):**
  * Contract-decoupled `uv`-managed `.venv` Python package (`rrsi-run` CLI + `rrsi-ui` live inspector) separating `harnesses/terminus2_base/` from `src/rrsi_exp/` with **25/25 passing unit, contract, failover, compaction, & multi-threaded watchdog tests**.
  * Stateless Gemini REST API client (`llm_client.py`) with **`SequentialReserveKeyPool`** (task-sticky rotation + seamless mid-turn failover on `429`/`5xx`/`401`/`403`), cross-thread backoff tracking (`TrialBackoffTracker`), `MAX_TOKENS` token accounting, context-overflow vs. API `400` classification, and `x-goog-api-key` header auth.
  * Isolated Docker sandbox (`sandbox.py`: zero host bind mounts, `docker cp` staging, backoff-aware `threading.Timer` watchdog, `/proc` cleanup before staging post-rollout `/rrsi_tests/verify.sh`, and SHA-256 content-hashed trial caches).
  * `2k`-seed pilot $\delta$ calibration (`--mode pilot`), cached `pro`-tier Trajectory Analyst (`F_t`), step-by-step round control (`--rounds-to-run 1`), live `rrsi-ui` turn streaming, and per-round editable state snapshots (`rounds/round_XX/slot_Y_HZ/editable/` + `champion_editable/`).

---

### 13. Link to Task Files That Were Ran *(To Finalize After Live Runs)*
* Canonical task blueprint & folders in repo:
  * `local_bench_rsi/template_task/` (single canonical RRSI task format: `task.json`, `instruction.md`, optional `workspace/`, optional `Dockerfile`, `tests/verify.sh`).
  * `local_bench_rsi/train/` and `local_bench_rsi/test/` (strictly disjoint evolution vs. blind evaluation splits).
  * `tasks/sample_suite/{train,test}/` (5 canonical CLI tasks used for automated unit & Docker smoke verification).

---

### 14. Special Observations in Task Trajectories *(What We Capture in Live Runs)*
Our codebase (`trajectory.json` + `audit_log.jsonl` + `diff_vs_parent.patch`) automatically logs the exact phenomena that make compelling presentation slides:
1. **Before vs. After Trajectory Comparison on a Held-Out Task:** Showing `H0` exiting prematurely (`reward = 0.0`) vs. `H*`'s evolved `2_control_flow/completion_gate.txt` catching the mistake mid-flight (`premature_completion_attempts = 1`), forcing a self-test command, fixing the bug, and scoring `reward = 1.0`.
2. **Regularization Caught in the Act:** Showing a candidate rejected pre-rollout by the **Leakage Critic** (`overfitting_caught_in_act = True`) or rejected by the **Ridge Cost Gate** for inflating tokens without clearing the noise band $\delta$.
3. **Token Trajectory Efficiency:** Comparing turn count and policy tokens (`H0` vs. `H*`) across tasks.

---

### 15. Further Suggested Improvements *(Strong Future-Work Slide)*
1. **Unifying RRSI + Teammates' TRT ("Compile-Time + Test-Time RSI"):** Add a 6th editable locus (`subagent_verifier_config`) to `terminus2_base` so RRSI learns *when* spawning a fresh-context reverification subagent actually pays for its token cost under Equation 7 ($\Delta C \le \beta_0 + \beta_1 \Delta S$) instead of blindly running a swarm on easy tasks!
2. **Open-World Verifier-Free Continual Mode (`Harness²`, `arXiv:2610.14224`):** Incorporate `Harness²`'s contrastive **Propose–Probe–Compose** loop and persistent `EXPERIENCE.md` **Improvement Library** so the harness can also adapt online when tasks lack `tests/verify.sh` unit tests.
3. **Plugging Additional Harnesses into `AgentHarness`:** Because `src/rrsi_exp/contracts.py` supports all 9 RRSI components, plug in a richer tool-calling harness (`harnesses/<new_harness>/`) via `--harness-dir` without changing `rrsi_exp`.

---

## Part 3 — Live Execution Checklist

1. **Populate Tasks:** Drop converted tasks into `local_bench_rsi/train/` and `local_bench_rsi/test/` following `local_bench_rsi/template_task/` (verify via `./.venv/bin/rrsi-run --mode inspect`).
2. **Configure Standby API Keys:** Add your Gemini keys to `config/api_keys.txt` (`key#1` active primary, `key#2..#7` in standby reserve).
3. **Run `2k`-Seed Pilot Calibration (`4` seeds of `H0` on `train/`):**
   `./.venv/bin/rrsi-run --mode pilot --seeds 2 --output-dir experiments/live_run_01`
   *(Confirm `H0` pass rate is roughly `20–60%` with `>= 3` mixed-variance tasks, and inspect calibrated `delta` in `experiments/live_run_01/pilot_calibration.json`.)*
4. **Run Step-by-Step Training on `local_bench_rsi/train/`:**
   `./.venv/bin/rrsi-run --mode train --iterations 10 --rounds-to-run 1 --seeds 2 --output-dir experiments/live_run_01`
5. **Run Blind Zero-Leakage Evaluation on `local_bench_rsi/test/` (`--seeds 4` recommended for tighter CIs):**
   `./.venv/bin/rrsi-run --mode test --seeds 4 --output-dir experiments/live_run_01`
6. **Update Slide Deck (`slides/`):** Pull exact metrics, win/tie/loss tables, 95% paired bootstrap CIs, `diff_vs_parent.patch` diffs, and trajectory stories from `experiments/live_run_01/` into the presentation.
