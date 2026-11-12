# RRSI Paper Deep Dive: Mathematical & Conceptual Guide (`arXiv:2609.24972`)

**Goal of this doc:** Give you a fast, rigorous, equation-by-equation understanding of **RRSI (*Regularized Recursive Self-Improvement of Agent Harnesses*)**—what problem it solves, every symbol and formula in the algorithm, how the numbers work on a real example, and (at the end) one concise section on how **Harness²** differs from RRSI.

---

## 1. Problem Setup: What Is Being Optimized? (Equations 1–3)

### 1.1 The Agent as $(\pi, H)$
An LLM agent is a pair $A = (\pi, H)$:
* **$\pi$ (Frozen Policy):** The LLM weights behind an API (`tokens in -> tokens out`). **Never modified.**
* **$H$ (Editable Harness):** All code and text around $\pi$, organized into **9 component types** (Eq. 12):
  $$\mathcal{K} = \{\texttt{prompt},\ \texttt{control\_flow},\ \texttt{config},\ \texttt{output\_plumbing},\ \texttt{context\_mgmt},\ \texttt{client\_tool},\ \texttt{skill},\ \texttt{memory},\ \texttt{subagent}\}$$

Given a task $x$ from a dataset $\mathcal{D}$, running $A$ produces an interaction trajectory $\tau \sim A(\cdot \mid x)$, a verifier reward $r(x, \tau) \in [0, 1]$ (e.g., `1` if hidden unit tests pass, `0` otherwise), and a policy-token count $c(\tau)$.

The true performance $S$ and inference cost $C$ of harness $H$ are (**Eq. 1**):
$$S(H; \mathcal{D}) = \mathbb{E}_{x \sim \mathcal{D}}\,\mathbb{E}_{\tau \sim A(\cdot \mid x)}[r(x, \tau)], \qquad C(H; \mathcal{D}) = \mathbb{E}_{x \sim \mathcal{D}}\,\mathbb{E}_{\tau \sim A(\cdot \mid x)}[c(\tau)]$$

In practice, we only have a **finite evolve set $\mathcal{D}_{\text{evolve}}$** (e.g., 89 coding tasks in `Terminal-Bench 2.1`) and run $k$ trials per task ($k=2$), giving noisy empirical estimates (**Eq. 3**):
$$\hat{S}(H) = \frac{1}{k|\mathcal{D}_{\text{evolve}}|} \sum_{x \in \mathcal{D}_{\text{evolve}}} \sum_{j=1}^{k} r\big(x, \tau_x^{(j)}\big), \qquad \hat{C}(H) = \frac{1}{k|\mathcal{D}_{\text{evolve}}|} \sum_{x \in \mathcal{D}_{\text{evolve}}} \sum_{j=1}^{k} c\big(\tau_x^{(j)}\big)$$

---

### 1.2 Naive (Unregularized) Harness Evolution & Why It Fails
Prior harness-evolution methods run a simple greedy loop for $t = 0, \dots, T-1$ (**Eq. 2**):
1. Run current harness $H_t$ on $\mathcal{D}_{\text{evolve}}$ and summarize failures into feedback $\mathcal{F}_t$.
2. Sample $m$ candidate harnesses from an unconstrained LLM proposer: $\mathcal{H}_t = \{H_t^{(1)}, \dots, H_t^{(m)}\} \sim P_0(\cdot \mid H_t, \mathcal{F}_t)$.
3. Pick whichever candidate gets the highest empirical score: $H_{t+1} = \arg\max_{H' \in \mathcal{H}_t \cup \{H_t\}} \hat{S}(H'; \mathcal{D}_{\text{evolve}})$.

**Why Eq. 2 Breaks (Adaptive Overfitting):**
Because $\mathcal{D}_{\text{evolve}}$ is reused adaptively across 20 rounds (round $t$'s proposals depend on round $t-1$'s scores on the *same* tasks), greedy selection falls into **three traps**:
1. **Benchmark Memorization:** Encoding task-specific hints or rubric quirks that fail on unseen benchmarks.
2. **Noise Chasing:** LLM rollouts are stochastic; picking $\max \hat{S}$ repeatedly locks in lucky random-seed fluctuations.
3. **Complexity Accumulation (Bloat):** Adding thousands of prompt words and extra turns (`2.4x` token cost) that never get deleted because score-only selection has zero incentive to remove dead weight.

---

## 2. Core Idea of RRSI: Regularize the Trajectory, Not the Space (Equation 8)

Let $\Omega(H_t)$ be the open space of all harnesses reachable by editing any of the 9 components in $\mathcal{K}$. **RRSI does NOT restrict $\Omega(H_t)$**—any component can still be edited. Instead, it regularizes **how candidates are proposed ($P_{\text{reg}}$)** and **which candidates are allowed into the admissible set ($\mathcal{A}_t$)** (**Eq. 8**):

$$\mathcal{H}_t \sim P_{\text{reg}}(\cdot \mid H_t, \mathcal{F}_t, \mathcal{L}_t, b_t, \mathcal{E}_t, \mathcal{B}_t) \subseteq \Omega(H_t), \qquad H_{t+1} = \arg\max_{H' \in \mathcal{H}_t \cap \mathcal{A}_t} \hat{S}(H')$$

*(If $\mathcal{A}_t = \emptyset$, the incumbent stays unchanged: $H_{t+1} = H_t$.)*

RRSI borrows intuition from **three classical ML regularizers**:
* **$L_0$ (Cardinality constraint):** Limit how many atomic edits are bundled in *one round* ($b_t$).
* **Ridge / $L_2$ (Magnitude shrinkage):** Penalize aggregate resource growth (token cost $\Delta C$) unless paid for by real score gain $\Delta S$.
* **Lasso / $L_1$ (Structural sparsification):** Delete discrete harness components whose recent measured gain is $\le 0$ ($\mathcal{B}_t$).

---

## 3. Algorithm 1: Proposal-Side Regularization (Steps 1–4)

At round $t \in \{0, \dots, T-1\}$, before generating candidates, RRSI computes four proposal constraints:

### Mechanism A — $L_0$-Style Cosine-Annealed Edit Budget (`Eq. 4 & Eq. 9`)
If a candidate bundles 10 unrelated edits at once, it can overfit current failure logs and you cannot tell *which* edit caused $\Delta S$. RRSI caps the number of atomic edits $\|z_t\|_0 \le b_t$ per candidate via a cosine schedule (**Eq. 4**):

$$b_t = \left\lfloor b_{\min} + (b_{\max} - b_{\min}) \cdot \frac{1}{2}\big(1 + \cos(\pi t / T)\big) \right\rfloor$$

* **Coding numbers (`Table 5`):** $T=20,\ b_{\max}=4,\ b_{\min}=1$.
* **Effect:** Round $0$ allows up to **$4$ coordinated edits** to discover new mechanisms; late rounds shrink to **$1$ single atomic edit**, making credit assignment exact.

### Mechanism B — Evidence-Aware Credit Assignment (`Eq. 10 & Eq. 11`)
Every atomic edit ever evaluated is logged in a full historical ledger (**Eq. 10**):

$$\mathcal{L}_t = \big\{(t_i,\ \ell_i,\ h_i,\ d_i,\ \Delta S_i,\ \Delta C_i,\ a_i) : i \le n_t\big\}, \qquad a_i \in \{0, 1\}$$

* $\ell_i \in \mathcal{K}$: edited component tag | $h_i$: hypothesis tested | $d_i$: exact source diff | $\Delta S_i, \Delta C_i$: measured score & token-cost deltas.
* $a_i = 1$ **if and only if** the candidate carrying edit $i$ won round $t_i$ and became $H_{t_i+1}$ (otherwise $a_i = 0$).
* **Effect:** Feeding $\mathcal{L}_t$ into the Proposer prevents wasting rounds re-testing hypotheses that already failed on $\mathcal{D}_{\text{evolve}}$.

From $\mathcal{L}_t$, RRSI extracts the **tried components $\mathcal{T}_t$** and each component's **best recent gain $g_t(\ell)$** over a rolling window of $n_{\text{prune}}$ rounds (**Eq. 11**, $n_{\text{prune}}=4$):

$$\mathcal{T}_t = \{\ell_i : i \le n_t\}, \qquad g_t(\ell) = \max\big\{\Delta S_i : \ell_i = \ell,\ t - t_i \le n_{\text{prune}}\big\} \quad (\max \emptyset = -\infty)$$

### Mechanism C — Stall-Triggered Structured Exploration (`Eq. 13`)
Without guidance, LLM proposers collapse onto rewriting `prompt` every round while ignoring tools, skills, or plumbing. RRSI checks whether progress over the last $w=3$ rounds is stuck inside the empirical noise band $\delta$ (**Eq. 13**):

$$\sigma_t = \mathbb{I}\big[\hat{S}_t - \hat{S}_{t-w} \le \delta\big], \qquad \mathcal{U}_t = \mathcal{K} \setminus \mathcal{T}_t, \qquad \mathcal{E}_t = (\sigma_t, \mathcal{U}_t, m_{\text{draft}})$$

* **Effect:** When stalled ($\sigma_t = 1$), $m_{\text{draft}} = 1$ of the $m = 2$ candidate slots is explicitly reserved to edit **untried components $\mathcal{U}_t$** (acting like entropy/diversity regularization).

### Mechanism D (Proposal Input) — Lasso/$L_1$ Pruning Targets (`Eq. 14`)
Any tried component whose best gain in the last $n_{\text{prune}}=4$ rounds is zero or negative is flagged as unproductive (**Eq. 14**):

$$\mathcal{B}_t = \big\{\ell \in \mathcal{T}_t : g_t(\ell) \le 0\big\}$$

* **Effect:** $\mathcal{B}_t$ (along with prior accepted diffs on those components) is handed to the Proposer with instructions to **delete/revert** unproductive machinery, keeping the retained harness structurally sparse.

---

## 4. Algorithm 2: Selection-Side Regularization (Steps 5–8)

Once the Proposer generates $m=2$ candidates, each candidate $H'$ must clear **four non-compensatory gates** to enter the admissible set $\mathcal{A}_t$:

### Gate 1 — Pre-Evaluation Diff Leakage Critic (*Before Rollouts!*)
Before spending $k|\mathcal{D}_{\text{evolve}}|$ rollouts, a Critic LLM reads **only the shipped source diff $d$** (not the Proposer's reasoning rationale—naming failed tasks in the rationale is fine, putting task specifics in the harness code/prompt is forbidden!).
* Rejects any diff containing benchmark task names, entity values, hardcoded answers, scorer/rubric gaming, inert dead code, or a mismatch between declared component $\ell$ and actual diff.
* **Why pre-rollout matters:** A leaking edit never gets evaluated, so it never records a fake high $\Delta S$ in $\mathcal{L}_t$ that would lure future rounds!

### Gate 2 — Empirical Noise Band $\delta$ & Stability Floor (`Eq. 5`)
Before Round 0, RRSI runs unchanged $H_0$ repeatedly and estimates the **empirical evaluation noise $\delta$** by half-splitting $H_0$'s own trials (1st percentile of the null difference distribution; **never tuned as a hyperparameter**).
* On `Terminal-Bench 2.1` ($89 \times 2 = 178$ trials), $\delta = \mathbf{0.017}$ (~$3$ passes out of $178$).

Let $S^\star = \max_{0 \le \tau \le t} \hat{S}(H_\tau)$ be the **best evolve score ever achieved** up to round $t$. Every candidate must satisfy (**Eq. 5**):

$$\hat{S}(H') \ge S^\star - \delta$$

* **Effect:** Permits normal run-to-run noise $\delta$, while preventing a chain of tiny `-0.01` regressions from walking the harness downhill over 20 rounds.

### Gate 3 — Complexity-Aware Acceptance (`Eq. 6, 7, 15–17`)
Measure candidate $H'$ against current incumbent $H_t$ (**Eq. 6**):

$$\Delta S = \hat{S}(H') - \hat{S}(H_t), \qquad \Delta C = \frac{\hat{C}(H') - \hat{C}(H_t)}{\hat{C}(H_t)}$$

RRSI now splits into **two mutually exclusive branches** based on whether $\Delta S$ clears the noise band $\delta$:

#### Branch 1: Gain Clears Noise ($\Delta S > \delta$) $\implies$ Ridge/$L_2$ Cost Gate (`Eq. 7`)
$$\Delta C \le \beta_0 + \beta_1 \Delta S$$
* **Coding numbers (`Table 5`):** $\beta_0 = 0.10$ (10% base token allowance), $\beta_1 = 44.5$ (+25% token allowance per extra pass out of 178 trials).
* **Meaning:** Extra tokens are allowed **only in proportion to genuine, above-noise accuracy gains**.

#### Branch 2: Gain Is Inside Noise Band ($\Delta S \le \delta$, with $\hat{S}(H') \ge S^\star - \delta$) $\implies$ Shaped Tie-Breaker (`Eq. 15–17`)
When $\Delta S \le \delta$, the score change could just be random luck! So Eq. 7 is **not** used. Instead, define structural components $\mathcal{K}_{\text{str}} = \{\texttt{client\_tool}, \texttt{skill}, \texttt{memory}, \texttt{subagent}\}$ (**Eq. 15**) and structural novelty (**Eq. 16**):

$$\nu_t(H') = \sum_{\ell \in \mathcal{K}_{\text{str}}} \mathbb{I}\big[\ell \in \text{comp}(H') \land N_t(\ell) = 0\big]$$

*(where $N_t(\ell)$ is how many times $\ell$ appeared in a previously accepted winning edit—so $\nu_t(H')$ counts brand-new structural component types never yet accepted).* Candidate $H'$ is admissible iff (**Eq. 17**):

$$w_s \Delta S - w_c \Delta C + w_n \nu_t(H') > 0$$

* **Crucial Coding Rule (`p. 22`):** For coding, **$w_s = 0$** (with $w_c, w_n > 0$).
* **Meaning:** Inside the noise band ($\Delta S \le 0.017$), a noisy score bump buys **zero credit**! A within-band candidate can ONLY be accepted if it **reduces token cost ($\Delta C < 0$)** or **installs an unexplored structural mechanism ($\nu_t(H') > 0$) cheaply**.

> **Small-Cohort Implementation Calibration in `rrsi_exp` (`N_trials = |D_evolve| x k`):**
> Because Table 5's raw constants ($\delta = 0.017, \beta_1 = 44.5$) were calibrated for $N_{\text{trials}} = 89 \times 2 = 178$ trials, `rrsi_exp` preserves exact per-trial semantics at any cohort size (e.g., $10 \times 2 = 20$ trials):
> 1. **Pilot $\delta$:** `--mode pilot --seeds k` runs $2k$ ($\ge 4$) $H_0$ seeds on $\mathcal{D}_{\text{evolve}}$ and sets $\delta = \max\big(2 / N_{\text{trials}},\ Q_{0.90}(\Delta S_{\text{null}})\big)$ across disjoint $k$-vs-$k$ seed splits.
> 2. **Scaled $\beta_1$ & Total Tokens:** $\beta_1 = 0.25 \times N_{\text{trials}}$ ($+25\%$ relative total-token allowance per $+1$ net trial pass: $5.0$ at $20$ trials, $44.5$ at $178$ trials), with $\Delta C$ computed over `total_tokens` (`policy_tokens + subagent_tokens`).
> 3. **Within-Band Non-Degradation ($\Delta S \ge 0$):** Because small-cohort $\delta \ge 0.10$ is wider than $0.017$, `rrsi_exp` also requires **$\Delta S \ge 0$** in Branch 2 (Eq. 17) so a cheaper candidate that scores 1–2 passes worse ($\Delta S < 0$) is never admitted as a "tie".

### Gate 4 — Winner Promotion & Monotonic Floor Update (`Alg. 2, lines 16–19`)
1. Pick best admissible candidate: $H_{t+1} = \arg\max_{H' \in \mathcal{A}_t} \hat{S}(H')$ (or keep $H_t$ if $\mathcal{A}_t = \emptyset$).
2. Ratchet the floor upward (never moves down): $S^\star \leftarrow \max(S^\star, \hat{S}(H_{t+1}))$.
3. Log every evaluated candidate's atomic edits into $\mathcal{L}_{t+1}$, setting $a_i = 1$ **only** for the single promoted winner $H_{t+1} \neq H_t$.

---

## 5. Fast Numerical Walkthrough (Real Numbers from RRSI `Table 8`, p. 26)

Let's plug three **actual coding candidates** from the paper (`Terminal-Bench 2.1`: $\delta = 0.017 = +1.70$ pts, $\beta_0 = 0.10$, $\beta_1 = 44.5$, $w_s = 0$) into the formulas so you see why RRSI works:

1. **Candidate `R0-A` (Adds bounded pre-completion verification audit + non-blocking polling):**
   * Measured: $\Delta S = +0.0393$ (`+3.93` pts), moderate token increase (say $\Delta C = +0.40$).
   * Check $\Delta S > \delta$? Yes ($0.0393 > 0.017$) $\to$ uses **Branch 1 (Eq. 7)**.
   * Allowed cost: $\beta_0 + \beta_1 \Delta S = 0.10 + 44.5(0.0393) = \mathbf{1.85}$ (`+185%` max allowed). Since $+0.40 \le 1.85$ and floor holds $\to$ **ACCEPTED!**
2. **Candidate `R0-B` (Similar verification reminder, weaker effect, verbose):**
   * Measured: $\Delta S = +0.0169$ (`+1.69` pts), $\Delta C = +0.261$ (`+26.1%` cost), prompt/control-flow edit only ($\nu_0 = 0$).
   * *Naive greedy RSI would accept `+1.69` pts!* What does RRSI do?
   * Check $\Delta S > \delta$? **No!** ($0.0169 \le 0.017$ — sits inside the noise band!).
   * Goes to **Branch 2 (Eq. 17)** with $w_s = 0$: $0 \cdot (0.0169) - w_c(0.261) + w_n(0) = -0.261 w_c \not> 0 \to$ **REJECTED!** *(Refuses to pay `+26.1%` permanent token bloat for noise!)*
3. **Candidate `R8-B` (Pins task instruction into completion gate; saves tokens, hurts accuracy):**
   * Measured: $\Delta S = -0.0281$ (`-2.81` pts), $\Delta C = -0.136$ (`-13.6%` tokens saved!).
   * Check **Stability Floor (Eq. 5)**: $\hat{S}(H') < S^\star - 0.017 \to$ **REJECTED!** *(Cheaper tokens can never excuse dropping below the noise floor!)*

**Result after $T=20$ rounds:** Instead of accumulating 8,500 words of benchmark-fitted bloat like `TTHE`, RRSI keeps only ~4 compact, genuinely generalizable edits—boosting `Gemini 3.5 Flash` by **`+14.1` pts** on `Terminal-Bench 2.1` (`64.6 -> 78.7`), transferring **`+2.2` pts zero-shot** to unseen `SWE-bench Verified` (`76.8 -> 79.0`), and spending **~30%–36% fewer policy tokens** than unregularized evolution!

---

## 6. One-Page Summary Diagram of the Complete RRSI Loop

```text
Calibration (Once): Run H_0 repeatedly -> measure noise band delta; set S* = S_hat(H_0)
                                      |
                                      v
+------------------------ ROUND t = 0, 1, ..., T - 1 ------------------------+
|                                                                            |
|  1. PROPOSAL SIDE (Algorithm 1 — Constrain Search Capacity)                |
|     - Failure traces F_t from incumbent H_t on D_evolve                    |
|     - Cosine L0 budget : b_t = floor(b_min + 0.5*(b_max-b_min)*(1+cos..))  |
|     - Stall check      : sigma_t = I[S_hat_t - S_hat_{t-w} <= delta]       |
|                          If stalled, reserve m_draft=1 for untried U_t     |
|     - Lasso pruning    : B_t = {l in T_t : best recent gain g_t(l) <= 0}   |
|     - Propose m=2 candidates conditioned on (H_t, F_t, L_t, b_t, E_t, B_t) |
|                                     |                                      |
|                                     v                                      |
|  2. PRE-ROLLOUT CRITIC: Inspect diff d only -> reject benchmark leakage    |
|                                     |                                      |
|                                     v                                      |
|  3. SELECTION SIDE (Algorithm 2 — Constrain Permanent State)               |
|     - Evaluate surviving H' on D_evolve (k trials/task) -> (S_hat', C_hat')|
|     - Gate A (Floor) : Must satisfy S_hat' >= S* - delta                   |
|     - Gate B (Cost)  :                                                     |
|         * If delta_S > delta  : delta_C <= beta_0 + beta_1 * delta_S       |
|         * If delta_S <= delta : w_s*delta_S - w_c*delta_C + w_n*nu_t > 0   |
|     - Promote best admissible H' -> H_{t+1}; update S* = max(S*, S_hat)    |
|     - Append atomic edits to ledger L_{t+1} (a_i = 1 iff round winner)     |
+----------------------------------------------------------------------------+
                                      |
                                      v
Deploy Frozen H_T Zero-Shot on Unseen Held-Out / OOD Benchmarks (No Further Edits)
```

---

## 7. How `Harness²` (`arXiv:2610.14224`) Is Different from `RRSI`

Published weeks later by the **exact same Google Cloud AI Research group**, **Harness²** (*Recursive Agent Harnessing for an Open World*) keeps the same $A = (\pi, H)$ premise (frozen weights, editable modular harness) but changes **when** evolution happens and **what signal** guides it:

| Core Question | `RRSI` (`arXiv:2609.24972`) | `Harness²` (`arXiv:2610.14224`) |
|---|---|---|
| **1. When does the harness evolve?** | **Offline ("Compile-Time"):** Evolves for $T=20$ rounds on a dedicated training benchmark $\mathcal{D}_{\text{evolve}}$, then **freezes $H_T$** completely before test time. | **Online ("Test-Time & Continual"):** Evolves **live while solving each new unseen user task** in an open-world stream. |
| **2. Does it need ground-truth unit tests / verifiers?** | **Yes.** Needs a numerical verifier $r(x, \tau) \in [0, 1]$ (`tests/test.sh`, simulator, or rubric judge) during evolution to compute $\Delta S$ and $\delta$. | **No!** Open-world tasks have no answer keys. Uses a verifier-free contrastive **Propose $\to$ Probe $\to$ Compose** cycle on the live task—comparing baseline vs. probed execution traces (e.g., did tool errors vanish? did helper scripts produce complete outputs?). |
| **3. Single-level vs. Two-level recursion?** | **Single-level outer loop:** Searches for **one static global harness $H_T$** that works well on average across future tasks. | **Two connected levels of recursion:**<br>• *Level 1 (Task-Level):* Customizes $H$ on the fly for the active task (`Propose–Probe–Compose`).<br>• *Level 2 (Harnessing-Level):* Extracts *only* generalizable lessons, skills, and scripts into a persistent **Improvement Library (`EXPERIENCE.md`)** retrieved for future tasks. |
| **4. Primary problem solved** | **Preventing benchmark overfitting & token bloat** when optimizing a harness repeatedly against a scored dataset. | **Adapting to novel open-world tasks on the fly** when no unit tests exist and a single static harness hits unforeseen tool/domain friction. |

> **One-Sentence Mental Anchor:**
> **RRSI** is *regularized offline training* for your harness (using unit tests + $L_0/L_1/L_2$ gates to produce one lean, leak-free champion $H^\star$), whereas **Harness²** is *verifier-free online continual learning* for your harness (using trace contrasts during live tasks + a growing cross-task experience library).
