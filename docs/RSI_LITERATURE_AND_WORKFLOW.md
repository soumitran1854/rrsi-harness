# Recursive Self-Improvement (RSI) in LLM Development & API-Based Agentic Workflows

## 1. What is RSI in the Current Context of LLM Development?

Historically coined by I.J. Good (1965) and formalized by Jürgen Schmidhuber’s **Gödel Machine** (2003), **Recursive Self-Improvement (RSI)** refers to a system that can inspect and modify its own cognitive architecture or optimization algorithm such that **each improved generation becomes strictly better at engineering the next generation**.

In modern Large Language Model (LLM) development (2023–2026), RSI has bifurcated into two distinct regimes depending on whether you have access to **model weights ($\theta$)** or only an **API-based black-box LLM ($f_\theta$)**:

| Dimension | Weight-Space RSI (Model Training) | Scaffolding / Code-Space RSI (API-Based LLMs) |
| :--- | :--- | :--- |
| **What is Frozen?** | Base compute hardware | The underlying LLM weights $\theta$ behind the API |
| **What Evolves?** | Neural weights $\theta_{t+1}$, synthetic training data, reward models | The **Agent Scaffold $S_t$**: control-flow code, multi-agent topology, prompts, tool/skill libraries, and verification harnesses |
| **Update Mechanism** | SFT, DPO, RLVR (Reinforcement Learning with Verifiable Rewards) on self-generated trajectories | **Meta-Agent Mutation + Textual Gradients + Evolutionary Archive** gated by deterministic evaluators |
| **Why is it "Recursive"?** | Model $\theta_t$ generates better reasoning traces and acts as a stronger judge to train $\theta_{t+1}$ | Improver $M(S_t)$ **uses the current best scaffold $S_t$** to diagnose failures and code a stronger scaffold $S_{t+1}$ |
| **Representative Works** | STaR, Self-Rewarding LMs, SPIN, MASS (2026) | **STOP**, **ADAS**, **Darwin Gödel Machine**, **AlphaEvolve**, **TextGrad**, **$\text{AIDE}^2$** |

> [!IMPORTANT]
> **First-Order Self-Refinement vs. True API-Based RSI**
> - **First-Order Refinement (`Reflexion`, `Self-Refine`)**: Within a single task, the agent critiques and fixes its own output ($y_0 \to y_1 \to y_2$). When a new task arrives, the agent starts from the same static workflow.
> - **True Scaffolding RSI (`STOP`, `DGM`, `ADAS`)**: Across tasks, a **Meta-Architect** modifies the **agent's source code, topology, and skill library** ($S_0 \to S_1 \to S_2$), and **uses $S_t$ itself as the reasoning engine to design $S_{t+1}$**.

---

## 2. Landmark & Best Papers on LLM RSI (2023–2026)

### A. Scaffolding & Code-Level Recursive Self-Improvement (Core for API Users)

1. **STOP: Self-Taught Optimizer** — *Zelikman et al. (Stanford & Microsoft, 2023/2024)*
   - **Key Idea**: Starts with a seed "improver" scaffolding program written in Python that wraps an LLM API. Because the improver optimizes arbitrary code against a utility function, STOP feeds the **improver's own source code** into itself.
   - **Takeaway for API Workflows**: Even with frozen LLM weights, an API-based system can autonomously invent complex control flows—such as beam search, genetic algorithms, simulated annealing, and multi-agent debate—inside its Python wrapper.

2. **ADAS: Automated Design of Agentic Systems** — *Hu, Lu, & Clune (UBC & Vector Institute, ICLR 2025)*
   - **Key Idea**: Formulates agent design as a program search problem (**Meta Agent Search**). Because Python is Turing-complete, a Meta-Agent iteratively programs new agent classes (`forward(self, task)`), evaluates them on a validation set, and stores discoveries in an expanding **Archive of Stepping Stones**.
   - **Takeaway for API Workflows**: Storing past agent scaffolds in an archive (annotated with scores and failure modes) prevents the meta-agent from repeating dead ends and enables cross-pollination of workflow patterns.

3. **Darwin Gödel Machine (DGM)** — *Zhang, Hu, Lu, Clune et al. (Sakana AI & UBC, 2025)*
   - **Key Idea**: Replaces Schmidhuber’s impossible requirement of formal mathematical proof prior to self-modification with **Darwinian empirical verification**. The agent reads and edits its own full Python codebase (tool definitions, context managers, patch verifiers), branching into an evolutionary tree of self-modifying coding agents evaluated on SWE-bench.
   - **Takeaway for API Workflows**: Never overwrite your current production agent blindly. Maintain a population/archive of agent versions and sample parents proportional to empirical performance + novelty.

4. **AlphaEvolve** — *Google DeepMind (2025)*
   - **Key Idea**: Pairs an ensemble of LLM APIs (fast models like Flash for high-throughput mutation breadth, frontier Pro models for deep architectural leaps) with automated execution verifiers in an evolutionary loop to discover novel algorithms and optimize infrastructure.
   - **Takeaway for API Workflows**: Tier your API calls—use fast/cheap models for candidate rollouts and a heavy reasoning model for the Meta-Architect mutation step.

5. **Gödel Agent: A Self-Referential Framework for Recursive Self-Improvement** — *Yin et al. (ACL 2025)* & **AFlow: Automating Agentic Workflow Generation** — *(ICLR 2025)*
   - **Key Idea**: **Gödel Agent** uses Python runtime reflection (`inspect`, monkey-patching) so an agent can rewrite its own decision loop and meta-optimizer on the fly. **AFlow** represents multi-agent workflows as graphs in code and uses Monte Carlo Tree Search (MCTS) over workflow operators (Ensemble, Review, Revise, Sub-task) to find Pareto-optimal cost/accuracy workflows.

6. **Recursive Self-Improvement of AI Research Agents ($\text{AIDE}^2$)** — *(Sept 2026)*
   - **Key Idea**: Demonstrates multi-generation RSI where a research agent iteratively modifies its own search policies and memory compression code on AI R&D benchmarks, showing out-of-distribution transfer to unseen domains.

---

### B. Optimization Engines & Safety Gating Papers

7. **TextGrad: Automatic "Differentiation" via Text** — *Yuksekgonul et al. (Stanford / Nature, 2024–2025)*
   - **Key Idea**: Treats compound AI systems as computation graphs where variables are prompts, code, or tool calls, and backpropagates natural-language critiques ("textual gradients" $\frac{\partial \mathcal{L}}{\partial \text{prompt}}$) backward from the evaluator through every stage of the workflow.

8. **DSPy & MIPROv2** — *Khattab, Opsahl-Ong et al. (Stanford)*
   - **Key Idea**: Separates *program flow* (modules) from *parameters* (instructions and bootstrapped few-shot demonstrations), jointly optimizing instructions and demonstrations via Bayesian surrogate models over validation metrics.

9. **When Self-Evolution Backfires: Pre-Commit Gating against Skill Contamination** — *(Aug 2026)*
   - **Key Idea**: Proves that naively appending "learned skills" or reflections into an agent's memory eventually degrades performance due to context bloat and mutually contradictory heuristics (**skill contamination**). Introduces strict **Pre-Commit Gating** and skill pruning.

---

## 3. Architecture: Building an API-Based RSI Workflow

When your LLM is accessed strictly via an API (`complete(system, user)`), you cannot update neural weights $\theta$. Instead, you define the **Agent Scaffold Genome $S_t$** as a structured, executable tuple:

$$S_t = \Big(\underbrace{P_{\text{sys}}}_{\text{System Instructions}}, \underbrace{P_{\text{decomp}}}_{\text{Decomposition Policy}}, \underbrace{L_{\text{skills}}}_{\text{Curated Skill Library}}, \underbrace{V_{\text{check}}}_{\text{Verification Checklist}}, \underbrace{C_{\text{flow}}}_{\text{Python Workflow Code}}\Big)$$

```mermaid
flowchart TD
    subgraph Archive["1. Stepping-Stone Archive (DGM / ADAS)"]
        S0["Gen-0 Seed Scaffold S₀"]
        St["Current Best Scaffold Sₜ"]
        S0 --> St
    end

    subgraph Eval["2. Empirical Rollout & Trajectory Capture"]
        Train["Train Task Split"]
        Exec["Execute Sₜ.workflow_code(task, api_llm)"]
        Verify["Deterministic Verifier / Unit Tests / Judge"]
        Traces["Execution Traces + Pass/Fail Scores"]
        St --> Exec
        Train --> Exec
        Exec --> Verify --> Traces
    end

    subgraph Critic["3. TextGrad Failure Diagnosis (Recursive)"]
        Grad["Compute Textual Gradients ∇_text\n(Executed USING Sₜ's own reasoning pipeline!)"]
        Traces --> Grad
    end

    subgraph Meta["4. STOP / ADAS Meta-Architect (Recursive)"]
        Mutate["Synthesize Candidate Scaffolds S'ₜ₊₁\n- Evolve Python control flow C_flow\n- Distill & prune skills L_skills (max K)\n- Refine verification checklist V_check"]
        Grad --> Mutate
        St -.->|"Self-Referential Execution"| Mutate
    end

    subgraph Gate["5. Pre-Commit Validation Gating"]
        Holdout["Held-Out Validation Split"]
        Check{"Val(S'ₜ₊₁) ≥ Val(Sₜ)\nAND Train+Val Improves?"}
        Promote["Promote Sₜ₊₁ ← S'ₜ₊₁ in Archive"]
        Reject["Reject Candidate (Log Failure Reason)"]
        Mutate --> Check
        Holdout --> Check
        Check -->|"Yes"| Promote --> St
        Check -->|"No"| Reject
    end
```

### Why This Workflow Achieves True API-Based RSI

1. **Code-as-Topology ($C_{\text{flow}}$)**: Instead of only tuning a prompt string, the Meta-Architect can rewrite `def run_scaffold(task, traced_llm, scaffold): ...`. For example, Generation 0 starts as a single API call; Generation 1 evolves into a 2-stage `Draft -> Adversarial-Verify-and-Refine` pipeline; Generation 2 can evolve into a `Decompose -> Parallel-Candidate-Best-of-N -> Synthesize` workflow.
2. **Self-Referential Improver (STOP Mechanism)**: Both the Textual Gradient Critic (`compute_textual_gradients`) and the Meta-Architect (`propose_mutated_scaffold`) invoke `self.best_scaffold.execute(...)` rather than a raw un-scaffolded LLM call. As $S_t$ gains better verification checklists and multi-step reasoning topologies, **the Meta-Architect automatically inherits that stronger cognitive scaffold when designing $S_{t+1}$**.
3. **Anti-Contamination Pre-Commit Gate**:
   - **Skill Cap & Pruning**: $L_{\text{skills}}$ is strictly capped (e.g. top 6 generalizable rules) so the prompt never suffers from context rot.
   - **Train/Val Split**: Candidate scaffolds are generated from training failure traces but must pass non-regression on a held-out validation split before promotion.

---

## 4. Reference Implementations in Your Workspace Scratch

We built two runnable implementations in your scratch directory:

1. **Standalone Provider-Agnostic Python RSI Engine**: [rsi_api_engine.py](file:///usr/local/google/home/soumitran/.gemini/jetski/brain/031ff7fa-e18d-486a-bc54-b6582129edea/scratch/rsi_api_engine.py)
   - Implements [`LLMProvider`](file:///usr/local/google/home/soumitran/.gemini/jetski/brain/031ff7fa-e18d-486a-bc54-b6582129edea/scratch/rsi_api_engine.py#L22-L31) (plug in Gemini, OpenAI, Anthropic, or Vertex AI in 5 lines of code), [`AgentScaffold`](file:///usr/local/google/home/soumitran/.gemini/jetski/brain/031ff7fa-e18d-486a-bc54-b6582129edea/scratch/rsi_api_engine.py#L51-L97), and [`RSIEngine`](file:///usr/local/google/home/soumitran/.gemini/jetski/brain/031ff7fa-e18d-486a-bc54-b6582129edea/scratch/rsi_api_engine.py#L110-L293).
2. **Live Multi-Agent RSI Workflow (`run_workflow`)**: [rsi_workflow.py](file:///usr/local/google/home/soumitran/.gemini/jetski/brain/031ff7fa-e18d-486a-bc54-b6582129edea/scratch/rsi_workflow.py)
   - Runs a live multi-generation RSI loop using `agent()` and `parallel()` on a benchmark of multi-constraint algorithmic & transactional coding tasks (`interval_merge_weighted`, `dag_critical_path_budget`, `json_patch_transactional`).

### Live Execution Results (`rsi_workflow.py`)

| Generation & Version | Scaffold Topology & Interface | Benchmark Score | Key RSI Event |
| :--- | :--- | :---: | :--- |
| **Gen 0 (`v0 Seed Baseline`)** | 1-step `flash_lite` call, unstructured string output, 0 skills, no critique stage | **66.7%** (2/3) | Failed `interval_merge_weighted` with `TypeError: can only concatenate tuple (not "list") to tuple` in DP state tracking |
| **Meta-Step (`Gen 0 → Gen 1`)** | **TextGrad Critic + ADAS Meta-Architect** ([f2d36a94](conversation://c9363200-6d3e-4d64-b2bb-72dc04305ea7)) | — | Diagnosed DP state type mismatch & missing negative-weight baseline; activated `use_structured_code_schema: true`, `use_self_critique: true` (2-stage topology), 4 domain skills, and 6-point verification checklist |
| **Gen 1 (`v1 RSI Evolved`)** | 2-stage `Draft (CoT + Code Schema)` $\to$ `Adversarial Critique & Refine` with curated skills | **100.0%** (3/3) | All 3 tasks passed all deterministic unit test assertions |

