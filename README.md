# `rrsi_exp` (v0.3.0): Regularized Recursive Self-Improvement for `Terminus-2` Agent Harnesses

Implementation of **RRSI (*Regularized Recursive Self-Improvement of Agent Harnesses*, [arXiv:2609.24972](https://arxiv.org/abs/2609.24972))** and **$\text{AIDE}^2$ (*Recursive Self-Improvement of AI Research Agents*, [arXiv:2609.26457](https://arxiv.org/pdf/2609.26457))** targeting the **`Terminus-2`** terminal agent harness with tiered Gemini models (`gemini-3.8-flash`, `gemini-3.1-pro`, `gemini-4-argon`).

- **Reference PDFs (`papers/`)**: [`papers/rrsi.pdf`](./papers/rrsi.pdf) and [`papers/AIDE.pdf`](./papers/AIDE.pdf) hold the reference papers used to verify all paper-fidelity equations, algorithms, and Table 5 coding hyperparameters.
- **High-Level Concept & Architecture Guide**: [`OVERVIEW.md`](./OVERVIEW.md)
- **Detailed Mathematical, Statistical & Code Reference**: [`EXPLANATION.md`](./EXPLANATION.md)
- **Claude Opus 5.5 Review Remediation Matrix (Rounds 1 & 2)**: [`docs/OPUS_REVIEW_REMEDIATION.md`](./docs/OPUS_REVIEW_REMEDIATION.md)
- **RSI Literature Survey**: [`docs/RSI_LITERATURE_AND_WORKFLOW.md`](./docs/RSI_LITERATURE_AND_WORKFLOW.md)

---

## Quickstart with `uv`

This project uses a dedicated, isolated **`uv`** virtual environment in `.venv/` (`include-system-site-packages = false`) locked via [`uv.lock`](./uv.lock):

```bash
cd /usr/local/google/home/soumitran/Documents/rrsi_exp
source .venv/bin/activate

# 1. Run the 17 automated unit & statistical power tests (test_gate, test_harness, test_client)
python -m unittest discover -s tests -v

# 2. Run the 2-round simulated smoke-test demo (writes to experiments/demo_simulated/)
rrsi-run --mode demo --simulate --output-dir experiments/demo_simulated --fresh

# 3. Debug 1-2 Terminal-Bench 2 tasks with H0 before evolving
export GEMINI_API_KEY="your-gemini-api-key"
rrsi-run --mode single --tb2-dir tasks/tb2 --task-ids log_anomaly_aggregator python_bugfix_verifier

# 4. Run the H0 Pilot Calibration to measure RRSI's noise band delta
rrsi-run --mode pilot --tb2-dir tasks/tb2 --seeds 2

# 5. Run the full RRSI evolutionary loop (Table 5 defaults: k=2 trials/task, m=2 candidates/round)
rrsi-run --mode evolve --tb2-dir tasks/tb2 --iterations 10 --seeds 2 --candidates 2

# 6. Resume an interrupted run from its latest checkpoint
rrsi-run --mode evolve --tb2-dir tasks/tb2 --resume experiments/<run_dir>/checkpoints/latest.json
```
