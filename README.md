# `rrsi_exp`: Regularized Recursive Self-Improvement for Terminus-2 (v0.4.0)

Paper-faithful implementation of **RRSI** ([arXiv:2609.24972](https://arxiv.org/abs/2609.24972)) and **AIDE²** ([arXiv:2609.26457](https://arxiv.org/abs/2609.26457)) for evolving an API-only **Terminus-2** CLI coding agent harness around frozen Gemini models (`gemini-3.8-flash`, `gemini-3.1-pro`, `gemini-4-argon`).

## Documentation Map
1. **[`OVERVIEW.md`](./OVERVIEW.md)**: High-level conceptual overview, architecture diagram, and directory structure.
2. **[`EXPLANATION.md`](./EXPLANATION.md)**: Detailed mathematical equations (RRSI Algorithms 1 & 2, Table 5 hyperparameters + explicit repo defaults for Eq. 17) and container/verifier security guarantees.
3. **[`docs/OPUS_REVIEW_REMEDIATION.md`](./docs/OPUS_REVIEW_REMEDIATION.md)**: Point-by-point engineering remediation log across Reviews 1, 2, and 3 by Claude Opus 5.5.

## Task Directories Included
- **`tasks/harbor_real/`**: 3 real Harbor benchmark tasks (`hello-world`, `hello-workdir`, `hello-skills`) from `harbor/examples/tasks/` exercising `WORKDIR /app`, custom `workdir = "/custom-workdir"`, and `skills_dir = "/skills"`.
- **`tasks/tb2/`**: 5 synthetic tasks formatted in the Harbor / Terminal-Bench 2 directory schema (`instruction.md`, `task.toml`, `environment/Dockerfile`, `tests/test.sh`) used by the offline scripted `--simulate` fixture.

## Quickstart (Using `.venv`)

```bash
cd /usr/local/google/home/soumitran/Documents/rrsi_exp

# 1. Run all 22 unit & statistical power tests
./.venv/bin/python -m unittest discover -s tests -v

# 2. Run the 3 real Harbor tasks (`hello-world`, `hello-workdir`, `hello-skills`) in Docker
./.venv/bin/rrsi-run --mode single --simulate --tb2-dir tasks/harbor_real

# 3. Run the 2-round offline scripted smoke-test fixture (`--simulate`)
./.venv/bin/rrsi-run --mode demo --simulate --output-dir experiments/demo_simulated --fresh

# 4. Run a live Gemini API evolution loop (requires GEMINI_API_KEY)
export GEMINI_API_KEY="your-api-key"
./.venv/bin/rrsi-run --mode evolve --tb2-dir tasks/harbor_real --iterations 5 --seeds 2
```
