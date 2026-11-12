# `local_bench_rsi`: Canonical RRSI Task Suite (`train` & `test`)

Place your training and held-out evaluation tasks in:
- `local_bench_rsi/train/<task_id>/` — Evolved on during `--mode train` (post-rollout failure logs from `verify.sh` / `test.sh` are fed to RRSI's Proposer). Currently populated with **10 Terminal-Bench-2 training tasks** (`subset_manifest.json`, `seed=42`).
- `local_bench_rsi/test/<task_id>/` — Strictly held-out blind evaluation split (`Base H0` vs `Champion`) run via `--mode test`. Currently populated with **10 Terminal-Bench-2 held-out test tasks** (`subset_manifest.json`, `seed=42`).

To re-import or change the Terminal-Bench-2 subset size/seed, run `scripts/import_tb2_subset.py`. Note: `local_bench_rsi/template_task/` is automatically ignored by the task loader and serves as the copy-paste blueprint for custom tasks.

---

## Canonical RRSI Task Directory Format (`template_task/`)

Every task in `train/` and `test/` follows **one minimal, self-contained directory contract**:

```text
<task_id>/
├── task.json          # Required: task metadata & resource bounds
├── instruction.md     # Required: natural-language prompt given to `harness.solve()`
├── workspace/         # Optional: initial files copied into `workdir` BEFORE the harness runs
├── Dockerfile         # Optional: custom container image (uses `rrsi-terminus2-sandbox:latest` if omitted)
└── tests/
    └── verify.sh      # Required: post-rollout grader copied in ONLY AFTER the harness stops
```

### 1. `task.json`
```json
{
  "task_id": "my_task_name",
  "workdir": "/workspace",
  "timeout_sec": 600,
  "verifier_timeout_sec": 300,
  "memory_mb": 2048,
  "leak_tokens": ["specific_filename.json", "unique_expected_token"]
}
```
- `workdir`: Directory inside the Docker container where `workspace/` files are staged and `tmux` starts (default `"/workspace"`).
- `leak_tokens`: Optional list of task-specific filenames or expected strings (>= 3 chars) blocked by RRSI's pre-rollout deterministic leakage scanner so a candidate harness can never memorize task specifics.

### 2. `instruction.md`
Plain Markdown problem description handed to `harness.solve(...)`. The harness sees **only** `instruction.md` and `workspace/` — never `tests/`.

### 3. `workspace/` *(Optional)*
Any starter code, logs, databases, or broken scripts that should exist inside `workdir` when the container boots.

### 4. `Dockerfile` *(Optional)*
If a task needs custom system packages or language toolchains beyond Ubuntu 24.04 + `bash`, `tmux`, `python3`, `pytest`, `sqlite3`, `jq`, `git`, `curl`, include a `Dockerfile` in `<task_id>/Dockerfile` (making sure `tmux` and `bash` are present). Otherwise omit it to use the fast cached shared image.

### 5. `tests/verify.sh`
Copied into `/rrsi_tests/verify.sh` and executed inside `workdir` **only after** `harness.solve()` finishes and all background agent processes are killed:
- **Exit `0`** $\rightarrow$ `passed = True`, `reward = 1.0`.
- **Non-zero exit** $\rightarrow$ `passed = False`, `reward = 0.0`, and `stdout`/`stderr` are saved to `verifier_failure.log` for RRSI failure analysis!
- *(Optional)* If your grader computes a fractional score in `[0.0, 1.0]`, write that float to `"$RRSI_VERIFIER_DIR/reward.txt"` and exit `0` only on full pass.

---

## Converting Any Existing Task (e.g., Harbor / SWE / Custom) in 4 Steps

```bash
cp -r local_bench_rsi/template_task local_bench_rsi/train/my_new_task
```
1. Put your problem prompt into `local_bench_rsi/train/my_new_task/instruction.md`.
2. Put any initial workspace files into `local_bench_rsi/train/my_new_task/workspace/` (or custom `Dockerfile` at `local_bench_rsi/train/my_new_task/Dockerfile`).
3. Put your grading script into `local_bench_rsi/train/my_new_task/tests/verify.sh` (plus any `test_*.py` helper files inside `tests/`).
4. Set `"task_id": "my_new_task"` in `task.json` and verify with:
   ```bash
   ./.venv/bin/rrsi-run --mode inspect
   ./.venv/bin/rrsi-run --mode single --task-ids my_new_task
   ```
