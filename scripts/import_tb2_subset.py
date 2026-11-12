"""Imports & converts a reproducible random subset of Terminal-Bench-2 tasks into `local_bench_rsi/{train,test}/`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import shutil
import tomllib


def _extract_workdir(dockerfile_path: Path) -> str:
  txt = dockerfile_path.read_text(encoding="utf-8", errors="replace")
  matches = re.findall(r"^\s*WORKDIR\s+(\S+)", txt, re.M)
  return matches[-1].strip() if matches else "/app"


def _extract_leak_tokens(task_id: str, tests_dir: Path) -> list[str]:
  tokens: set[str] = {task_id}
  for f in sorted(tests_dir.rglob("*")):
    if f.is_file() and f.name not in ("test.sh", "verify.sh", "test_outputs.py"):
      if len(f.name) >= 5:
        tokens.add(f.name)
  test_py = tests_dir / "test_outputs.py"
  if test_py.is_file():
    txt = test_py.read_text(encoding="utf-8", errors="replace")
    for m in re.findall(r'["\'](/app/[A-Za-z0-9_.-]{4,})["\']', txt):
      base = Path(m).name
      if len(base) >= 6 and base not in ("server.py", "main.py", "test.txt", "output.txt", "config.json"):
        tokens.add(base)
  return sorted(tokens)[:10]


def convert_single_tb2_task(src_dir: Path, dst_dir: Path) -> dict[str, object]:
  if dst_dir.exists():
    shutil.rmtree(dst_dir)
  dst_dir.mkdir(parents=True, exist_ok=True)

  meta = tomllib.loads((src_dir / "task.toml").read_text(encoding="utf-8"))
  task_id = src_dir.name
  env_cfg = meta.get("environment", {})
  md_cfg = meta.get("metadata", {})
  ag_cfg = meta.get("agent", {})
  ve_cfg = meta.get("verifier", {})

  # 1. Copy instruction.md verbatim
  shutil.copy2(src_dir / "instruction.md", dst_dir / "instruction.md")

  # 2. Copy environment/ build context verbatim (NEVER copy solution/!)
  shutil.copytree(src_dir / "environment", dst_dir / "environment")
  workdir = _extract_workdir(dst_dir / "environment" / "Dockerfile")

  # 3. Copy tests/ verbatim (staged into `/tests` ONLY AFTER `harness.solve()` finishes)
  shutil.copytree(src_dir / "tests", dst_dir / "tests")
  upstream_has_verify_sh = (src_dir / "tests" / "verify.sh").is_file()
  if upstream_has_verify_sh:
    verify_script_rel = "tests/test.sh"
  else:
    verify_sh = dst_dir / "tests" / "verify.sh"
    verify_sh.write_text(
        "#!/usr/bin/env bash\n"
        "# Canonical RRSI verifier entrypoint delegating to Terminal-Bench-2 `test.sh`\n"
        "exec bash /tests/test.sh\n",
        encoding="utf-8",
    )
    verify_sh.chmod(0o755)
    verify_script_rel = "tests/verify.sh"

  for sh_file in (dst_dir / "tests").glob("*.sh"):
    sh_file.chmod(0o755)

  task_json = {
      "task_id": task_id,
      "source_benchmark": "laude-institute/terminal-bench-2",
      "difficulty": str(md_cfg.get("difficulty", "medium")),
      "category": str(md_cfg.get("category", "software-engineering")),
      "workdir": workdir,
      "docker_image": str(env_cfg.get("docker_image", "")),
      "verify_script": verify_script_rel,
      "timeout_sec": int(ag_cfg.get("timeout_sec", 900)),
      "verifier_timeout_sec": int(ve_cfg.get("timeout_sec", 300)),
      "memory_mb": int(env_cfg.get("memory_mb", 2048)),
      "leak_tokens": _extract_leak_tokens(task_id, dst_dir / "tests"),
  }
  (dst_dir / "task.json").write_text(
      json.dumps(task_json, indent=2) + "\n", encoding="utf-8"
  )
  return task_json


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Sample & convert Terminal-Bench-2 tasks into `local_bench_rsi/{train,test}/`."
  )
  parser.add_argument("--tb2-repo", type=Path, required=True)
  parser.add_argument(
      "--out-root",
      type=Path,
      default=Path(__file__).resolve().parents[1] / "local_bench_rsi",
  )
  parser.add_argument("--n-train", type=int, default=10)
  parser.add_argument("--n-test", type=int, default=10)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--max-timeout-sec", type=int, default=900)
  parser.add_argument("--max-memory-mb", type=int, default=4096)
  args = parser.parse_args()

  eligible: list[Path] = []
  for child in sorted(args.tb2_repo.iterdir()):
    if not (child.is_dir() and (child / "task.toml").is_file()):
      continue
    if "qemu" in child.name or "windows" in child.name:
      continue
    meta = tomllib.loads((child / "task.toml").read_text(encoding="utf-8"))
    ag_t = int(meta.get("agent", {}).get("timeout_sec", 900))
    mem = int(meta.get("environment", {}).get("memory_mb", 2048))
    if ag_t <= args.max_timeout_sec and mem <= args.max_memory_mb:
      eligible.append(child)

  total_needed = args.n_train + args.n_test
  if len(eligible) < total_needed:
    raise ValueError(
        f"Only {len(eligible)} eligible tasks found, need {total_needed}."
    )

  rng = random.Random(args.seed)
  picked = sorted(rng.sample(eligible, total_needed), key=lambda p: p.name)
  rng.shuffle(picked)
  train_dirs = sorted(picked[: args.n_train], key=lambda p: p.name)
  test_dirs = sorted(picked[args.n_train :], key=lambda p: p.name)

  for split_name, dirs in (("train", train_dirs), ("test", test_dirs)):
    split_out = args.out_root / split_name
    split_out.mkdir(parents=True, exist_ok=True)
    for existing in split_out.iterdir():
      if existing.is_dir():
        shutil.rmtree(existing)
    for src in dirs:
      convert_single_tb2_task(src, split_out / src.name)

  manifest = {
      "source_repo": "https://github.com/laude-institute/terminal-bench-2",
      "sampling_seed": args.seed,
      "filter": {
          "max_agent_timeout_sec": args.max_timeout_sec,
          "max_memory_mb": args.max_memory_mb,
          "exclude_nested_vm": True,
      },
      "eligible_pool_size": len(eligible),
      "n_train": len(train_dirs),
      "n_test": len(test_dirs),
      "train_tasks": [p.name for p in train_dirs],
      "test_tasks": [p.name for p in test_dirs],
  }
  (args.out_root / "subset_manifest.json").write_text(
      json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
  )
  print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
  main()
