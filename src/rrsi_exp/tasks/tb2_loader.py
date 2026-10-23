"""Harbor / Terminal-Bench 2 (TB2) Task Directory Loader.

Loads standard Terminal-Bench 2 / Harbor task directories from disk:
  <task_dir>/
  ├── instruction.md           # Task prompt shown to the agent
  ├── task.toml                # Task metadata,verifier.timeout_sec, agent.timeout_sec
  ├── environment/
  │   ├── Dockerfile           # Task container definition
  │   └── workspace_seed/      # (or files inside environment/) copied into /workspace
  └── tests/
      ├── test.sh              # Post-loop grading script writing /logs/verifier/reward.txt
      └── ...                  # Companion hidden test files copied into /tests
"""

from __future__ import annotations

from pathlib import Path
import shutil
import tomllib
from typing import Callable

from rrsi_exp.terminus2_local_harness import (
    DEFAULT_DOCKER_IMAGE,
    TerminalBenchTask,
)


def _make_directory_setup_fn(seed_root: Path, exclude_names: set[str]) -> Callable[[Path], None]:
  """Creates a `setup_fn(workspace_dir)` that copies task seed files into `/workspace`."""

  def _setup(workspace_dir: Path) -> None:
    if not seed_root.exists():
      return
    for item in seed_root.iterdir():
      if item.name in exclude_names:
        continue
      dest = workspace_dir / item.name
      if item.is_dir():
        shutil.copytree(item, dest, dirs_exist_ok=True)
      else:
        shutil.copy2(item, dest)

  return _setup


def load_single_tb2_task(
    task_dir: Path,
    default_split: str = "evolve",
    use_custom_dockerfile: bool = False,
) -> TerminalBenchTask:
  """Loads a single Harbor / Terminal-Bench 2 task directory into `TerminalBenchTask`."""
  task_dir = task_dir.resolve()
  instruction_path = task_dir / "instruction.md"
  test_sh_path = task_dir / "tests" / "test.sh"
  if not instruction_path.exists():
    raise FileNotFoundError(f"Missing instruction.md in TB2 task dir: {task_dir}")
  if not test_sh_path.exists():
    raise FileNotFoundError(f"Missing tests/test.sh in TB2 task dir: {task_dir}")

  instruction = instruction_path.read_text(encoding="utf-8")
  test_sh_script = test_sh_path.read_text(encoding="utf-8")

  # Parse task.toml if present
  task_toml_path = task_dir / "task.toml"
  toml_data: dict = {}
  if task_toml_path.exists():
    toml_data = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))

  verifier_cfg = toml_data.get("verifier", {})
  agent_cfg = toml_data.get("agent", {})
  meta_cfg = toml_data.get("metadata", {})
  rrsi_cfg = toml_data.get("rrsi", {})

  verifier_timeout = float(verifier_cfg.get("timeout_sec", 900.0))
  agent_timeout = float(agent_cfg.get("timeout_sec", 900.0))
  task_id = str(meta_cfg.get("task_id") or task_dir.name)
  split = str(rrsi_cfg.get("split") or meta_cfg.get("split") or default_split)
  forbidden_tokens = [
      str(tok) for tok in rrsi_cfg.get("forbidden_leak_tokens", [])
  ]

  # Collect extra test files in tests/ (excluding test.sh)
  extra_test_files: dict[str, str] = {}
  tests_dir = task_dir / "tests"
  for path in sorted(tests_dir.rglob("*")):
    if path.is_file() and path.name != "test.sh":
      rel = path.relative_to(tests_dir).as_posix()
      extra_test_files[rel] = path.read_text(encoding="utf-8", errors="replace")
      forbidden_tokens.append(path.name)

  # Determine seed files directory inside environment/
  env_dir = task_dir / "environment"
  workspace_seed_dir = env_dir / "workspace_seed"
  if workspace_seed_dir.exists() and workspace_seed_dir.is_dir():
    setup_fn = _make_directory_setup_fn(workspace_seed_dir, exclude_names=set())
    for p in workspace_seed_dir.rglob("*"):
      if p.is_file():
        forbidden_tokens.append(p.name)
  else:
    setup_fn = _make_directory_setup_fn(
        env_dir,
        exclude_names={"Dockerfile", "docker-compose.yaml", "docker-compose.yml", "skills", "rrsi_verify.py", "harness_config.json"},
    )
    if env_dir.exists():
      for p in env_dir.iterdir():
        if p.is_file() and p.name not in ("Dockerfile", "rrsi_verify.py", "harness_config.json"):
          forbidden_tokens.append(p.name)

  dockerfile_path = env_dir / "Dockerfile"
  use_df = dockerfile_path if (use_custom_dockerfile and dockerfile_path.exists()) else None
  image_tag = (
      f"rrsi-tb2-{task_id.lower()}:latest"
      if use_df is not None
      else DEFAULT_DOCKER_IMAGE
  )

  return TerminalBenchTask(
      task_id=task_id,
      instruction=instruction,
      setup_fn=setup_fn,
      verifier_test_sh=test_sh_script,
      verifier_extra_files=extra_test_files,
      split=split,
      forbidden_leak_tokens=sorted(set(forbidden_tokens)),
      docker_image=image_tag,
      dockerfile_path=use_df,
      verifier_timeout_sec=verifier_timeout,
      agent_timeout_sec=agent_timeout,
  )


def load_tb2_tasks_from_dir(
    root_dir: Path,
    task_ids: list[str] | None = None,
    use_custom_dockerfile: bool = False,
) -> list[TerminalBenchTask]:
  """Loads all Terminal-Bench 2 tasks under `root_dir` (or a single task if `root_dir` is a task)."""
  root_dir = root_dir.resolve()
  if not root_dir.exists():
    raise FileNotFoundError(f"TB2 tasks directory does not exist: {root_dir}")

  if (root_dir / "instruction.md").exists() and (root_dir / "tests" / "test.sh").exists():
    return [
        load_single_tb2_task(
            root_dir, use_custom_dockerfile=use_custom_dockerfile
        )
    ]

  tasks: list[TerminalBenchTask] = []
  wanted = set(task_ids) if task_ids else None
  for child in sorted(root_dir.iterdir()):
    if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
      continue
    if (child / "instruction.md").exists() and (child / "tests" / "test.sh").exists():
      task = load_single_tb2_task(
          child, use_custom_dockerfile=use_custom_dockerfile
      )
      if wanted is None or task.task_id in wanted or child.name in wanted:
        tasks.append(task)
  return tasks


def materialize_task_to_tb2_dir(
    task: TerminalBenchTask, target_root: Path
) -> Path:
  """Materializes a `TerminalBenchTask` into a standard Harbor/TB2 directory on disk."""
  task_dir = (target_root / task.task_id).resolve()
  env_dir = task_dir / "environment"
  seed_dir = env_dir / "workspace_seed"
  tests_dir = task_dir / "tests"
  for d in (task_dir, env_dir, seed_dir, tests_dir):
    d.mkdir(parents=True, exist_ok=True)

  (task_dir / "instruction.md").write_text(
      task.instruction.strip() + "\n", encoding="utf-8"
  )
  tokens_toml = ", ".join(f'"{t}"' for t in task.forbidden_leak_tokens)
  task_toml = (
      'version = "1.0"\n\n'
      "[metadata]\n"
      f'task_id = "{task.task_id}"\n'
      f'split = "{task.split}"\n'
      'category = "software-engineering"\n\n'
      "[verifier]\n"
      f"timeout_sec = {float(task.verifier_timeout_sec):.1f}\n\n"
      "[agent]\n"
      f"timeout_sec = {float(task.agent_timeout_sec):.1f}\n\n"
      "[rrsi]\n"
      f'split = "{task.split}"\n'
      f"forbidden_leak_tokens = [{tokens_toml}]\n"
  )
  (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")

  dockerfile = (
      "FROM ubuntu:24.04\n"
      "ENV DEBIAN_FRONTEND=noninteractive\n"
      "RUN apt-get update && apt-get install -y --no-install-recommends \\\n"
      "    bash coreutils findutils grep sed gawk tmux python3 python3-pip \\\n"
      "    sqlite3 jq curl git ca-certificates procps psmisc \\\n"
      "    && rm -rf /var/lib/apt/lists/*\n"
      "WORKDIR /workspace\n"
      "COPY workspace_seed/ /workspace/\n"
  )
  (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
  task.setup_fn(seed_dir)

  test_sh = tests_dir / "test.sh"
  test_sh.write_text(task.verifier_test_sh, encoding="utf-8")
  test_sh.chmod(0o755)
  for rel_name, content in task.verifier_extra_files.items():
    p = tests_dir / rel_name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
  return task_dir

