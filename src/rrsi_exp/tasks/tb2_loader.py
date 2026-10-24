"""Harbor / Terminal-Bench 2 (TB2) Task Directory Loader.

Loads standard Terminal-Bench 2 / Harbor task directories from disk:
  <task_dir>/
  ├── instruction.md           # Task prompt shown to the agent
  ├── task.toml                # Task metadata, environment.workdir, skills_dir, timeouts
  ├── environment/
  │   ├── Dockerfile           # Task container definition (e.g. WORKDIR /app or /workspace)
  │   ├── skills/              # Optional task-provided skills (<skill>/SKILL.md)
  │   └── workspace_seed/      # (or files inside environment/) copied into task workdir
  └── tests/
      ├── test.sh              # Post-loop grading script writing /logs/verifier/reward.txt
      └── ...                  # Companion hidden test files copied into /tests
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import tomllib
from typing import Callable

from rrsi_exp.terminus2_local_harness import (
    DEFAULT_DOCKER_IMAGE,
    SkillDocument,
    TerminalBenchTask,
)


def _make_directory_setup_fn(
    seed_root: Path, exclude_names: set[str]
) -> Callable[[Path], None]:
  """Creates a `setup_fn(workspace_dir)` that copies task seed files into the trial workspace."""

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


def _parse_dockerfile_workdir(dockerfile_path: Path) -> str | None:
  """Extracts the last `WORKDIR <path>` directive from a Dockerfile if present."""
  if not dockerfile_path.exists():
    return None
  workdir: str | None = None
  for raw_line in dockerfile_path.read_text(encoding="utf-8", errors="replace").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#"):
      continue
    m = re.match(r"^WORKDIR\s+([^\s#]+)", line, flags=re.IGNORECASE)
    if m:
      workdir = m.group(1).strip().strip('"').strip("'")
  return workdir


def _parse_skill_markdown_file(skill_md_path: Path) -> SkillDocument:
  """Parses a `<skill>/SKILL.md` file with optional YAML frontmatter into `SkillDocument`."""
  text = skill_md_path.read_text(encoding="utf-8", errors="replace")
  name = skill_md_path.parent.name
  description = f"Task skill {name}"
  body = text

  if text.startswith("---\n"):
    parts = text.split("\n---\n", 1)
    if len(parts) == 2:
      frontmatter, body = parts[0][4:], parts[1]
      for line in frontmatter.splitlines():
        if ":" in line:
          k, v = line.split(":", 1)
          k = k.strip().lower()
          v = v.strip().strip('"').strip("'")
          if k == "name" and v:
            name = v
          elif k == "description" and v:
            description = v
  return SkillDocument(
      name=name,
      description=description,
      body_markdown=body.strip(),
  )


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
  task_cfg = toml_data.get("task", {})
  env_cfg = toml_data.get("environment", {})
  rrsi_cfg = toml_data.get("rrsi", {})

  verifier_timeout = float(verifier_cfg.get("timeout_sec", 900.0))
  agent_timeout = float(agent_cfg.get("timeout_sec", 900.0))
  raw_task_name = str(task_cfg.get("name", "")).split("/")[-1].strip()
  task_id = str(meta_cfg.get("task_id") or raw_task_name or task_dir.name)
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
  dockerfile_path = env_dir / "Dockerfile"

  # Resolve workdir: task.toml [environment].workdir > Dockerfile WORKDIR > "/app"
  toml_workdir = env_cfg.get("workdir")
  df_workdir = _parse_dockerfile_workdir(dockerfile_path)
  workdir = str(toml_workdir or df_workdir or "/app")

  # Resolve skills_dir and any task-provided skills inside environment/skills/
  skills_dir_cfg = env_cfg.get("skills_dir")
  skills_dir = str(skills_dir_cfg) if skills_dir_cfg else f"{workdir.rstrip('/')}/.skills"
  task_skills: list[SkillDocument] = []
  env_skills_dir = env_dir / "skills"
  if env_skills_dir.exists() and env_skills_dir.is_dir():
    for skill_md in sorted(env_skills_dir.rglob("SKILL.md")):
      if skill_md.is_file():
        task_skills.append(_parse_skill_markdown_file(skill_md))

  workspace_seed_dir = env_dir / "workspace_seed"
  if workspace_seed_dir.exists() and workspace_seed_dir.is_dir():
    setup_fn = _make_directory_setup_fn(workspace_seed_dir, exclude_names=set())
    for p in workspace_seed_dir.rglob("*"):
      if p.is_file():
        forbidden_tokens.append(p.name)
  else:
    setup_fn = _make_directory_setup_fn(
        env_dir,
        exclude_names={
            "Dockerfile",
            "docker-compose.yaml",
            "docker-compose.yml",
            "skills",
            "rrsi_verify.py",
            "harness_config.json",
        },
    )
    if env_dir.exists():
      for p in env_dir.iterdir():
        if p.is_file() and p.name not in (
            "Dockerfile",
            "rrsi_verify.py",
            "harness_config.json",
        ):
          forbidden_tokens.append(p.name)

  use_df = (
      dockerfile_path
      if (use_custom_dockerfile and dockerfile_path.exists())
      else None
  )
  image_tag = (
      f"rrsi-tb2-{re.sub(r'[^a-z0-9_.-]', '-', task_id.lower())}:latest"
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
      workdir=workdir,
      skills_dir=skills_dir,
      task_skills=task_skills,
      verifier_timeout_sec=verifier_timeout,
      agent_timeout_sec=agent_timeout,
  )


def load_tb2_tasks_from_dir(
    root_dir: Path,
    task_ids: list[str] | None = None,
    use_custom_dockerfile: bool = False,
) -> list[TerminalBenchTask]:
  """Loads all Terminal-Bench 2 / Harbor tasks under `root_dir`."""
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
  workdir = task.workdir or "/workspace"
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
      "[environment]\n"
      f'workdir = "{workdir}"\n\n'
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
      "    python3-pytest sqlite3 jq curl git ca-certificates procps psmisc \\\n"
      "    && rm -rf /var/lib/apt/lists/*\n"
      f"WORKDIR {workdir}\n"
      f"COPY workspace_seed/ {workdir}/\n"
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
