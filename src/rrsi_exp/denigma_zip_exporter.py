"""Denigma / Harbor Task `.zip` Exporter for Evolved RRSI Harnesses.

Packages any evolved `Terminus2HarnessConfig` (H*) together with a `TerminalBenchTask`
into the Harbor / Denigma `.zip` task directory schema (`//third_party/py/harbor/models/task/task.py`):
1. Materializes task seed files (`task.setup_fn`) into `environment/workspace_seed/`
   and copies them into `task.workdir` inside `environment/Dockerfile`.
2. Installs evolved `<skill>/SKILL.md` files into `<workdir>/.skills` and configures
   `skills_dir` and `workdir` in `task.toml`.
3. Writes `tests/test.sh` and `task.verifier_extra_files` into `tests/`.
4. Uses a clean temporary directory so no `_staging_*` folders are left on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import zipfile

from rrsi_exp.terminus2_local_harness import (
    TerminalBenchTask,
    Terminus2HarnessConfig,
)


def export_denigma_task_zip(
    harness: Terminus2HarnessConfig,
    task: TerminalBenchTask,
    output_zip_path: Path,
    base_docker_image: str = "ubuntu:24.04",
) -> Path:
  """Builds a self-contained Harbor/Denigma task `.zip` embedding `harness`."""
  output_zip_path.parent.mkdir(parents=True, exist_ok=True)
  workdir = (task.workdir or "/workspace").rstrip("/") or "/"
  skills_container_dir = task.skills_dir or f"{workdir}/.skills"

  with tempfile.TemporaryDirectory(prefix=f"rrsi_export_{task.task_id}_") as tmpdir:
    staging_dir = Path(tmpdir)
    env_dir = staging_dir / "environment"
    seed_dir = env_dir / "workspace_seed"
    skills_dir = seed_dir / ".skills"
    tests_dir = staging_dir / "tests"

    for d in (staging_dir, env_dir, seed_dir, skills_dir, tests_dir):
      d.mkdir(parents=True, exist_ok=True)

    # 1. Materialize the task's initial workspace files into `environment/workspace_seed/`
    task.setup_fn(seed_dir)

    # 2. Materialize evolved SKILL.md files into `environment/workspace_seed/.skills/<name>/SKILL.md`
    skill_bullet_list = []
    for skill in list(task.task_skills) + list(harness.skills):
      s_folder = skills_dir / skill.name
      s_folder.mkdir(parents=True, exist_ok=True)
      (s_folder / "SKILL.md").write_text(skill.to_markdown())
      skill_bullet_list.append(
          f"- **{skill.name}** (`{skills_container_dir}/{skill.name}/SKILL.md`): "
          f"{skill.description}"
      )

    # 3. Materialize in-container helper script `environment/rrsi_verify.py`
    rrsi_verify_script = (
        "#!/usr/bin/env python3\n"
        f'"""RRSI Evolved In-Container Verification Helper ({harness.version})."""\n'
        "import sys\n\n"
        f"{harness.observation_interceptor_code.strip()}\n\n"
        "if __name__ == '__main__':\n"
        "    log_path = sys.argv[1] if len(sys.argv) > 1 else ''\n"
        "    text = open(log_path).read() if log_path else sys.stdin.read()\n"
        "    print(intercept_observation(text, turn_idx=1))\n"
    )
    (env_dir / "rrsi_verify.py").write_text(rrsi_verify_script)
    (env_dir / "harness_config.json").write_text(
        json.dumps(harness.to_dict(), indent=2)
    )

    # 4. Write `environment/Dockerfile` copying `workspace_seed/` into `workdir`
    dockerfile_content = (
        f"FROM {base_docker_image}\n"
        "ENV DEBIAN_FRONTEND=noninteractive\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends \\\n"
        "    python3 python3-pip python3-pytest sqlite3 jq bash coreutils grep sed gawk tmux \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n"
        f"WORKDIR {workdir}\n"
        f"COPY workspace_seed/ {workdir}/\n"
        "COPY rrsi_verify.py /usr/local/bin/rrsi-verify\n"
        "RUN chmod +x /usr/local/bin/rrsi-verify\n"
    )
    (env_dir / "Dockerfile").write_text(dockerfile_content)

    # 5. Build `instruction.md`
    clean_gate = harness.completion_gate_prompt.replace(
        "{terminal_output}", "<current terminal screen>"
    )
    skills_section_md = (
        "\n".join(skill_bullet_list)
        if skill_bullet_list
        else "- None required."
    )
    evolved_instruction = (
        f"{task.instruction.strip()}\n\n"
        "---\n"
        f"### RRSI Evolved Execution & Self-Verification Protocol ({harness.version})\n\n"
        f"**Pre-Completion Gate Checklist:**\n{clean_gate}\n\n"
        f"**Installed Workspace Skills (`{skills_container_dir}/`):**\n{skills_section_md}\n"
    )
    (staging_dir / "instruction.md").write_text(evolved_instruction)

    # 6. Write Harbor `task.toml`
    task_toml = (
        'version = "1.0"\n\n'
        "[metadata]\n"
        f'task_id = "{task.task_id}"\n'
        'author_name = "RRSI-Terminus2-Optimizer"\n'
        'difficulty = "medium"\n'
        'category = "software-engineering"\n'
        f'tags = ["rrsi", "terminus-2", "{harness.version}"]\n\n'
        "[verifier]\n"
        f"timeout_sec = {float(task.verifier_timeout_sec):.1f}\n\n"
        "[agent]\n"
        f"timeout_sec = {float(task.agent_timeout_sec):.1f}\n\n"
        "[environment]\n"
        "build_timeout_sec = 300.0\n"
        "cpus = 2\n"
        "memory_mb = 4096\n"
        "storage_mb = 10240\n"
        f'workdir = "{workdir}"\n'
        f'skills_dir = "{skills_container_dir}"\n'
    )
    (staging_dir / "task.toml").write_text(task_toml)

    # 7. Write `tests/test.sh` and any companion hidden test files
    test_sh_path = tests_dir / "test.sh"
    test_sh_path.write_text(task.verifier_test_sh)
    test_sh_path.chmod(0o755)
    for rel_name, content in task.verifier_extra_files.items():
      extra_path = tests_dir / rel_name
      extra_path.parent.mkdir(parents=True, exist_ok=True)
      extra_path.write_text(content)

    # 8. Package into `output_zip_path`
    with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
      for file_path in sorted(staging_dir.rglob("*")):
        if file_path.is_file():
          arcname = file_path.relative_to(staging_dir).as_posix()
          zf.write(file_path, arcname=arcname)

  return output_zip_path


def validate_denigma_zip(zip_path: Path) -> tuple[bool, list[str]]:
  """Verifies that a generated `.zip` satisfies the Harbor/Denigma task schema."""
  required_entries = {
      "instruction.md",
      "task.toml",
      "environment/Dockerfile",
      "tests/test.sh",
  }
  with zipfile.ZipFile(zip_path, "r") as zf:
    names = set(zf.namelist())
  missing = sorted(required_entries - names)
  return len(missing) == 0, sorted(names)
