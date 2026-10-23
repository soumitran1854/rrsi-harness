"""Harbor / Denigma Task `.zip` Exporter for Evolved RRSI Harnesses.

Packages an evolved `Terminus2HarnessConfig` (H*) and a `TerminalBenchTask`
into the Harbor / Denigma `.zip` task schema (`//third_party/py/harbor/models/task/task.py`):

task_bundle.zip
├── instruction.md                 # Task instruction (clean by default)
├── task.toml                      # Harbor task metadata, timeouts, and `/workspace/.skills`
├── environment/
│   ├── Dockerfile                 # Copies workspace_seed -> /workspace, skills -> /workspace/.skills
│   ├── harness_config.json        # Serialized 5-locus Terminus2HarnessConfig (H*)
│   ├── rrsi_verify.py             # In-container CLI verification & observation analyzer
│   ├── workspace_seed/            # Task input files (`task.setup_files`)
│   └── skills/                    # Evolved `<skill>/SKILL.md` files
└── tests/
    ├── test.sh                    # Deterministic verifier writing binary score to `/logs/verifier/reward.txt`
    └── ...                        # Additional `task.verifier_files`
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tomllib
import zipfile

from rrsi_exp.terminus2_local_harness import (
    TerminalBenchTask,
    Terminus2HarnessConfig,
)


def validate_harbor_task_directory(staging_dir: Path) -> None:
  """Validates that `staging_dir` satisfies Harbor's task directory schema."""
  required_paths = [
      staging_dir / "instruction.md",
      staging_dir / "task.toml",
      staging_dir / "environment" / "Dockerfile",
      staging_dir / "tests" / "test.sh",
  ]
  for req in required_paths:
    if not req.exists():
      raise FileNotFoundError(f"Missing required Harbor task file: {req}")

  toml_data = tomllib.loads((staging_dir / "task.toml").read_text())
  for section in ("metadata", "verifier", "agent", "environment"):
    if section not in toml_data:
      raise ValueError(f"task.toml missing required [{section}] section.")


def export_denigma_task_zip(
    harness: Terminus2HarnessConfig,
    task: TerminalBenchTask,
    output_zip_path: Path,
    base_docker_image: str = "ubuntu:24.04",
    embed_harness_in_instruction: bool = False,
) -> Path:
  """Builds and validates a Harbor/Denigma-compliant task `.zip` bundle."""
  staging_dir = (
      output_zip_path.parent / f"_staging_{task.task_id}_{harness.version}"
  )
  if staging_dir.exists():
    shutil.rmtree(staging_dir)

  env_dir = staging_dir / "environment"
  seed_dir = env_dir / "workspace_seed"
  skills_dir = env_dir / "skills"
  tests_dir = staging_dir / "tests"

  for d in (staging_dir, env_dir, seed_dir, skills_dir, tests_dir):
    d.mkdir(parents=True, exist_ok=True)

  # 1. Materialize task input files (`setup_files`) into environment/workspace_seed/
  for rel_path, content in task.setup_files.items():
    dest = seed_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content)

  # 2. Materialize evolved SKILL.md files into environment/skills/<name>/SKILL.md
  #    (copied into `/workspace/.skills` inside Dockerfile to match trial runner!)
  skill_bullet_list = []
  for skill in harness.skills:
    s_folder = skills_dir / skill.name
    s_folder.mkdir(parents=True, exist_ok=True)
    (s_folder / "SKILL.md").write_text(skill.to_markdown())
    skill_bullet_list.append(
        f"- **`{skill.name}`** (`/workspace/.skills/{skill.name}/SKILL.md`): "
        f"{skill.description}"
    )

  # 3. Export serialized 5-locus `harness_config.json` into `environment/`
  (env_dir / "harness_config.json").write_text(
      json.dumps(
          {
              "version": harness.version,
              "parent_version": harness.parent_version,
              "mutation_summary": harness.mutation_summary,
              "system_prompt_template": harness.system_prompt_template,
              "completion_gate_prompt": harness.completion_gate_prompt,
              "summarization_prompt": harness.summarization_prompt,
              "observation_interceptor_code": (
                  harness.observation_interceptor_code
              ),
              "skills": [
                  {"name": s.name, "description": s.description, "body": s.body}
                  for s in harness.skills
              ],
          },
          indent=2,
      )
  )

  # 4. Write `instruction.md` (clean task description by default; optional embedded protocol)
  if embed_harness_in_instruction:
    gate_preview = harness.completion_gate_prompt.replace(
        "{terminal_output}", "<current_terminal_output>"
    )
    skills_md = (
        "\n".join(skill_bullet_list)
        if skill_bullet_list
        else "- *(No extra skills installed)*"
    )
    compiled_instruction = (
        f"{task.instruction.strip()}\n\n"
        "---\n"
        f"## RRSI Evolved Execution & Verification Protocol ({harness.version})\n\n"
        "Before setting `\"task_complete\": true`, verify:\n\n"
        f"```text\n{gate_preview}\n```\n\n"
        "### Installed In-Container RRSI Skills (`/workspace/.skills`)\n"
        f"{skills_md}\n"
    )
  else:
    compiled_instruction = f"{task.instruction.strip()}\n"

  (staging_dir / "instruction.md").write_text(compiled_instruction)

  # 5. Write `environment/rrsi_verify.py` helper CLI
  verify_py = (
      "#!/usr/bin/env python3\n"
      f'"""RRSI In-Container Verification CLI ({harness.version})."""\n'
      "import subprocess\n"
      "import sys\n\n"
      f"{harness.observation_interceptor_code.strip()}\n\n"
      "def main() -> int:\n"
      "  print('[RRSI-Verify] Checking workspace state in /workspace...')\n"
      "  res = subprocess.run(['ls', '-la'], capture_output=True, text=True, check=False)\n"
      "  annotated = intercept_observation(res.stdout, turn=1, history=[])\n"
      "  print(annotated)\n"
      "  return 0\n\n"
      "if __name__ == '__main__':\n"
      "  sys.exit(main())\n"
  )
  (env_dir / "rrsi_verify.py").write_text(verify_py)

  # 6. Write `environment/Dockerfile` copying `workspace_seed/` -> `/workspace/`
  #    and `skills/` -> `/workspace/.skills/`
  dockerfile = (
      f"FROM {base_docker_image}\n\n"
      "ENV DEBIAN_FRONTEND=noninteractive\n"
      "RUN apt-get update && apt-get install -y --no-install-recommends \\\n"
      "    bash tmux python3 git curl ca-certificates jq sqlite3 \\\n"
      "    && rm -rf /var/lib/apt/lists/*\n\n"
      "WORKDIR /workspace\n"
      "COPY workspace_seed/ /workspace/\n"
      "COPY skills/ /workspace/.skills/\n"
      "COPY harness_config.json /workspace/.rrsi_harness_config.json\n"
      "COPY rrsi_verify.py /usr/local/bin/rrsi-verify\n"
      "RUN chmod +x /usr/local/bin/rrsi-verify\n"
  )
  (env_dir / "Dockerfile").write_text(dockerfile)

  # 7. Write Harbor-compliant `task.toml`
  task_toml = (
      'version = "1.0"\n\n'
      "[metadata]\n"
      f'name = "{task.task_id}"\n'
      f'description = "RRSI Evolved Task Bundle ({harness.version})"\n'
      f'rrsi_harness_version = "{harness.version}"\n\n'
      "[verifier]\n"
      "timeout_sec = 300.0\n\n"
      "[agent]\n"
      "timeout_sec = 900.0\n"
      'skills_dir = "/workspace/.skills"\n\n'
      "[environment]\n"
      "build_timeout_sec = 300.0\n"
      "cpus = 2\n"
      "memory_mb = 4096\n"
      "storage_mb = 10240\n"
      "allow_internet = true\n"
  )
  (staging_dir / "task.toml").write_text(task_toml)

  # 8. Write `tests/test.sh` and any additional `verifier_files`
  for rel_path, content in task.verifier_files.items():
    v_path = tests_dir / rel_path
    v_path.parent.mkdir(parents=True, exist_ok=True)
    v_path.write_text(content)
    v_path.chmod(0o755)

  test_sh_path = tests_dir / "test.sh"
  test_sh_path.write_text(task.verifier_test_sh)
  test_sh_path.chmod(0o755)

  # Validate directory schema before archiving
  validate_harbor_task_directory(staging_dir)

  output_zip_path.parent.mkdir(parents=True, exist_ok=True)
  with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for file_path in sorted(staging_dir.rglob("*")):
      if file_path.is_file():
        arcname = file_path.relative_to(staging_dir)
        zf.write(file_path, arcname=str(arcname))

  return output_zip_path
