"""Interactive Web UI Server for RRSI Trajectory & Telemetry Analysis (`telemetry_ui.py`).

Serves a lightweight, zero-dependency HTTP JSON API + Vanilla HTML/CSS/JS Single-Page
Inspector for deep trajectory and telemetry inspection:
  - Per-step stateless LLM context window (`request_messages` + step delta)
  - Requested `tmux` commands, agent `analysis`/`plan`, and raw HTTP LLM calls
  - Raw `tmux` output vs `interceptor.py` + `completion_gate.txt` observation
  - Post-rollout `verify.sh` / `pytest` logs & active 5-locus `editable/` files
  - Experiment-wide RRSI round diffs (`diff_vs_parent.patch`), meta-LLM calls
    (`argon` Proposer, `pro` Critic/Pruner), and API key pool rotation/failover logs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import sys
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

from rrsi_exp.contracts import load_trajectory_record

_CLIENT_DISCONNECT_ERRORS = (
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    TimeoutError,
)
_TRAJ_CACHE_LOCK = threading.Lock()
_TRAJ_SUMMARY_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[2]


def _ui_assets_dir() -> Path:
  return Path(__file__).resolve().parent / "ui_assets"


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
  base_resolved = base_dir.resolve()
  candidate = (base_resolved / rel_path.lstrip("/")).resolve()
  if candidate != base_resolved and base_resolved not in candidate.parents:
    raise ValueError(f"Path escapes base directory: {rel_path!r}")
  return candidate


def _read_json_safe(path: Path) -> Any | None:
  try:
    if path.is_file():
      return json.loads(path.read_text(encoding="utf-8", errors="replace"))
  except Exception:
    return None
  return None


def _read_jsonl_safe(
    path: Path, max_records: int | None = 2000
) -> list[dict[str, Any]]:
  items: list[dict[str, Any]] = []
  if not path.is_file():
    return items
  try:
    with path.open("r", encoding="utf-8", errors="replace") as f:
      for line in f:
        s = line.strip()
        if not s:
          continue
        try:
          obj = json.loads(s)
          if isinstance(obj, dict):
            items.append(obj)
            if max_records is not None and len(items) >= max_records:
              break
        except json.JSONDecodeError:
          continue
  except Exception:
    pass
  return items


def _get_cached_traj_summary(
    traj_path: Path, experiments_root: Path, cohort_name: str
) -> dict[str, Any] | None:
  """Returns lightweight trial summary cached by `(mtime_ns, size)` so 2s live polls stay <5ms."""
  try:
    st = traj_path.stat()
  except OSError:
    return None
  cache_key = str(traj_path)
  with _TRAJ_CACHE_LOCK:
    hit = _TRAJ_SUMMARY_CACHE.get(cache_key)
    if hit is not None and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
      return hit[2]

  rec = load_trajectory_record(traj_path)
  if rec is None:
    return None

  key_slots = sorted(
      {s.key_slot_id for s in rec.steps if s.key_slot_id}
      | {
          str(c.get("key_slot_id"))
          for c in rec.llm_calls
          if c.get("key_slot_id")
      }
  )
  parse_warnings = sum(1 for s in rec.steps if s.parser_feedback)
  gate_triggers = sum(
      1 for s in rec.steps if s.completion_gate_triggered
  ) or rec.premature_completion_attempts
  summary = {
      "id": f"{cohort_name}/{traj_path.parent.name}",
      "rel_trajectory_path": traj_path.relative_to(experiments_root).as_posix(),
      "cohort": cohort_name,
      "task_id": rec.task_id,
      "harness_version": rec.harness_version,
      "seed": rec.seed,
      "status": rec.status,
      "updated_at_utc": rec.updated_at_utc,
      "passed": rec.passed,
      "reward": rec.reward,
      "infra_error": rec.infra_error,
      "hit_token_cap": rec.hit_token_cap,
      "total_turns": rec.total_turns,
      "policy_tokens": rec.policy_tokens,
      "subagent_tokens": rec.subagent_tokens,
      "total_tokens": rec.total_tokens,
      "duration_sec": rec.duration_sec,
      "verifier_duration_sec": rec.verifier_duration_sec,
      "premature_completion_attempts": gate_triggers,
      "summarization_count": rec.summarization_count,
      "parse_warnings": parse_warnings,
      "key_slots": key_slots,
      "llm_call_count": len(rec.llm_calls),
      "difficulty": rec.task_meta.get("difficulty", ""),
      "category": rec.task_meta.get("category", ""),
  }
  with _TRAJ_CACHE_LOCK:
    _TRAJ_SUMMARY_CACHE[cache_key] = (st.st_mtime_ns, st.st_size, summary)
  return summary


def _collect_editable_files(editable_dir: Path) -> dict[str, str]:
  files: dict[str, str] = {}
  if not editable_dir.is_dir():
    return files
  root = editable_dir.resolve()
  for p in sorted(root.rglob("*")):
    if not p.is_file():
      continue
    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
      continue
    rel = p.relative_to(root).as_posix()
    if rel == "state_meta.json":
      continue
    files[rel] = p.read_text(encoding="utf-8", errors="replace")
  return files


def _find_task_files_on_disk(repo_root: Path, task_id: str) -> dict[str, Any]:
  """Looks up task `instruction.md` and `task.json` across `local_bench_rsi/` and `tasks/sample_suite/`."""
  candidates = [
      repo_root / "local_bench_rsi" / "train" / task_id,
      repo_root / "local_bench_rsi" / "test" / task_id,
      repo_root / "tasks" / "sample_suite" / "train" / task_id,
      repo_root / "tasks" / "sample_suite" / "test" / task_id,
  ]
  for task_dir in candidates:
    if task_dir.is_dir():
      inst = ""
      inst_path = task_dir / "instruction.md"
      if inst_path.is_file():
        inst = inst_path.read_text(encoding="utf-8", errors="replace")
      meta = _read_json_safe(task_dir / "task.json") or {}
      return {
          "task_dir": str(task_dir),
          "instruction": inst,
          "task_json": meta if isinstance(meta, dict) else {},
      }
  return {"task_dir": "", "instruction": "", "task_json": {}}


def _resolve_editable_dir_for_version(
    exp_dir: Path, repo_root: Path, version: str, state_meta: dict[str, Any]
) -> Path | None:
  meta_dir = state_meta.get("editable_dir")
  if isinstance(meta_dir, str) and meta_dir:
    p = Path(meta_dir)
    if p.is_dir():
      return p

  candidates: list[Path] = []
  if version == "H0":
    candidates.append(exp_dir / "base_editable")
  if version in ("single_eval",):
    candidates.append(exp_dir / "evaluated_editable")
  if version == "Champion":
    candidates.append(exp_dir / "champion_editable")

  rounds_dir = exp_dir / "rounds"
  if rounds_dir.is_dir():
    for slot_dir in sorted(rounds_dir.glob(f"round_*/slot_*_{version}")):
      if (slot_dir / "editable").is_dir():
        candidates.append(slot_dir / "editable")

  candidates.extend([
      exp_dir / "champion_editable",
      exp_dir / "evaluated_editable",
      exp_dir / "base_editable",
      repo_root / "harnesses" / "terminus2_base" / "editable",
  ])
  for cand in candidates:
    if cand.is_dir():
      return cand
  return None


def list_experiments_summary(experiments_root: Path) -> list[dict[str, Any]]:
  """Scans `experiments_root` and returns summary metadata for each experiment folder."""
  if not experiments_root.is_dir():
    return []

  summaries: list[dict[str, Any]] = []
  for exp_dir in sorted(experiments_root.iterdir()):
    if not exp_dir.is_dir() or exp_dir.name.startswith("."):
      continue
    traj_files = sorted(exp_dir.glob("runs/*/*/trajectory.json"))
    telem = _read_json_safe(exp_dir / "rrsi_telemetry.json")
    manifest = _read_json_safe(exp_dir / "run_manifest.json")
    ckpt = _read_json_safe(exp_dir / "checkpoints" / "latest.json")

    if not traj_files and not telem and not manifest and not ckpt:
      continue

    total_trials = 0
    passed_trials = 0
    running_trials = 0
    infra_errors = 0
    total_tokens = 0
    versions: set[str] = set()
    latest_mtime = exp_dir.stat().st_mtime

    for tf in traj_files:
      try:
        latest_mtime = max(latest_mtime, tf.stat().st_mtime)
      except OSError:
        continue
      cohort_nm = tf.parents[1].name if len(tf.parents) >= 2 else ""
      summary = _get_cached_traj_summary(tf, experiments_root, cohort_nm)
      if summary is None:
        continue
      total_trials += 1
      st = str(summary.get("status") or "completed")
      if st in ("running", "verifying"):
        running_trials += 1
      elif summary.get("infra_error"):
        infra_errors += 1
      elif summary.get("passed"):
        passed_trials += 1
      total_tokens += int(summary.get("total_tokens", 0))
      if summary.get("harness_version"):
        versions.add(str(summary["harness_version"]))

    mode = "experiment"
    live_api = False
    champion_version = None
    if isinstance(telem, dict):
      mode = str(telem.get("execution_mode", mode))
      live_api = bool(telem.get("live_api_used", False))
      champion_version = telem.get("champion_version")
    elif isinstance(manifest, dict):
      mode = str(manifest.get("mode", mode))
      live_api = bool(manifest.get("live_api_used", False))
      champion_version = manifest.get("champion_version")
    elif isinstance(ckpt, dict):
      mode = "train (checkpoint)"
      champ_obj = ckpt.get("champion_state") or {}
      champion_version = champ_obj.get("version")

    summaries.append({
        "name": exp_dir.name,
        "rel_path": exp_dir.name,
        "mode": mode,
        "live_api_used": live_api,
        "champion_version": champion_version,
        "total_trials": total_trials,
        "passed_trials": passed_trials,
        "running_trials": running_trials,
        "infra_errors": infra_errors,
        "pass_rate": round(passed_trials / total_trials, 4) if total_trials else 0.0,
        "total_tokens": total_tokens,
        "versions": sorted(versions),
        "has_rounds": (exp_dir / "rounds").is_dir(),
        "has_llm_log": (exp_dir / "llm_calls.jsonl").is_file(),
        "updated_at_utc": datetime.fromtimestamp(
            latest_mtime, tz=timezone.utc
        ).isoformat(),
        "_mtime": latest_mtime,
    })

  summaries.sort(key=lambda x: x["_mtime"], reverse=True)
  for s in summaries:
    s.pop("_mtime", None)
  return summaries


def build_experiment_detail(
    experiments_root: Path, repo_root: Path, exp_name: str
) -> dict[str, Any]:
  """Builds the complete trial, round, diff, and LLM call index for one experiment."""
  exp_dir = _safe_resolve_under(experiments_root, exp_name)
  if not exp_dir.is_dir():
    raise FileNotFoundError(f"Experiment directory not found: {exp_name}")

  trials: list[dict[str, Any]] = []
  runs_dir = exp_dir / "runs"
  if runs_dir.is_dir():
    for cohort_dir in sorted(runs_dir.iterdir()):
      if not cohort_dir.is_dir():
        continue
      cohort_name = cohort_dir.name
      for trial_dir in sorted(cohort_dir.iterdir()):
        traj_path = trial_dir / "trajectory.json"
        if not traj_path.is_file():
          continue
        summary = _get_cached_traj_summary(
            traj_path, experiments_root, cohort_name
        )
        if summary is not None:
          trials.append(summary)

  telem = _read_json_safe(exp_dir / "rrsi_telemetry.json") or {}
  manifest = _read_json_safe(exp_dir / "run_manifest.json") or {}
  ckpt = _read_json_safe(exp_dir / "checkpoints" / "latest.json") or {}
  audit_log = telem.get("audit_log") or ckpt.get("audit_log") or []
  audit_by_cand: dict[str, dict[str, Any]] = {
      str(a.get("candidate_version")): a
      for a in audit_log
      if isinstance(a, dict) and a.get("candidate_version")
  }

  # Router-wide LLM calls (especially RRSI meta-calls: analyze / propose / critic / pruner)
  raw_meta_stream = _read_jsonl_safe(exp_dir / "meta_llm_calls.jsonl", max_records=None)
  raw_llm_log = _read_jsonl_safe(exp_dir / "llm_calls.jsonl", max_records=None)
  meta_llm_calls: list[dict[str, Any]] = []
  seen_meta_keys: set[tuple[str, str]] = set()
  all_call_summaries: list[dict[str, Any]] = []

  _ui_tier_map = {
      "flash": "rollout",
      "rollout": "rollout",
      "pro": "critic",
      "critic": "critic",
      "argon": "proposer",
      "proposer": "proposer",
  }

  def _norm_tier(raw_t: Any) -> str:
    s = str(raw_t or "").strip().lower()
    return _ui_tier_map.get(s, str(raw_t or ""))

  for entry in raw_meta_stream:
    tag = str(entry.get("call_tag", ""))
    dedup_k = (tag, str(entry.get("timestamp_utc", "")))
    if tag and dedup_k not in seen_meta_keys:
      seen_meta_keys.add(dedup_k)
      norm_e = dict(entry)
      norm_e["tier"] = _norm_tier(entry.get("tier"))
      meta_llm_calls.append(norm_e)

  for entry in raw_llm_log:
    tag = str(entry.get("call_tag", ""))
    norm_t = _norm_tier(entry.get("tier"))
    if len(all_call_summaries) < 3000:
      all_call_summaries.append({
          "call_id": entry.get("call_id"),
          "timestamp_utc": entry.get("timestamp_utc", ""),
          "tier": norm_t,
          "model_name": entry.get("model_name", ""),
          "key_slot_id": entry.get("key_slot_id", ""),
          "call_tag": tag,
          "num_messages": entry.get("num_messages", 1),
          "prompt_tokens": entry.get("prompt_tokens", 0),
          "thoughts_tokens": entry.get("thoughts_tokens", 0),
          "completion_tokens": entry.get("completion_tokens", 0),
          "total_tokens": entry.get("total_tokens", 0),
          "latency_ms": entry.get("latency_ms", 0.0),
          "finish_reason": entry.get("finish_reason", ""),
      })
    if not tag.startswith("rollout:"):
      dedup_k = (tag, str(entry.get("timestamp_utc", "")))
      if dedup_k not in seen_meta_keys:
        seen_meta_keys.add(dedup_k)
        norm_e = dict(entry)
        norm_e["tier"] = norm_t
        meta_llm_calls.append(norm_e)

  meta_by_tag: dict[str, dict[str, Any]] = {}
  for mc in meta_llm_calls:
    t_mc = str(mc.get("call_tag", ""))
    if t_mc:
      meta_by_tag[t_mc] = mc

  # Collect per-round Analyst diagnoses, Proposer/Critic calls, candidate diffs, and reports
  round_patches: list[dict[str, Any]] = []
  rounds_root = exp_dir / "rounds"
  if rounds_root.is_dir():
    for r_dir in sorted(rounds_root.iterdir()):
      if not r_dir.is_dir():
        continue
      m_round = re.search(r"(\d+)$", r_dir.name)
      round_num = int(m_round.group(1)) if m_round else 0
      report_md = ""
      rep_file = r_dir / "round_report.md"
      if rep_file.is_file():
        report_md = rep_file.read_text(encoding="utf-8", errors="replace")

      analyst_obj = _read_json_safe(r_dir / "analyst_diagnosis.json") or {}
      analyst_call = None
      for tag_k, mc in meta_by_tag.items():
        if tag_k.startswith("analyze:") and tag_k.endswith(f":r{round_num}"):
          analyst_call = mc
          break
      if analyst_call is None and analyst_obj.get("diagnosis"):
        synth_analyst = {
            "call_tag": f"analyze:r{round_num}",
            "tier": "critic",
            "model_name": "(saved round artifact)",
            "key_slot_id": "artifact",
            "prompt_tokens": 0,
            "thoughts_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_ms": 0.0,
            "reconstructed": True,
            "request_messages": [{
                "index": 0,
                "role": "user",
                "content": f"[Trajectory Analyst cache_key={analyst_obj.get('cache_key', '')}]",
            }],
            "response_text": json.dumps(analyst_obj.get("diagnosis"), indent=2),
        }
        analyst_call = synth_analyst
        if synth_analyst["call_tag"] not in meta_by_tag:
          meta_llm_calls.append(synth_analyst)

      slots: list[dict[str, Any]] = []
      for slot_dir in sorted(r_dir.glob("slot_*")):
        if not slot_dir.is_dir():
          continue
        m_cand = re.search(r"_(H\d+)$", slot_dir.name)
        cand_ver = m_cand.group(1) if m_cand else ""
        patch_txt = ""
        pf = slot_dir / "diff_vs_parent.patch"
        if pf.is_file():
          patch_txt = pf.read_text(encoding="utf-8", errors="replace")
        s_meta = _read_json_safe(slot_dir / "editable" / "state_meta.json") or {}
        prop_meta = _read_json_safe(slot_dir / "proposal_meta.json") or {}
        gate_raw = _read_json_safe(slot_dir / "gate_decision.json") or {}
        slot_audit = (
            gate_raw.get("audit_entry")
            if isinstance(gate_raw, dict) and "audit_entry" in gate_raw
            else (gate_raw if isinstance(gate_raw, dict) and gate_raw else audit_by_cand.get(cand_ver, {}))
        )
        parent_ver = str(
            (slot_audit or {}).get("parent_version")
            or prop_meta.get("parent_version")
            or s_meta.get("parent_version")
            or "H0"
        )

        proposer_call = None
        critic_call = None
        pruner_calls: list[dict[str, Any]] = []
        for tag_k, mc in meta_by_tag.items():
          if cand_ver and tag_k.startswith("propose:") and tag_k.endswith(f"->{cand_ver}"):
            proposer_call = mc
          elif cand_ver and tag_k == f"critic:{cand_ver}":
            critic_call = mc
          elif cand_ver and tag_k.startswith(f"pruner:{cand_ver}:"):
            pruner_calls.append(mc)

        # Backfill reconstructed Proposer & Critic cards from on-disk round artifacts if older run
        if proposer_call is None and cand_ver and (slot_audit or prop_meta or patch_txt):
          mut_summary = (
              (slot_audit or {}).get("mutation_summary")
              or prop_meta.get("mutation_summary")
              or s_meta.get("mutation_summary")
              or ""
          )
          ch_loci = (
              (slot_audit or {}).get("actually_changed_loci")
              or prop_meta.get("edited_loci")
              or []
          )
          proposer_call = {
              "call_tag": f"propose:{parent_ver}->{cand_ver}",
              "tier": "proposer",
              "model_name": "(saved round artifact)",
              "key_slot_id": "artifact",
              "prompt_tokens": 0,
              "thoughts_tokens": 0,
              "completion_tokens": 0,
              "total_tokens": 0,
              "latency_ms": 0.0,
              "reconstructed": True,
              "request_messages": [{
                  "index": 0,
                  "role": "user",
                  "content": f"[Proposer Round {round_num} ({parent_ver} -> {cand_ver}) — full live prompt/response capture enabled for all new rounds]",
              }],
              "response_text": json.dumps(
                  {
                      "mutation_summary": mut_summary,
                      "edited_loci": ch_loci,
                  },
                  indent=2,
              )
              + (f"\n\n--- UNIFIED DIFF ---\n{patch_txt}" if patch_txt else ""),
          }
          if proposer_call["call_tag"] not in meta_by_tag:
            meta_llm_calls.append(proposer_call)

        if (
            critic_call is None
            and cand_ver
            and isinstance(slot_audit, dict)
            and slot_audit.get("leakage_reasons")
        ):
          critic_call = {
              "call_tag": f"critic:{cand_ver}",
              "tier": "critic",
              "model_name": "(saved round artifact)",
              "key_slot_id": "artifact",
              "prompt_tokens": 0,
              "thoughts_tokens": 0,
              "completion_tokens": 0,
              "total_tokens": 0,
              "latency_ms": 0.0,
              "reconstructed": True,
              "request_messages": [{
                  "index": 0,
                  "role": "user",
                  "content": f"[Pre-Rollout Leakage Critic audit of {cand_ver} diff vs evolve tasks]",
              }],
              "response_text": json.dumps(
                  {
                      "leakage_score": slot_audit.get("leakage_score", 0.0),
                      "reasons": slot_audit.get("leakage_reasons", ""),
                  },
                  indent=2,
              ),
          }
          if critic_call["call_tag"] not in meta_by_tag:
            meta_llm_calls.append(critic_call)

        slots.append({
            "slot_name": slot_dir.name,
            "candidate_version": cand_ver,
            "parent_version": parent_ver,
            "state_meta": s_meta,
            "audit_entry": slot_audit or {},
            "proposer_call": proposer_call,
            "critic_call": critic_call,
            "pruner_calls": pruner_calls,
            "diff_patch": patch_txt,
            "editable_files": _collect_editable_files(slot_dir / "editable"),
        })
      round_patches.append({
          "round_dir": r_dir.name,
          "round_num": round_num,
          "report_markdown": report_md,
          "analyst_diagnosis": analyst_obj.get("diagnosis") or {},
          "analyst_call": analyst_call,
          "slots": slots,
      })

  # Blind test report & patch if present
  blind_eval: dict[str, Any] = {}
  blind_dir = exp_dir / "blind_test_eval"
  if blind_dir.is_dir():
    rep = blind_dir / "comparison_report.md"
    pat = blind_dir / "champion_vs_base.patch"
    blind_eval = {
        "report_markdown": (
            rep.read_text(encoding="utf-8", errors="replace")
            if rep.is_file()
            else ""
        ),
        "champion_vs_base_patch": (
            pat.read_text(encoding="utf-8", errors="replace")
            if pat.is_file()
            else ""
        ),
    }

  raw_tier_usage = (
      telem.get("model_tier_usage")
      or manifest.get("model_tier_usage")
      or {}
  )
  model_tier_usage = dict(raw_tier_usage)
  raw_by_tier = raw_tier_usage.get("by_tier")
  if isinstance(raw_by_tier, dict):
    norm_by_tier: dict[str, dict[str, Any]] = {}
    for raw_k, info in raw_by_tier.items():
      if not isinstance(info, dict):
        continue
      nk = _norm_tier(raw_k)
      if nk not in norm_by_tier:
        norm_by_tier[nk] = {
            "model_name": info.get("model_name", ""),
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "thoughts_tokens": 0,
            "total_tokens": 0,
        }
      elif info.get("model_name"):
        norm_by_tier[nk]["model_name"] = info["model_name"]
      for field_k in (
          "calls",
          "prompt_tokens",
          "completion_tokens",
          "thoughts_tokens",
          "total_tokens",
      ):
        norm_by_tier[nk][field_k] += int(info.get(field_k, 0) or 0)
    model_tier_usage["by_tier"] = norm_by_tier

  return {
      "experiment_name": exp_dir.name,
      "repo_root": str(repo_root),
      "trials": trials,
      "audit_log": audit_log,
      "round_patches": round_patches,
      "blind_eval": blind_eval,
      "test_summary": telem.get("test_summary") or manifest.get("test_summary") or {},
      "model_tier_usage": model_tier_usage,
      "meta_llm_calls": meta_llm_calls,
      "all_call_summaries": all_call_summaries,
  }


def build_trajectory_payload(
    experiments_root: Path, repo_root: Path, rel_traj_path: str
) -> dict[str, Any]:
  """Loads a single `trajectory.json` and enriches it with task & editable files."""
  traj_file = _safe_resolve_under(experiments_root, rel_traj_path)
  if not traj_file.is_file():
    raise FileNotFoundError(f"Trajectory file not found: {rel_traj_path}")

  rec = load_trajectory_record(traj_file)
  if rec is None:
    raise ValueError(f"Invalid trajectory JSON: {rel_traj_path}")

  data = rec.to_dict()
  trial_dir = traj_file.parent
  exp_dir = trial_dir.parents[2] if len(trial_dir.parents) >= 3 else trial_dir

  # Attach `verifier_failure.log` if `verifier_full_log` was empty on an older run
  vf_path = trial_dir / "verifier_failure.log"
  if not data.get("verifier_full_log") and vf_path.is_file():
    data["verifier_full_log"] = vf_path.read_text(
        encoding="utf-8", errors="replace"
    )

  # Enrich task instruction & metadata from disk if missing on older cached runs
  disk_task = _find_task_files_on_disk(repo_root, rec.task_id)
  if not data.get("instruction") and disk_task["instruction"]:
    data["instruction"] = disk_task["instruction"]
  if not data.get("task_meta") and disk_task["task_json"]:
    data["task_meta"] = disk_task["task_json"]

  # Backfill trial `llm_calls` from experiment-level `llm_calls.jsonl` if older run
  if not data.get("llm_calls") and (exp_dir / "llm_calls.jsonl").is_file():
    prefix_rollout = f"rollout:{rec.task_id}:t2:s{rec.seed}:"
    prefix_sum = f"summarize:{rec.task_id}:"
    matched = [
        c
        for c in _read_jsonl_safe(exp_dir / "llm_calls.jsonl")
        if str(c.get("call_tag", "")).startswith((prefix_rollout, prefix_sum))
    ]
    if matched:
      data["llm_calls"] = matched

  # Attach active editable component files (`1_prompt`..`5_skills`) for this trial's version
  ed_dir = _resolve_editable_dir_for_version(
      exp_dir, repo_root, rec.harness_version, rec.editable_state_meta
  )
  editable_files = _collect_editable_files(ed_dir) if ed_dir else {}

  return {
      "rel_path": rel_traj_path,
      "trajectory_abs_path": str(traj_file),
      "editable_dir": str(ed_dir) if ed_dir else "",
      "editable_files": editable_files,
      "trajectory": data,
  }


def make_request_handler(
    experiments_root: Path, repo_root: Path
) -> type[BaseHTTPRequestHandler]:
  assets_dir = _ui_assets_dir()

  class TelemetryUIHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt: str, *args: Any) -> None:
      # Keep server stdout quiet and clean
      del fmt, args

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
      raw = json.dumps(payload).encode("utf-8")
      try:
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)
      except _CLIENT_DISCONNECT_ERRORS:
        # Browser cancelled an overlapping background poll or tab closed — normal & harmless
        return

    def _send_static(self, rel_asset: str) -> None:
      try:
        asset_path = _safe_resolve_under(assets_dir, rel_asset)
      except ValueError:
        try:
          self.send_error(HTTPStatus.FORBIDDEN)
        except _CLIENT_DISCONNECT_ERRORS:
          pass
        return
      if not asset_path.is_file():
        try:
          self.send_error(HTTPStatus.NOT_FOUND)
        except _CLIENT_DISCONNECT_ERRORS:
          pass
        return
      ctype, _ = mimetypes.guess_type(str(asset_path))
      data = asset_path.read_bytes()
      try:
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8"
        )
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)
      except _CLIENT_DISCONNECT_ERRORS:
        return

    def do_GET(self) -> None:  # noqa: N802
      parsed = urlparse(self.path)
      route = parsed.path
      qs = parse_qs(parsed.query)

      try:
        if route == "/api/health":
          self._send_json({
              "ok": True,
              "experiments_root": str(experiments_root),
              "repo_root": str(repo_root),
          })
          return

        if route == "/api/experiments":
          self._send_json({
              "experiments_root": str(experiments_root),
              "experiments": list_experiments_summary(experiments_root),
          })
          return

        if route == "/api/experiment":
          name = (qs.get("name") or [""])[0].strip()
          if not name:
            self._send_json(
                {"error": "Missing `name` query parameter."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
          detail = build_experiment_detail(experiments_root, repo_root, name)
          self._send_json(detail)
          return

        if route == "/api/trajectory":
          rel_path = (qs.get("path") or [""])[0].strip()
          if not rel_path:
            self._send_json(
                {"error": "Missing `path` query parameter."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
          payload = build_trajectory_payload(
              experiments_root, repo_root, rel_path
          )
          self._send_json(payload)
          return

        if route in ("/", "/index.html"):
          self._send_static("index.html")
          return

        if route.startswith("/static/"):
          self._send_static(route[len("/static/") :])
          return

        self._send_static(route.lstrip("/"))
      except _CLIENT_DISCONNECT_ERRORS:
        return
      except FileNotFoundError as exc:
        self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
      except ValueError as exc:
        self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
      except Exception as exc:
        self._send_json(
            {"error": f"Internal server error: {exc}"},
            status=HTTPStatus.INTERNAL_SERVER_ERROR,
        )

  return TelemetryUIHandler


class QuietThreadingHTTPServer(ThreadingHTTPServer):
  """ThreadingHTTPServer that suppresses harmless browser client-disconnect tracebacks."""

  daemon_threads = True

  def handle_error(self, request: Any, client_address: Any) -> None:
    _, exc, _ = sys.exc_info()
    if isinstance(exc, _CLIENT_DISCONNECT_ERRORS):
      return
    super().handle_error(request, client_address)


def create_ui_server(
    host: str = "0.0.0.0",
    port: int = 8765,
    experiments_dir: Path | None = None,
    repo_root: Path | None = None,
) -> ThreadingHTTPServer:
  resolved_repo = (repo_root or _repo_root()).resolve()
  resolved_exps = (
      experiments_dir or (resolved_repo / "experiments")
  ).resolve()
  resolved_exps.mkdir(parents=True, exist_ok=True)
  handler_cls = make_request_handler(resolved_exps, resolved_repo)
  return QuietThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Launch the RRSI Trajectory & Telemetry Analysis Web UI"
  )
  parser.add_argument("--host", type=str, default="0.0.0.0")
  parser.add_argument("--port", type=int, default=8765)
  parser.add_argument(
      "--experiments-dir",
      type=Path,
      default=None,
      help="Directory containing experiment outputs (default: ./experiments)",
  )
  args = parser.parse_args()

  server = create_ui_server(
      host=args.host,
      port=args.port,
      experiments_dir=args.experiments_dir,
  )
  actual_port = server.server_address[1]
  print("=" * 76, flush=True)
  print(" RRSI Trajectory & Telemetry Inspector UI", flush=True)
  print(f" Listening on : http://{args.host}:{actual_port}", flush=True)
  print(
      f" Experiments  : {(args.experiments_dir or (_repo_root() / 'experiments')).resolve()}",
      flush=True,
  )
  print("=" * 76, flush=True)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    server.server_close()


if __name__ == "__main__":
  main()
