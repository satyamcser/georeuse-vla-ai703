"""Audit saved baseline evidence without importing any model or renderer."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path

from analysis.preserve_decoder_evidence import REMOTE, SSH

PILOT = "stage0-openvla-vla-cache-paired-subset"
MANIFEST = "tasks-0+1+2-seeds-7+13-trials-1-20260929T041352Z"
METADATA = {"local_log_dir", "run_id_note", "use_vla_cache", "seed"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_run(remote_path, mirror):
    path = Path(remote_path)
    if ".." in path.parts or not path.is_relative_to(REMOTE / "runs"):
        raise ValueError("Run outside authorized project")
    target = mirror / path.relative_to(REMOTE / "runs")
    if not target.resolve().is_relative_to(mirror.resolve()):
        raise ValueError("Run escapes mirror")
    return target


def validate_summary(summary, manifest, log):
    config = summary["config"]
    cache = {"with-cache": True, "without-cache": False}[manifest["mode"]]
    tasks = [int(t) for t in manifest["task_ids"].split(",")]
    trials = manifest["trials"]
    if len(set(tasks)) != len(tasks) or trials <= 0:
        raise ValueError("Invalid task/trial coverage")
    if summary["use_vla_cache"] is not cache or config["use_vla_cache"] is not cache:
        raise ValueError("Mode mismatch")
    if summary["task_ids"] != tasks or config["seed"] != manifest["seed"]:
        raise ValueError("Task/seed mismatch")
    if (
        summary["num_trials_per_task"] != trials
        or config["num_trials_per_task"] != trials
    ):
        raise ValueError("Trial mismatch")
    if summary["task_suite_name"] != config["task_suite_name"]:
        raise ValueError("Suite mismatch")
    outcomes = re.findall(r"^Success: (True|False)$", log, re.MULTILINE)
    completed = [
        int(n)
        for n in re.findall(r"^# episodes completed so far: (\d+)$", log, re.MULTILINE)
    ]
    successes = outcomes.count("True")
    episodes = len(tasks) * trials
    if len(outcomes) != episodes or completed != list(range(1, episodes + 1)):
        raise ValueError("Incomplete/duplicate raw episode records")
    if summary["total_episodes"] != episodes or summary["total_successes"] != successes:
        raise ValueError("Raw outcomes and summary disagree")
    if summary["success_rate"] != successes / episodes:
        raise ValueError("Success rate mismatch")
    return {
        "mode": manifest["mode"],
        "seed": manifest["seed"],
        "tasks": tasks,
        "trials": trials,
        "episodes": episodes,
        "successes": successes,
        "outcomes_in_task_order": outcomes,
        "temporal_protocol_recorded": config.get("temporal_frame_protocol"),
        "initial_states_path": config["initial_states_path"],
        "matched_settings": {k: v for k, v in config.items() if k not in METADATA},
    }


def pilot_audit(mirror):
    root = mirror / PILOT
    manifest_path = root / MANIFEST / "paired_subset_manifest.jsonl"
    manifests = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    rows = []
    seen = set()
    for entry in manifests:
        key = (entry["mode"], entry["seed"])
        if key in seen:
            raise ValueError("Duplicate paired condition")
        seen.add(key)
        run = local_run(entry["run_dir"], mirror)
        summaries = list(run.glob("logs/*subset-summary.json"))
        if len(summaries) != 1:
            raise ValueError("Expected exactly one raw summary")
        summary = json.loads(summaries[0].read_text())
        raw_log = local_run(summary["local_log_filepath"], mirror)
        if raw_log.parent != run / "logs":
            raise ValueError("Log association mismatch")
        row = validate_summary(summary, entry, raw_log.read_text())
        row["summary_sha256"] = digest(summaries[0])
        row["log_sha256"] = digest(raw_log)
        row["summary"] = str(summaries[0])
        row["egl_destructor_warning"] = (
            "EGL_NOT_INITIALIZED" in (run / "stdout.log").read_text()
        )
        rows.append(row)
    if seen != {(m, s) for m in ("with-cache", "without-cache") for s in (7, 13)}:
        raise ValueError("Missing pilot condition")
    settings = rows[0]["matched_settings"]
    if any(row["matched_settings"] != settings for row in rows):
        raise ValueError("Unmatched pilot settings")
    return {
        "rows": rows,
        "paired_conditions": len(rows),
        "matched_settings": settings,
        "mode_totals": {
            mode: {
                "episodes": sum(r["episodes"] for r in rows if r["mode"] == mode),
                "successes": sum(r["successes"] for r in rows if r["mode"] == mode),
            }
            for mode in ("with-cache", "without-cache")
        },
        "distinct_task_initial_state_indices": [[task, 0] for task in (0, 1, 2)],
        "initial_state_scope": "Pinned DEFAULT selects initial_states[episode_idx]; each run has one trial",
        "exit_status": "No independent process-exit/GPU-release file in pilot mirror",
        "file_hashes": {
            str(p.relative_to(root)): digest(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        },
    }


def inventory(mirror):
    rows, errors = [], []
    for path in sorted(mirror.rglob("*subset-summary.json")):
        try:
            data = json.loads(path.read_text())
            config = data["config"]
            rows.append(
                {
                    "path": str(path.relative_to(mirror)),
                    "sha256": digest(path),
                    "use_vla_cache": data["use_vla_cache"],
                    "episodes": data["total_episodes"],
                    "successes": data["total_successes"],
                    "tasks": data["task_ids"],
                    "seed": config["seed"],
                    "protocol": config.get("temporal_frame_protocol"),
                }
            )
        except (ValueError, KeyError) as error:
            errors.append({"path": str(path), "error": str(error)})
    return {"summary_count": len(rows), "summaries": rows, "errors": errors}


def remote_inventory():
    code = (
        "import pathlib,json,hashlib; "
        f"r=pathlib.Path({str(REMOTE / 'runs')!r}); out=[]; errors=[]; "
        "files=sorted(r.rglob('*subset-summary.json'))\n"
        "for p in files:\n"
        " try:\n"
        "  b=p.read_bytes(); d=json.loads(b); c=d['config']; "
        "out.append(dict(path=str(p.relative_to(r)),sha256=hashlib.sha256(b).hexdigest(),"
        "use_vla_cache=d['use_vla_cache'],episodes=d['total_episodes'],successes=d['total_successes'],"
        "tasks=d['task_ids'],seed=c['seed'],protocol=c.get('temporal_frame_protocol')))\n"
        " except Exception as e: errors.append(dict(path=str(p),error=str(e)))\n"
        "print(json.dumps(dict(summary_count=len(files),summaries=out,errors=errors)))"
    )
    command = (
        "env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "
        "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        f"TMPDIR={REMOTE}/tmp PYTHONPYCACHEPREFIX={REMOTE}/cache/pycache "
        f"XDG_CACHE_HOME={REMOTE}/cache/xdg "
        f"{REMOTE}/envs/micromamba/envs/openvla-oft-vla-cache/bin/python -c "
        + shlex.quote(code)
    )
    return json.loads(
        subprocess.run(
            SSH + [command], capture_output=True, check=True, timeout=180
        ).stdout
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, default=Path("artifacts/remote"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-remote", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite evidence")
    report = {
        "pilot": pilot_audit(args.mirror),
        "local_inventory": inventory(args.mirror),
    }
    if args.check_remote:
        remote = remote_inventory()
        local = {r["path"]: r for r in report["local_inventory"]["summaries"]}
        full = [r for r in remote["summaries"] if r["use_vla_cache"] is False]
        remote["full_inference_local_hash_matches"] = [
            {"path": r["path"], "exact": r == local.get(r["path"])} for r in full
        ]
        report["remote_inventory"] = remote
    report["stage1_exit_certified"] = False
    report["acceptance_blockers"] = [
        "Full-inference saved coverage is limited to tasks 0,1,2 and initial-state index 0",
        "No declared numerical reproduction tolerance/reference target in immutable spec",
        "Faithful upstream and corrected cache-epoch comparisons must remain separate",
        "No matched full-suite full-inference/cache latency distribution in existing evidence",
    ]
    report["analyzer_sha256"] = digest(Path(__file__))
    with args.output.open("x") as sink:
        json.dump(report, sink, indent=2, sort_keys=True)
        sink.write("\n")
    print(
        json.dumps(
            {"pilot": report["pilot"]["mode_totals"], "stage1_exit_certified": False}
        )
    )


if __name__ == "__main__":
    main()
