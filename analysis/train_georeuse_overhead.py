"""Fit an offline predictor of GeoReuse's before-get-action wrapper cost."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/remote/stage1-official-georeuse-paired-20261003-host80-gpu0-min23g-selection-opt"
RUNS = ROOT / "runs"
CASES = {7: (1, 2), 11: (4, 7), 13: (9, 10)}
FEATURES = ("log_prev_wrapper", "log_prev_capture", "log_prev_join", "log_prev_action")
TIMINGS = (
    "before_get_action_ms",
    "capture_frames_ms",
    "geometry_join_ms",
    "model_action_ms",
)
RIDGE_PENALTY = 1.0


def read_pinned(path: Path, pins: dict[str, str]) -> bytes:
    data = path.read_bytes()
    pins[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return data


def load_samples(pins: dict[str, str]) -> dict[int, list[tuple[int, list[float], float]]]:
    if read_pinned(SOURCE / "exit_code.txt", pins).strip() != b"0":
        raise ValueError("Expected a completed profiling batch")
    samples = {seed: [] for seed in CASES}
    for seed, case_ids in CASES.items():
        for case_id in case_ids:
            case = SOURCE / f"case-{case_id:02d}-georeuse-seed-{seed}"
            manifest = json.loads(read_pinned(case / "query_timing.manifest.json", pins))
            if (manifest["label"], manifest["seed"], manifest["tasks"]) != (
                "georeuse", seed, [0, 1, 2, 9]
            ):
                raise ValueError(f"Unexpected case identity in {case}")
            query = [
                json.loads(line)
                for line in read_pinned(case / "query_timing.jsonl", pins).splitlines()
            ]
            timing = [
                json.loads(line)
                for line in read_pinned(
                    case / "vla_cache_geometry_timing_trace.jsonl", pins
                ).splitlines()
            ]
            task_order = list(dict.fromkeys(row["task_id"] for row in query))
            if task_order != manifest["tasks"]:
                raise ValueError(f"Unexpected query task order in {case}")
            task_counts = dict.fromkeys(task_order, 0)
            previous_task_rank = 0
            for index, (q, t) in enumerate(zip(query, timing, strict=True)):
                task = q["task_id"]
                rank = task_order.index(task)
                local_index = task_counts[task]
                if (
                    q["process_query_index"] != index
                    or q["task_query_index"] != local_index
                    or t["query_index"] != local_index
                    or rank < previous_task_rank
                    or q["excluded_warmup"] is not (index < 3 or local_index < 2)
                ):
                    raise ValueError(f"Unaligned timing traces in {case}")
                task_counts[task] += 1
                previous_task_rank = rank
                if q["excluded_warmup"]:
                    continue
                previous = query[index - 1]
                if (
                    index < 1
                    or previous["task_id"] != q["task_id"]
                    or previous["task_query_index"] + 1 != q["task_query_index"]
                ):
                    raise ValueError(f"Warm query has no within-episode predecessor in {case}")
                previous_timing = timing[index - 1]["timing_ms"]
                features = [float(previous_timing[key]) for key in TIMINGS]
                target = float(t["timing_ms"][TIMINGS[0]])
                if any(value <= 0 or not math.isfinite(value) for value in [*features, target]):
                    raise ValueError(f"Invalid timing in {case}")
                samples[seed].append((q["task_id"], features, target))
    return samples


def score(actual: np.ndarray, predicted: np.ndarray, tasks: np.ndarray) -> dict:
    errors = np.abs(predicted - actual)
    per_task = {
        str(task): {"queries": int(mask.sum()), "mae_ms": float(errors[mask].mean())}
        for task in (0, 1, 2, 9)
        if (mask := tasks == task).any()
    }
    return {
        "mae_ms": float(errors.mean()),
        "p95_abs_error_ms": float(np.quantile(errors, 0.95)),
        "task_balanced_mae_ms": float(np.mean([row["mae_ms"] for row in per_task.values()])),
        "by_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory inside project runs/")
    args = parser.parse_args()
    output = args.output.resolve()
    if RUNS.resolve() not in output.parents:
        parser.error("output must be inside project runs/")
    pins: dict[str, str] = {}
    read_pinned(Path(__file__).resolve(), pins)
    samples = load_samples(pins)
    _, train_features, train_targets = zip(*(samples[7] + samples[11]), strict=True)
    tasks, test_features, test_targets = zip(*samples[13], strict=True)
    train_x = np.log(train_features)
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1
    train_x = (train_x - center) / scale
    train_y = np.log(train_targets)
    intercept = float(train_y.mean())
    coefficient = np.linalg.solve(
        train_x.T @ train_x + RIDGE_PENALTY * np.eye(len(FEATURES)),
        train_x.T @ (train_y - intercept),
    )
    test_x = (np.log(test_features) - center) / scale
    predictions = {
        "ridge": np.exp(intercept + test_x @ coefficient),
        "previous_query": np.asarray(test_features)[:, 0],
        "training_median": np.full(len(tasks), np.median(train_targets)),
    }
    weights = {
        "features": FEATURES,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "intercept": intercept,
        "coefficient": coefficient.tolist(),
        "ridge_penalty": RIDGE_PENALTY,
        "numpy_version": np.__version__,
    }
    metrics = {
        "scope": "Retrospective instrumented wrapper-cost prediction. No live scheduler or rollout.",
        "fit_seeds": [7, 11],
        "holdout_seed": 13,
        "samples_by_seed": {seed: len(rows) for seed, rows in samples.items()},
        "fit_query_count": len(train_targets),
        "holdout_query_count": len(test_targets),
        "holdout": {
            name: score(np.asarray(test_targets), values, np.asarray(tasks))
            for name, values in predictions.items()
        },
        "input_sha256": pins,
    }
    output.mkdir()
    for name, payload in (("weights", weights), ("metrics", metrics)):
        (output / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value for key, value in metrics.items() if key != "input_sha256"}, indent=2))


if __name__ == "__main__":
    main()
