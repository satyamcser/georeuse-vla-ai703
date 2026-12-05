"""Validate opt-in baseline query traces; never certify benchmark acceptance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERY_FIELDS = {
    "kind",
    "label",
    "task_id",
    "seed",
    "episode_call_index",
    "initial_state_index",
    "initial_state",
    "process_query_index",
    "task_query_index",
    "episode_query_index",
    "excluded_warmup",
    "elapsed_ms",
    "succeeded",
    "error_type",
    "association_known",
    "timing_valid",
}
EPISODE_FIELDS = {
    "kind",
    "label",
    "task_id",
    "seed",
    "episode_call_index",
    "initial_state_index",
    "initial_state",
    "known",
    "query_index",
    "success",
    "raised",
}
STATUS_FIELDS = {
    "kind",
    "label",
    "valid",
    "errors",
    "process_queries",
    "source_pins",
    "closed",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_fingerprint(value):
    require(isinstance(value, dict), "State fingerprint must be an object")
    require(
        set(value) == {"shape", "dtype", "sha256"}, "Unsupported fingerprint schema"
    )
    require(
        isinstance(value["shape"], list)
        and len(value["shape"]) == 1
        and integer(value["shape"][0], minimum=1),
        "State fingerprint must describe a nonempty vector",
    )
    require(
        isinstance(value["dtype"], str) and bool(value["dtype"]), "Missing state dtype"
    )
    require(sha256(value["sha256"]), "Invalid state digest")


def latency_summary(values):
    """Linear-interpolated empirical quantiles, with explicit empty denominators."""
    ordered = sorted(values)
    result = {
        "queries": len(ordered),
        "mean_ms": statistics.mean(ordered) if ordered else None,
    }
    for percentile in (50, 95, 99):
        value = None
        if ordered:
            position = (len(ordered) - 1) * percentile / 100
            lo, hi = math.floor(position), math.ceil(position)
            value = ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)
        result[f"p{percentile}_ms"] = value
    return result


def validate_trace(rows, case, expected_sources, expected_states):
    """Reject incomplete/unknown traces rather than silently filtering bad rows.

    State/source pins are supplied independently by the caller, not inferred
    from trace rows. Consistency does not prove that a saved trace is authentic.
    """
    require(isinstance(case, dict), "Case must be an object")
    label, seed = case.get("label"), case.get("seed")
    require(
        label in ("full-inference", "cache") and integer(seed),
        "Unsupported case label/seed",
    )
    require(type(case.get("use_vla_cache")) is bool, "Case cache flag must be Boolean")
    require(case["use_vla_cache"] == (label == "cache"), "Case label/cache mismatch")
    require(
        case.get("temporal_frame_protocol") == "faithful-upstream",
        "Unsupported temporal protocol",
    )
    require(case.get("georeuse_cache_mode") == "off", "Intervention is not a baseline")
    tasks = case.get("task_ids")
    count = case.get("num_trials_per_task")
    require(
        isinstance(tasks, list)
        and bool(tasks)
        and all(integer(task) for task in tasks)
        and len(set(tasks)) == len(tasks),
        "Task list must be unique nonnegative integers",
    )
    require(integer(count, minimum=1), "Invalid trial count")
    indices = case.get("initial_state_indices")
    require(
        isinstance(indices, list)
        and all(integer(index) for index in indices)
        and indices == list(range(count)),
        "DEFAULT state indices must be consecutive from zero",
    )
    require(
        case.get("episode_records") == len(tasks) * count
        and integer(case.get("episode_records")),
        "Case episode denominator mismatch",
    )
    require(
        isinstance(expected_sources, dict)
        and bool(expected_sources)
        and all(
            isinstance(path, str) and Path(path).is_absolute() and sha256(digest)
            for path, digest in expected_sources.items()
        ),
        "Independent loaded-source pins are required",
    )
    require(
        isinstance(expected_states, dict)
        and set(expected_states) == {str(t) for t in tasks},
        "Independent task/state pins are required",
    )
    for task in tasks:
        states = expected_states[str(task)]
        require(
            isinstance(states, list) and len(states) == count,
            "State pin count mismatch",
        )
        for fingerprint in states:
            validate_fingerprint(fingerprint)
        require(
            len({json.dumps(fp, sort_keys=True) for fp in states}) == count,
            "State indices must have unique vector fingerprints within a task",
        )

    require(isinstance(rows, list) and bool(rows), "Empty trace")
    require(all(isinstance(row, dict) for row in rows), "Trace rows must be objects")
    status = rows[-1]
    require(
        set(status) == STATUS_FIELDS and status.get("kind") == "timing_status",
        "Missing terminal timing status",
    )
    require(
        status["valid"] is True and status["closed"] is True and status["errors"] == [],
        "Terminal timing status is invalid or unclosed",
    )
    require(
        status["label"] == label and status["source_pins"] == expected_sources,
        "Terminal label/source pins mismatch",
    )
    require(
        integer(status["process_queries"], minimum=1), "Invalid terminal query count"
    )

    planned = [(task, index) for task in tasks for index in indices]
    episode_cursor = 0
    process_queries = 0
    task_queries = dict.fromkeys(tasks, 0)
    pending = []
    all_latencies, warmed_latencies, episodes = [], [], []
    for row in rows[:-1]:
        kind = row.get("kind")
        require(kind in ("query", "episode_end"), "Unknown/interleaved trace row kind")
        require(
            set(row) == (QUERY_FIELDS if kind == "query" else EPISODE_FIELDS),
            "Unsupported trace row schema",
        )
        require(
            episode_cursor < len(planned), "Extra episode/query after planned coverage"
        )
        task, index = planned[episode_cursor]
        for field, expected in (
            ("task_id", task),
            ("seed", seed),
            ("episode_call_index", index),
            ("initial_state_index", index),
        ):
            require(
                integer(row[field]) and row[field] == expected,
                f"Invalid {field} or episode order",
            )
        require(row["label"] == label, "Row condition mismatch")
        validate_fingerprint(row["initial_state"])
        require(
            row["initial_state"] == expected_states[str(task)][index],
            "Original state fingerprint mismatch",
        )
        if kind == "query":
            for field, expected in (
                ("process_query_index", process_queries),
                ("task_query_index", task_queries[task]),
                ("episode_query_index", len(pending)),
            ):
                require(
                    integer(row[field]) and row[field] == expected, f"Invalid {field}"
                )
            require(
                row["association_known"] is True
                and row["timing_valid"] is True
                and row["succeeded"] is True
                and row["error_type"] is None,
                "Unknown/failed query is not acceptable timing evidence",
            )
            latency = row["elapsed_ms"]
            require(
                type(latency) in (int, float)
                and math.isfinite(latency)
                and latency > 0,
                "Query latency must be finite and positive",
            )
            excluded = process_queries < 3 or task_queries[task] < 2
            require(
                type(row["excluded_warmup"]) is bool
                and row["excluded_warmup"] == excluded,
                "Warmup exclusion mismatch",
            )
            pending.append((latency, excluded))
            all_latencies.append(latency)
            if not excluded:
                warmed_latencies.append(latency)
            process_queries += 1
            task_queries[task] += 1
        else:
            require(
                row["known"] is True
                and row["raised"] is False
                and type(row["success"]) is bool,
                "Unknown or interrupted episode",
            )
            require(
                integer(row["query_index"]) and row["query_index"] == len(pending),
                "Episode query denominator mismatch",
            )
            episodes.append(
                {
                    "task_id": task,
                    "seed": seed,
                    "initial_state_index": index,
                    "initial_state": dict(
                        row["initial_state"], shape=list(row["initial_state"]["shape"])
                    ),
                    "success": row["success"],
                    "all_queries": latency_summary([latency for latency, _ in pending]),
                    "warmed_queries": latency_summary(
                        [latency for latency, excluded in pending if not excluded]
                    ),
                }
            )
            pending = []
            episode_cursor += 1
    require(
        not pending and episode_cursor == len(planned),
        "Missing episode completion/coverage",
    )
    require(
        process_queries == status["process_queries"],
        "Terminal query denominator mismatch",
    )
    return {
        "trace_contract_valid": True,
        "stage1_exit_certified": False,
        "scope": "trace_consistency_only_not_formal_reproduction",
        "label": label,
        "seed": seed,
        "episodes": episodes,
        "episode_records": len(episodes),
        "successes": sum(episode["success"] for episode in episodes),
        "unique_task_initial_state_indices": len(planned),
        "all_queries": latency_summary(all_latencies),
        "warmed_queries": latency_summary(warmed_latencies),
        "excluded_warmup_queries": len(all_latencies) - len(warmed_latencies),
        "source_pins": dict(expected_sources),
        "limitations": [
            "Queries/seed repeats are not independent quality trials; no confidence interval or parity claim",
            "Zero-query episodes retain their success/failure denominator and empty timing distribution",
            "Elapsed time is synchronized get_action only, not episode/control-step latency",
            "Source/state fingerprints validate consistency, not saved-trace authenticity or simulator reset state",
            "No same-physical-GPU pairing or speedup established by this single-case report",
        ],
    }


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON object key")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON numeric constant: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "case", "source-pins", "state-pins", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.output.resolve().is_relative_to(ROOT):
        parser.error("Output must remain under the local GeoReuse project")
    raw = {
        name: path.read_bytes()
        for name, path in (
            ("trace", args.trace),
            ("case", args.case),
            ("source_pins", args.source_pins),
            ("state_pins", args.state_pins),
        )
    }
    exit_code = 0
    try:
        rows = [strict_json(line) for line in raw["trace"].decode().splitlines()]
        report = validate_trace(
            rows,
            strict_json(raw["case"]),
            strict_json(raw["source_pins"]),
            strict_json(raw["state_pins"]),
        )
    except (ValueError, TypeError, KeyError, UnicodeError) as error:
        report = {
            "trace_contract_valid": False,
            "stage1_exit_certified": False,
            "error": str(error),
        }
        exit_code = 1
    report["input_sha256"] = {
        name: hashlib.sha256(value).hexdigest() for name, value in raw.items()
    }
    with args.output.open("x") as sink:
        json.dump(report, sink, indent=2, allow_nan=False)
        sink.write("\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
