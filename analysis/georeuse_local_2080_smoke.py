"""Replay saved geometry and cache moves on the local RTX 2080 Ti."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch

from analysis import kv_batched_copy_probe as kv
from analysis.geometry_defer_saved_replay import ROOT, RUN, load_queries, replay
from analysis.stage1_decoder_control_report import verified_tensors

DECODER = ROOT / "artifacts/remote/stage1-decoder-boundary-20261004-host81-gpu1-1710"
TENSOR_SHA256 = "d405a023ee45a5547fa066c92d0b65646a4f560e458eb34a6802d4c612c079f1"
QUERY = 2
START_LAYER = 2
WARMUP_PAIRS = 6
MEASURED_PAIRS = 12


def summarize(reference, candidate):
    def describe(samples):
        return {"median_ms": statistics.median(samples), "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
                "samples_ms": samples}

    return {
        "reference": describe(reference), "candidate": describe(candidate),
        "median_paired_delta_ms": statistics.median(b - a for a, b in zip(reference, candidate, strict=True)),
    }


def paired_time(calls, *, prepare=lambda: None, synchronize=lambda: None, divisor=1):
    samples = ([], [])
    for index in range(WARMUP_PAIRS + MEASURED_PAIRS):
        for condition in ((0, 1) if index % 2 == 0 else (1, 0)):
            prepare()
            synchronize()
            start = time.perf_counter_ns()
            calls[condition]()
            synchronize()
            if index >= WARMUP_PAIRS:
                samples[condition].append((time.perf_counter_ns() - start) / 1e6 / divisor)
    return summarize(*samples)


def geometry(path):
    queries = load_queries()
    eager, eager_calls = replay(queries, path, defer=False)
    deferred, deferred_calls = replay(queries, path, defer=True)
    if eager != deferred:
        raise ValueError("Saved geometry decisions differ")
    moves = [value for value in eager if isinstance(value, list)]
    if len(moves) != len(queries) or [i for i, row in enumerate(moves) if row] != [QUERY]:
        raise ValueError("Expected the pinned historical move schedule")
    pairs = tuple((move.source_token_id, move.target_token_id) for move in moves[QUERY])
    if len(pairs) != 27:
        raise ValueError("Expected the 27 previously recorded query-two moves")
    results = {
        "source_run": str(RUN.relative_to(ROOT)), "queries": len(queries),
        "selection_decisions": len(eager) - len(queries), "exact_decisions": True,
        "eager_correspondences": eager_calls, "deferred_correspondences": deferred_calls,
        "move_counts": [len(row) for row in moves],
        "timing_ms_per_saved_query": paired_time(
            (lambda: replay(queries, path, defer=False), lambda: replay(queries, path, defer=True)),
            divisor=len(queries),
        ),
    }
    return results, pairs


def local_gpu(uuid):
    def query(*args):
        return subprocess.check_output(("nvidia-smi", *args, "--format=csv,noheader,nounits"),
                                       text=True, timeout=8).strip().splitlines()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or not uuid.startswith("GPU-"):
        raise ValueError("Pin the local GPU by UUID")
    cores, load = len(os.sched_getaffinity(0)), os.getloadavg()[0]
    if load > 0.75 * cores:
        raise ValueError("Local CPU load exceeds the run limit")
    row, = query("-i", uuid, "--query-gpu=uuid,name,memory.free,utilization.gpu")
    actual, name, free, utilization = (field.strip() for field in row.split(","))
    if actual != uuid or "RTX 2080 Ti" not in name or int(free) < 2048:
        raise ValueError("Expected the local RTX 2080 Ti with 2 GiB free")
    occupants = []
    for row in query("--query-compute-apps=gpu_uuid,pid,process_name,used_memory"):
        if not row or row == "No running processes found":
            continue
        device, pid, process, mib = (field.strip() for field in row.split(","))
        if device != uuid or int(pid) == os.getpid():
            continue
        if Path(process).name != "rustdesk" or Path(f"/proc/{pid}").stat().st_uid != os.getuid():
            raise ValueError(f"Unexpected compute occupant on the local GPU: {pid}")
        occupants.append({"pid": int(pid), "name": "rustdesk", "memory_mib": int(mib)})
    return {"uuid": uuid, "name": name, "free_mib": int(free), "utilization": int(utilization),
            "cpu_load": load, "cpu_cores": cores, "desktop_occupants": occupants}


def saved_cache():
    rows = [json.loads(line) for line in (DECODER / "decoder_boundaries.jsonl").read_text().splitlines()]
    row, = (row for row in rows if row.get("query") == QUERY and "tensor_file" in row)
    if row["episode"] != 0 or row["tensor_sha256"] != TENSOR_SHA256:
        raise ValueError("Wrong captured cache input")
    tensors = verified_tensors(DECODER, row)
    return tuple([tensors[f"before_{kind}_{layer}"] for layer in range(3)] for kind in ("key", "value"))


def gpu(pairs):
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    before = local_gpu(uuid)
    torch.cuda.set_per_process_memory_fraction(0.12)
    if torch.cuda.get_device_capability() != (7, 5):
        raise ValueError("Unexpected GPU compute capability")
    torch.cuda.reset_peak_memory_stats()
    parity_cases = kv.check_outputs()
    cpu = saved_cache()
    reference_cpu = tuple([tensor.clone() for tensor in kind] for kind in cpu)
    kv.reference_copy(*reference_cpu, pairs, START_LAYER)
    base = tuple([tensor.to("cuda") for tensor in kind] for kind in cpu)
    work = tuple([tensor.clone() for tensor in kind] for kind in base)

    def transport(operation):
        operation(*work, pairs, START_LAYER)

    def reset():
        for source, target in zip((*base[0], *base[1]), (*work[0], *work[1]), strict=True):
            target.copy_(source)

    operations = (kv.reference_copy, kv.batched_copy)
    for operation in operations:
        reset()
        transport(operation)
        for target, expected in zip((*work[0], *work[1]), (*reference_cpu[0], *reference_cpu[1]), strict=True):
            if not torch.equal(target.cpu().view(torch.int16), expected.view(torch.int16)):
                raise ValueError("Saved-cache transport differs from the CPU reference")
    timing = paired_time(tuple(lambda action=op: transport(action) for op in operations),
                         prepare=reset, synchronize=torch.cuda.synchronize)
    return {
        "before": before, "after": local_gpu(uuid), "synthetic_exact_cases": parity_cases,
        "saved_cache_run": str(DECODER.relative_to(ROOT)), "saved_cache_sha256": TENSOR_SHA256,
        "saved_cache_query": QUERY, "saved_cache_shape": list(cpu[0][0].shape), "saved_cache_layers": 3,
        "copied_layers": 1, "start_layer": START_LAYER, "moves": len(pairs),
        "full_cache_exact_on_both_paths": True, "shared_gpu_copy_timing": timing,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / "runs"):
        parser.error("Output must be in the project runs directory")
    result = {"scope": "Local engineering component smoke on captured inputs without model initialization",
              "pid": os.getpid(), "torch": torch.__version__, "triton": kv.triton.__version__,
              "warmup_pairs": WARMUP_PAIRS, "measured_pairs": MEASURED_PAIRS}
    print(f"runner_pid={os.getpid()}", flush=True)
    with args.output.open("x") as handle:
        try:
            result["geometry"], pairs = geometry(args.output.with_suffix(".unused"))
            result["gpu"] = gpu(pairs)
            result["status"] = "complete"
        except Exception as error:
            result.update(status="failed", error=repr(error))
            raise
        finally:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
