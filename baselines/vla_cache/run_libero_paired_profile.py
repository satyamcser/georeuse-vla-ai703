#!/usr/bin/env python3
"""Record synchronized full get_action latency around the existing evaluator."""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def cuda_memory_summary(cuda, *, completed: bool, elapsed_seconds: float) -> dict:
    """Read allocator peaks after evaluation, outside all timed action queries."""
    payload = {"completed": completed, "runner_elapsed_seconds": elapsed_seconds}
    if cuda.is_initialized():
        free, total = cuda.mem_get_info()
        payload.update({
            "peak_allocated_bytes": cuda.max_memory_allocated(),
            "peak_reserved_bytes": cuda.max_memory_reserved(),
            "free_bytes_at_end": free, "total_bytes": total,
            "scope": "PyTorch allocator peaks; final free memory includes other CUDA allocations.",
        })
    return payload


class QueryTimingRecorder:
    """Keep startup queries in the trace while labeling the predefined exclusions."""

    def __init__(self, sink, synchronize, *, clock=time.perf_counter_ns):
        self.sink = sink
        self.synchronize = synchronize
        self.clock = clock
        self.task_id = None
        self.task_query_index = 0
        self.process_query_index = 0

    def start_task(self, task_id: int) -> None:
        self.task_id = task_id
        self.task_query_index = 0

    def wrap(self, function):
        @functools.wraps(function)
        def timed(*args, **kwargs):
            if self.task_id is None:
                raise RuntimeError("Query timing requires a task context")
            self.synchronize()
            started = self.clock()
            result = function(*args, **kwargs)
            self.synchronize()
            elapsed_ms = (self.clock() - started) / 1_000_000.0
            row = {
                "task_id": self.task_id,
                "task_query_index": self.task_query_index,
                "process_query_index": self.process_query_index,
                "elapsed_ms": elapsed_ms,
                "excluded_warmup": (
                    self.process_query_index < 3 or self.task_query_index < 2
                ),
            }
            self.sink.write(json.dumps(row) + "\n")
            self.task_query_index += 1
            self.process_query_index += 1
            return result

        return timed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile-label", choices=("official", "georeuse"), required=True)
    parser.add_argument("--query-timing-path", type=Path, required=True)
    parser.add_argument("--require-idle-gpu", action="store_true")
    args, eval_args = parser.parse_known_args()
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from baselines.vla_cache import run_libero_subset_eval as runner

    sys.argv = [sys.argv[0], *eval_args]
    cfg = runner.parse_args()
    project_root = Path("/rhome/satyam/projects/georeuse-vla").resolve()
    if not args.query_timing_path.resolve().is_relative_to(project_root):
        parser.error("GPU profile outputs must be inside the GeoReuse server project")
    if cfg.num_trials_per_task != 1:
        parser.error("The paired timing protocol requires one trial per task")
    expected_mode = "off" if args.profile_label == "official" else (
        "kv-transport-inline-filter-dynamic-wrist-risk"
    )
    if cfg.georeuse_cache_mode != expected_mode:
        parser.error("Profile label and cache mode do not match")
    if not cfg.use_vla_cache:
        parser.error("Both profile conditions must enable official VLA-Cache")
    sys.path.insert(0, str(cfg.openvla_oft_dir.resolve()))
    import torch

    if args.require_idle_gpu:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.isdigit():
            parser.error("Idle checking requires exactly one physical GPU index")
        uuid = subprocess.check_output([
            "nvidia-smi", "-i", visible, "--query-gpu=uuid", "--format=csv,noheader",
        ], text=True, timeout=10).strip()
        apps = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
        ], text=True, timeout=10)
        for row in csv.reader(apps.splitlines(), skipinitialspace=True):
            if row and row[0] == uuid and int(row[1]) != os.getpid():
                raise RuntimeError("Selected GPU acquired another process; profile deferred")
        # Register our own context before slow upstream imports and checkpoint loading.
        torch.cuda.init()

    upstream = runner._import_upstream(cfg)

    args.query_timing_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "label": args.profile_label, "seed": cfg.seed, "tasks": cfg.task_ids,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "mode": cfg.georeuse_cache_mode,
        "temporal_frame_protocol": cfg.temporal_frame_protocol,
        "cache_slot_trace": (str(cfg.cache_slot_trace.resolve())
                             if cfg.cache_slot_trace is not None else None),
        "vision_boundary_trace": (str(cfg.vision_boundary_trace.resolve())
                                  if cfg.vision_boundary_trace is not None else None),
        "decoder_boundary_trace": (str(cfg.decoder_boundary_trace.resolve())
                                   if cfg.decoder_boundary_trace is not None else None),
        "frame_coherence_trace": (str(cfg.frame_coherence_trace.resolve())
                                  if cfg.frame_coherence_trace is not None else None),
        "sensor_origin_trace": (str(cfg.sensor_origin_trace.resolve())
                                if cfg.sensor_origin_trace is not None else None),
        "temporal_frame_trace": (str(cfg.temporal_frame_trace.resolve())
                                 if cfg.temporal_frame_trace is not None else None),
        "warmup_rule": "Exclude first 3 process queries and first 2 queries of each task.",
        "scope": "CUDA-synchronized full get_action wall time, including geometry and "
        "the existing trace work; excludes the additional timing-record write.",
        "transport_source_sha256": hashlib.sha256(
            (repo_root / "georeuse/transport/geometric_plan.py").read_bytes()
        ).hexdigest(),
    }
    args.query_timing_path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    with args.query_timing_path.open("x", encoding="utf-8") as sink:
        recorder = QueryTimingRecorder(sink, torch.cuda.synchronize)
        original_initialize = upstream.initialize_model
        original_run_task = upstream.run_task

        def initialize_model(*positional, **keyword):
            result = original_initialize(*positional, **keyword)
            # The evaluator has installed its geometry wrapper before initialization.
            upstream.get_action = recorder.wrap(upstream.get_action)
            return result

        def run_task(*positional, **keyword):
            task_id = positional[2] if len(positional) > 2 else keyword["task_id"]
            recorder.start_task(int(task_id))
            return original_run_task(*positional, **keyword)

        upstream.initialize_model = initialize_model
        upstream.run_task = run_task
        completed = False
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            result = runner.main()
            completed = result in (None, 0)
            return result
        finally:
            upstream.initialize_model = original_initialize
            upstream.run_task = original_run_task
            args.query_timing_path.with_suffix(".memory.json").write_text(
                json.dumps(cuda_memory_summary(
                    torch.cuda, completed=completed,
                    elapsed_seconds=time.perf_counter() - started,
                ), indent=2) + "\n"
            )


if __name__ == "__main__":
    raise SystemExit(main())
