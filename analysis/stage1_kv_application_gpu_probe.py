"""Bounded synthetic KV application diagnosis; production runtime is unchanged."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from analysis.stage1_observation_refresh_probe import require_idle_gpu
from georeuse.cache.kv_transport import CacheTokenMove, apply_dynamic_cache_token_transport

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
CONFIG = ROOT / (
    "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/"
    "src/openvla-oft/checkpoints/openvla-7b-oft-finetuned-libero-spatial/config.json"
)
CUTOFF = datetime(2026, 10, 3, 7, 5, tzinfo=timezone.utc)


def foreign_compute_pids(uuid):
    output = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    return [int(row[1]) for row in csv.reader(output.splitlines(), skipinitialspace=True)
            if row and row[0] == uuid and int(row[1]) != os.getpid()]


def copy_prebuilt_indices(cache, source_index, target_index, start_layer=2):
    """Diagnostic copy-only scope; excludes runtime validation and index creation."""
    if source_index.numel() == 0:
        return
    for key, value in zip(cache.key_cache[start_layer:], cache.value_cache[start_layer:],
                          strict=True):
        source_keys = key.index_select(2, source_index)
        source_values = value.index_select(2, source_index)
        key.index_copy_(2, target_index, source_keys)
        value.index_copy_(2, target_index, source_values)


def verify_snapshot(torch, device):
    moves = (CacheTokenMove(1, 3), CacheTokenMove(3, 1), CacheTokenMove(3, 5))
    base = torch.arange(64, dtype=torch.float32, device=device).reshape(1, 2, 8, 4)
    checked = 0
    for dtype in (torch.float32, torch.bfloat16):
        for strided in (False, True):
            keys = [(base + layer * 100).to(dtype) for layer in range(4)]
            values = [(base + layer * 100 + 10).to(dtype) for layer in range(4)]
            if strided:
                keys = [key.transpose(2, 3).contiguous().transpose(2, 3) for key in keys]
                values = [value.transpose(2, 3).contiguous().transpose(2, 3) for value in values]
            runtime = SimpleNamespace(key_cache=[key.clone() for key in keys],
                                      value_cache=[value.clone() for value in values])
            candidate = SimpleNamespace(key_cache=[key.clone() for key in keys],
                                        value_cache=[value.clone() for value in values])
            source = torch.tensor([1, 3, 3], dtype=torch.long, device=device)
            target = torch.tensor([3, 1, 5], dtype=torch.long, device=device)
            summary = apply_dynamic_cache_token_transport(runtime, moves, start_layer_idx=2)
            copy_prebuilt_indices(candidate, source, target)
            assert summary.applied_move_count == 3 and summary.layer_count == 2
            for old_states, actual_states, candidate_states in (
                (keys, runtime.key_cache, candidate.key_cache),
                (values, runtime.value_cache, candidate.value_cache),
            ):
                for layer, (old, actual, result) in enumerate(
                    zip(old_states, actual_states, candidate_states, strict=True)
                ):
                    expected = old.clone()
                    if layer >= 2:
                        expected.index_copy_(2, target, old.index_select(2, source))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
            checked += 1
    return checked


def sample(torch, function):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    started = time.perf_counter_ns()
    start.record()
    function()
    end.record()
    end.synchronize()
    return {"synchronized_wall_ms": (time.perf_counter_ns() - started) / 1e6,
            "cuda_stream_interval_ms": start.elapsed_time(end)}


def profile_application(torch, cache, path):
    moves = tuple(CacheTokenMove(index, index + 1) for index in range(48))
    for _ in range(5):
        apply_dynamic_cache_token_transport(cache, moves, start_layer_idx=2)
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=True) as profile:
        for _ in range(3):
            with torch.profiler.record_function("georeuse_kv_application"):
                apply_dynamic_cache_token_transport(cache, moves, start_layer_idx=2)
        torch.cuda.synchronize()
    profile.export_chrome_trace(str(path / "application_trace.json"))
    rows = [{"name": item.key, "count": item.count,
             "self_cpu_us": item.self_cpu_time_total, "total_cpu_us": item.cpu_time_total,
             "self_cuda_us": item.self_cuda_time_total, "total_cuda_us": item.cuda_time_total}
            for item in profile.key_averages()]
    return {"profiled_calls": 3, "move_count": 48,
            "top_self_cpu": sorted(rows, key=lambda row: row["self_cpu_us"], reverse=True)[:20],
            "top_self_cuda": sorted(rows, key=lambda row: row["self_cuda_us"], reverse=True)[:20],
            "limitation": "Instrumented diagnostic, not uninstrumented timing. CPU ranges nest "
                          "and include enqueue work; CPU and CUDA totals are not additive."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--approved", action="store_true", required=True)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    if datetime.now(timezone.utc) >= CUTOFF:
        raise RuntimeError("No new tiny GPU checks after 16:05 KST")
    path = args.run_root.resolve()
    if not path.is_relative_to(ROOT / "runs"):
        raise ValueError("Run must stay under the authorized project/runs root")
    path.mkdir(exist_ok=False)
    payload = {"pid": os.getpid(), "status": "initializing", "rows": []}
    output = path / "result.json"
    try:
        uuid = require_idle_gpu()
        payload.update({"gpu_uuid": uuid, "selected_gpu": os.environ["CUDA_VISIBLE_DEVICES"]})
        import torch
        from transformers import LlamaConfig

        config = json.loads(CONFIG.read_text())
        text = LlamaConfig(**config["text_config"])
        shape = (1, text.num_key_value_heads, 605, text.hidden_size // text.num_attention_heads)
        if config["torch_dtype"] != "bfloat16" or text.num_hidden_layers != 32:
            raise ValueError("Verified checkpoint shape/dtype changed")
        device = torch.device("cuda:0")
        payload.update({"torch": torch.__version__, "shape": shape,
                        "layers": text.num_hidden_layers, "start_layer": 2,
                        "dtype": "bfloat16",
                        "snapshot_cases": (None if args.profile_only else
                                           verify_snapshot(torch, device)),
                        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in (CONFIG, Path(__file__),
                                                    Path("georeuse/cache/kv_transport.py"))}})
        cache = SimpleNamespace(
            key_cache=[torch.zeros(shape, dtype=torch.bfloat16, device=device)
                       for _ in range(text.num_hidden_layers)],
            value_cache=[torch.zeros(shape, dtype=torch.bfloat16, device=device)
                         for _ in range(text.num_hidden_layers)],
        )
        payload["cache_storage_mib"] = (
            2 * text.num_hidden_layers * cache.key_cache[0].numel() * 2 / 2**20
        )
        if args.profile_only:
            if foreign_compute_pids(uuid) or datetime.now(timezone.utc) >= CUTOFF:
                raise RuntimeError("Safely defer: foreign compute occupant or cutoff reached")
            payload["profile"] = profile_application(torch, cache, path)
            payload["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        for count in (() if args.profile_only else (0, 1, 8, 32, 48, 128)):
            if foreign_compute_pids(uuid) or datetime.now(timezone.utc) >= CUTOFF:
                raise RuntimeError("Safely defer: foreign compute occupant or cutoff reached")
            moves = tuple(CacheTokenMove(index, index + 1) for index in range(count))
            source_ids = [move.source_token_id for move in moves]
            target_ids = [move.target_token_id for move in moves]

            def indices_only(source_ids=source_ids, target_ids=target_ids):
                return (torch.tensor(source_ids, dtype=torch.long, device=device),
                        torch.tensor(target_ids, dtype=torch.long, device=device))

            source, target = indices_only()
            functions = {
                "full_runtime_application": lambda moves=moves: apply_dynamic_cache_token_transport(
                    cache, moves, start_layer_idx=2,
                ),
                "copy_only_prebuilt_indices": lambda source=source, target=target: (
                    copy_prebuilt_indices(cache, source, target)
                ),
                "two_index_tensor_creation": indices_only,
                "synchronized_noop": lambda: None,
            }
            samples = {name: [] for name in functions}
            for function in functions.values():
                for _ in range(5):
                    function()
            for block in range(21):
                names = tuple(functions) if block % 2 == 0 else tuple(reversed(functions))
                for name in names:
                    samples[name].append(sample(torch, functions[name]))
            row = {"move_count": count, "samples": samples,
                   "median": {name: {metric: statistics.median(item[metric] for item in values)
                                     for metric in values[0]} for name, values in samples.items()}}
            payload["rows"].append(row)
            payload["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            payload["status"] = "running"
            output.write_text(json.dumps(payload, indent=2) + "\n")
        payload["status"] = "complete"
        payload["limitation"] = (
            "Synthetic standalone cache only, not rollout/action-quality evidence. "
            "CUDA stream event intervals include host enqueue gaps, not pure kernel time. "
            "Scopes overlap; differences are diagnostic and must not be summed or used "
            "to causally explain the measured +3.314ms production overhead. "
            "Sequence length605 is from an earlier trace, not every production query."
        )
        print(json.dumps({"status": payload["status"], "snapshot_cases": payload["snapshot_cases"],
                          "cache_storage_mib": payload["cache_storage_mib"],
                          "profile": payload.get("profile"),
                          "rows": [{"move_count": row["move_count"], "median": row["median"]}
                                   for row in payload["rows"]]}, indent=2))
    except Exception as error:
        payload.update({"status": "failed_or_deferred", "error": repr(error)})
        raise
    finally:
        payload["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
