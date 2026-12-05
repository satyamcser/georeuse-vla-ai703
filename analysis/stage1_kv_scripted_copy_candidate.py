"""Isolated TorchScript copy-loop candidate; no production integration."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch

from analysis.stage1_kv_application_gpu_probe import (
    CONFIG,
    CUTOFF,
    ROOT,
    copy_prebuilt_indices,
    foreign_compute_pids,
    sample,
)
from analysis.stage1_observation_refresh_probe import require_idle_gpu


def copy_layers(
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    source: torch.Tensor,
    target: torch.Tensor,
    start_layer: int,
) -> None:
    if source.numel() == 0:
        return
    for layer in range(start_layer, len(keys)):
        source_keys = keys[layer].index_select(2, source)
        source_values = values[layer].index_select(2, source)
        keys[layer].index_copy_(2, target, source_keys)
        values[layer].index_copy_(2, target, source_values)


def compile_copy():
    return torch.jit.script(copy_layers)


def verify(compiled, device):
    cases = 0
    patterns = ((), ((1, 3),), ((1, 3), (3, 1)), ((1, 3), (3, 1), (3, 5)))
    for dtype in (torch.float32, torch.bfloat16):
        for strided in (False, True):
            for pattern in patterns:
                for start in (0, 2, 4):
                    base = torch.arange(64, dtype=torch.float32, device=device).reshape(1, 2, 8, 4)
                    keys = [(base + layer * 100).to(dtype) for layer in range(4)]
                    values = [(base + layer * 100 + 10).to(dtype) for layer in range(4)]
                    if strided:
                        keys = [key.transpose(2, 3).contiguous().transpose(2, 3) for key in keys]
                        values = [value.transpose(2, 3).contiguous().transpose(2, 3)
                                  for value in values]
                    source = torch.tensor([move[0] for move in pattern],
                                          dtype=torch.long, device=device)
                    target = torch.tensor([move[1] for move in pattern],
                                          dtype=torch.long, device=device)
                    current = SimpleNamespace(key_cache=[key.clone() for key in keys],
                                              value_cache=[value.clone() for value in values])
                    candidate = SimpleNamespace(key_cache=[key.clone() for key in keys],
                                                value_cache=[value.clone() for value in values])
                    copy_prebuilt_indices(current, source, target, start)
                    compiled(candidate.key_cache, candidate.value_cache, source, target, start)
                    for original_states, reference_states, candidate_states in (
                        (keys, current.key_cache, candidate.key_cache),
                        (values, current.value_cache, candidate.value_cache),
                    ):
                        for layer, (old, reference, result) in enumerate(
                            zip(original_states, reference_states, candidate_states, strict=True)
                        ):
                            expected = old.clone()
                            if layer >= start:
                                expected.index_copy_(2, target, old.index_select(2, source))
                            torch.testing.assert_close(reference, expected, rtol=0, atol=0)
                            torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    cases += 1
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved", action="store_true", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    if datetime.now(timezone.utc) >= CUTOFF:
        raise RuntimeError("No tiny GPU checks after 16:05 KST")
    path = args.run_root.resolve()
    if not path.is_relative_to(ROOT / "runs"):
        raise ValueError("Run must stay under the authorized project/runs root")
    path.mkdir(exist_ok=False)
    payload = {"status": "initializing", "pid": os.getpid(), "rows": []}
    output = path / "result.json"
    try:
        uuid = require_idle_gpu()
        compiled = compile_copy()
        device = torch.device("cuda:0")
        payload.update({"gpu_uuid": uuid, "selected_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                        "gpu_equivalence_cases": verify(compiled, device),
                        "runtime_integrated": False, "torch": torch.__version__})
        shape = (1, 32, 605, 128)
        cache = SimpleNamespace(
            key_cache=[torch.zeros(shape, dtype=torch.bfloat16, device=device) for _ in range(32)],
            value_cache=[torch.zeros(shape, dtype=torch.bfloat16, device=device)
                         for _ in range(32)],
        )
        for count in (0, 1, 8, 48, 128):
            if foreign_compute_pids(uuid) or datetime.now(timezone.utc) >= CUTOFF:
                raise RuntimeError("Safely defer: foreign selected-GPU process or cutoff")
            source = torch.arange(count, dtype=torch.long, device=device)
            target = source + 1
            functions = {
                "eager_copy_only": lambda source=source, target=target: (
                    copy_prebuilt_indices(cache, source, target, 2)
                ),
                "scripted_copy_only": lambda source=source, target=target: (
                    compiled(cache.key_cache, cache.value_cache, source, target, 2)
                ),
            }
            samples = {name: [] for name in functions}
            for function in functions.values():
                for _ in range(30):
                    function()
            for block in range(31):
                order = tuple(functions) if block % 2 == 0 else tuple(reversed(functions))
                for name in order:
                    samples[name].append(sample(torch, functions[name]))
            eager, scripted = samples.values()
            payload["rows"].append({
                "move_count": count, "samples": samples,
                "median": {name: {key: statistics.median(row[key] for row in rows)
                                  for key in rows[0]} for name, rows in samples.items()},
                "median_paired_wall_delta_ms": statistics.median(
                    new["synchronized_wall_ms"] - old["synchronized_wall_ms"]
                    for old, new in zip(eager, scripted, strict=True)
                ),
            })
            output.write_text(json.dumps(payload, indent=2) + "\n")
        payload.update({
            "status": "complete", "shape": shape, "layers": 32, "start_layer": 2,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (Path(__file__), CONFIG,
                                        Path("analysis/stage1_kv_application_gpu_probe.py"),
                                        Path("georeuse/cache/kv_transport.py"))},
            "limitation": "Copy-only synthetic valid tensor lists/prebuilt indices; excludes "
                          "runtime validation, index setup, empty/malformed cache handling, "
                          "model/rollout. Compilation warmup excluded. CUDA event intervals "
                          "include host enqueue gaps; no full-query speedup attribution.",
        })
        print(json.dumps({"status": payload["status"],
                          "gpu_equivalence_cases": payload["gpu_equivalence_cases"],
                          "rows": [{k: v for k, v in row.items() if k != "samples"}
                                   for row in payload["rows"]]}, indent=2))
    except Exception as error:
        payload.update({"status": "failed_or_deferred", "error": repr(error)})
        raise
    finally:
        payload["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
