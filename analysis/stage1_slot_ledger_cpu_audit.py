"""Exercise shadow metadata against the actual pinned CPU DynamicCache tensors."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from dataclasses import asdict
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

from georeuse.cache.kv_transport import CacheTokenMove, apply_dynamic_cache_token_transport
from georeuse.experiments.cache_slot_provenance import (
    CacheSlotLedger,
    FrameReference,
    LayerLayout,
)

CACHE_SHA = "c0954c7675ca8d9e4f52a5a7f2bf81e28c52985d47490418cdf481b4a056e422"


def tensor_layout(cache, layer):
    key, value = cache[layer]
    return LayerLayout(
        key.shape[2], (key.shape[0], key.shape[1], key.shape[3]),
        (value.shape[0], value.shape[1], value.shape[3]), str(key.dtype), str(value.dtype),
    )


def run_audit():
    source = Path(inspect.getfile(DynamicCache))
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != CACHE_SHA:
        raise ValueError("CPU ledger audit requires captured modified DynamicCache source")
    cache = DynamicCache()
    ledger = CacheSlotLedger()
    ledger.reset(0)
    stages = []

    def record(label, expect_known=True):
        valid = 0
        for layer, states in enumerate(ledger.layers):
            assert len(states) == cache.key_cache[layer].shape[2]
            for position, state in enumerate(states):
                if state.known:
                    expected = 100 * state.computation_query + state.computation_position
                    assert cache.key_cache[layer][0, 0, position, 0].item() == expected
                    assert cache.value_cache[layer][0, 0, position, 0].item() == expected + 10000
                    valid += 1
                else:
                    assert not expect_known
        stages.append({
            "stage": label, "known_tensor_matches": valid,
            "slots": [[asdict(state) for state in layer] for layer in ledger.layers],
            "actual_key_tags": [tensor.flatten().tolist() for tensor in cache.key_cache],
        })

    def write(layer, query, positions):
        pos = torch.tensor(positions, dtype=torch.long)
        key = (100 * query + pos).to(torch.float32).view(1, 1, -1, 1)
        cache.update(key, key + 10000, layer, {"cache_position": pos})
        destinations = positions if len(positions) != 1 else [cache.key_cache[layer].shape[2] - 1]
        frames = {position: FrameReference(0, query, "primary" if position < 3 else "wrist",
                                        f"synthetic-cpu/{query}/{position}")
                  for position in destinations if position < 6}
        ledger.observe_decoder_write(
            layer, destinations, tensor_layout(cache, layer), frames=frames,
        )

    ledger.begin_query(0)
    for layer in range(3):
        write(layer, 0, list(range(6)))
    ledger.finish_query(succeeded=True)
    record("initial")
    ledger.begin_query(1)
    write(0, 1, list(range(6)))
    write(1, 1, [0, 2, 4])
    ledger.finish_query(succeeded=True)
    record("partial_decoder_writes")

    ledger.begin_query(2)
    original = cache
    cache = DynamicCache.from_legacy_cache(original.to_legacy_cache())
    aliases = all(
        key is original.key_cache[layer] and value is original.value_cache[layer]
        for layer, (key, value) in enumerate(cache)
    )
    ledger.observe_reconstruction([tensor_layout(cache, layer) for layer in range(3)],
                                  verified_alias=aliases)
    ledger.finish_query(succeeded=True)
    record("verified_old_state_reconstruction")

    ledger.begin_query(3)
    moves = [CacheTokenMove(1, 4), CacheTokenMove(4, 1), CacheTokenMove(1, 3)]
    apply_dynamic_cache_token_transport(cache, moves, start_layer_idx=1)
    ledger.observe_transport([(move.source_token_id, move.target_token_id) for move in moves],
                             start_layer=1)
    ledger.finish_query(succeeded=True)
    record("cyclic_repeated_source_transport")

    ledger.begin_query(4)
    for layer in range(3):
        write(layer, 4, [6])
    cache.crop(6)
    ledger.observe_crop([tensor_layout(cache, layer).length for layer in range(3)])
    ledger.finish_query(succeeded=True)
    record("single_token_append_then_crop")

    ledger.begin_query(5)
    write(1, 5, [0, 2])
    ledger.finish_query(succeeded=False)
    record("failure_after_actual_mutation", expect_known=False)
    assert not any(state.known for layer in ledger.layers for state in layer)
    assert cache.key_cache[1][0, 0, 0, 0].item() == 500
    return {
        "scope": "synthetic CPU tensors only; no model, pixels, GPU, policy or latency evidence",
        "cache_source": str(source), "cache_source_sha256": source_sha,
        "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "ledger_sha256": hashlib.sha256(
            Path(inspect.getfile(CacheSlotLedger)).read_bytes(),
        ).hexdigest(),
        "reconstructed_distinct_object": cache is not original,
        "reconstructed_key_value_object_aliases": aliases,
        "stages": stages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"stages": len(result["stages"]), "all_assertions_passed": True,
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
