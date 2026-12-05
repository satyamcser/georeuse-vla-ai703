"""CPU-only execution of pinned cache writes and isolated Llama pruning AST."""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache


def cache_write_probe() -> dict:
    cache = DynamicCache()

    def update(layer: int, positions: list[int], query: int):
        states = torch.full((1, 1, len(positions), 1), float(query), device="cpu")
        cache.update(states, states.clone(), layer, {"cache_position": torch.tensor(positions)})

    def tags():
        return [tensor.flatten().tolist() for tensor in cache.key_cache]

    update(0, list(range(6)), 0)
    update(1, list(range(6)), 0)
    update(0, list(range(6)), 1)
    update(1, [0, 2, 4], 1)
    partial_tags = tags()
    reconstruction_updates = []
    original_update = DynamicCache.update

    def observed_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        reconstruction_updates.append({"layer": layer_idx, "incoming_slots": key_states.shape[-2]})
        return original_update(self, key_states, value_states, layer_idx, cache_kwargs)

    with patch.object(DynamicCache, "update", observed_update):
        reconstructed = DynamicCache.from_legacy_cache(cache.to_legacy_cache())
    alias = [
        old.data_ptr() == new.data_ptr()
        for old, new in zip(cache.key_cache, reconstructed.key_cache, strict=True)
    ]
    reconstructed.key_cache[1][0, 0, 1, 0] = 9
    alias_mutation = float(cache.key_cache[1][0, 0, 1, 0])
    cache.key_cache[1][0, 0, 1, 0] = 0
    # The existing single-token branch appends, even when a low position is supplied.
    update(0, [1], 2)
    update(1, [1], 2)
    append_tags = tags()
    cache.crop(6)
    return {
        "partial_update_tags": partial_tags,
        "reconstructed_object_is_different": reconstructed is not cache,
        "reconstruction_update_calls": reconstruction_updates,
        "reconstructed_key_storage_aliases": alias,
        "alias_mutation_visible_in_original": alias_mutation == 9,
        "single_token_branch_tags": append_tags,
        "after_crop_tags": tags(),
        "single_token_interpretation": "append branch, not positional overwrite; not a bug claim",
    }


def pruning_function(source: str, filename: str = "pinned_modeling_llama.py"):
    tree = ast.parse(source)
    classes = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LlamaModel"
    ]
    if len(classes) != 1:
        raise ValueError("expected one pinned LlamaModel class")
    forwards = [
        node
        for node in classes[0].body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    ]
    if len(forwards) != 1:
        raise ValueError("expected one LlamaModel.forward")
    nodes = [
        node
        for node in ast.walk(forwards[0])
        if isinstance(node, ast.If)
        and any(
            isinstance(part, ast.Attribute) and part.attr == "pruning_loc"
            for part in ast.walk(node.test)
        )
    ]
    if len(nodes) != 1:
        raise ValueError("expected one isolated pruning branch")
    names = (
        "self",
        "layer_idx",
        "inputs_embeds",
        "cache_position",
        "hidden_states",
        "causal_mask",
        "position_ids",
        "last_reusable_patches",
    )
    wrapper = ast.parse("def branch(" + ",".join(names) + "):\n    pass\n").body[0]
    wrapper.body = [
        nodes[0],
        ast.parse(
            "return cache_position, hidden_states, causal_mask, position_ids, last_reusable_patches"
        ).body[0],
    ]
    module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    namespace = {"torch": torch}
    exec(compile(module, filename, "exec"), namespace)
    return namespace["branch"], {"start_line": nodes[0].lineno, "end_line": nodes[0].end_lineno}


def pruning_probe(source: str, filename: str) -> dict:
    branch, lines = pruning_function(source, filename)
    proportions = [0.0] * 12
    for layer, value in ((2, 1 / 3), (6, 2 / 3), (9, 1 / 3), (11, 1.0)):
        proportions[layer] = value
    model = SimpleNamespace(
        pruning_loc=[2, 6, 9, 11],
        config=SimpleNamespace(
            proportion_attn_var=proportions, reusable_patches=torch.tensor([1, 3, 4])
        ),
    )
    embeddings = torch.zeros((1, 6, 2))
    position = torch.arange(6)
    hidden = embeddings.clone()
    mask = torch.zeros((1, 1, 6, 6))
    ids = position.unsqueeze(0)
    previous = None
    rows = []
    for layer in model.pruning_loc:
        position, hidden, mask, ids, previous = branch(
            model, layer, embeddings, position, hidden, mask, ids, previous
        )
        rows.append(
            {
                "layer": layer,
                "requested_proportion": proportions[layer],
                "forwarded_cache_positions": position.tolist(),
                "retained_selected_reusable": previous.tolist(),
                "hidden_sequence_length": hidden.shape[1],
            }
        )
    return {
        "isolated_ast_lines": lines,
        "steps": rows,
        "scope": "isolated pruning AST; synthetic nonmonotonic schedule, not model forward",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.llama_source.read_text()
    cache_source = Path(inspect.getfile(DynamicCache))
    report = {
        "scope": "CPU synthetic tags; no model, simulator, GPU, quality or latency experiment",
        "torch_version": torch.__version__,
        "cache_update_source": str(cache_source),
        "llama_source": str(args.llama_source),
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (cache_source, args.llama_source, Path(__file__))
        },
        "cache_probe": cache_write_probe(),
        "pruning_probe": pruning_probe(source, str(args.llama_source)),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
