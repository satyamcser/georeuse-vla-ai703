"""Offline exact controls for the saved first decoder boundary observation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analysis.stage1_joint_capture_report import (
    load_tensors,
    loaded_pins,
    private_path,
    records,
    verify_join,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_tensors(root, row):
    import torch

    path = private_path(root, row["tensor_file"])
    if digest(path) != row["tensor_sha256"]:
        raise ValueError("Decoder tensor file hash mismatch")
    tensors = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensors, dict) or set(tensors) != set(row["tensor_layouts"]):
        raise ValueError("Decoder tensor keys differ from recorded layouts")
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("Decoder evidence must contain tensors only")
        if {"shape": list(tensor.shape), "dtype": str(tensor.dtype)} != row["tensor_layouts"][name]:
            raise ValueError("Decoder tensor layout mismatch")
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite decoder tensor")
    return tensors


def exact_pair(actual, replay, name):
    import torch

    same_layout = actual.shape == replay.shape and actual.dtype == replay.dtype
    result = {"name": name, "same_layout": same_layout, "exact": False}
    if same_layout:
        error = (actual.to(torch.float64) - replay.to(torch.float64)).abs()
        result.update(
            exact=bool(torch.equal(actual, replay)),
            elements=actual.numel(),
            different_elements=int(torch.count_nonzero(error)),
            max_absolute_error=float(error.max()) if error.numel() else 0.0,
        )
    return result


def query_controls(query, actual, replay, *, before_layers):
    import torch

    positions = actual["cache_position"]
    dense_length = actual["dense_inputs"].shape[1]
    if (
        positions.ndim != 1
        or positions.dtype != torch.int64
        or positions.numel() != actual["boundary_inputs"].shape[1]
        or not torch.equal(actual["position_ids"], positions.unsqueeze(0))
        or not bool(torch.all(positions[1:] > positions[:-1]))
        or positions.min() < 0
        or positions.max() >= dense_length
        or not bool(torch.all(actual["dense_attention_mask"] == 1))
    ):
        raise ValueError("Actual boundary position or mask contract failed")
    expected = torch.arange(dense_length, dtype=torch.int64)
    checks = [
        exact_pair(expected, replay[f"full_positions_{i}"], f"full_positions_{i}") for i in range(3)
    ]
    if query == 0:
        if before_layers != 2:
            raise ValueError("Initial query has an unexpected pre-write cache")
        checks.append(exact_pair(expected, positions, "initial_actual_positions"))
        for i in range(3):
            for kind in ("key", "value"):
                checks.append(
                    exact_pair(
                        actual[f"after_{kind}_{i}"],
                        replay[f"full_{kind}_{i}"],
                        f"q0_full_{kind}_{i}",
                    )
                )
        checks.append(
            exact_pair(actual["boundary_output"], replay["full_hidden_2"], "q0_full_hidden_2")
        )
        if any(name.startswith("conditioned_") for name in replay):
            raise ValueError("Initial query cannot have a layer-2 OLD conditioned reference")
    else:
        if before_layers != 3:
            raise ValueError("Cached query lacks its OLD layer-2 reference")
        checks.append(
            exact_pair(positions, replay["conditioned_positions"], "conditioned_positions")
        )
        checks.append(
            exact_pair(
                actual["boundary_output"], replay["conditioned_hidden"], "conditioned_hidden"
            )
        )
        for kind in ("key", "value"):
            checks.append(
                exact_pair(
                    actual[f"after_{kind}_2"],
                    replay[f"conditioned_{kind}_2"],
                    f"conditioned_{kind}_2",
                )
            )
        for i in (0, 1):
            for kind in ("key", "value"):
                checks.append(
                    exact_pair(
                        actual[f"after_{kind}_{i}"],
                        replay[f"full_{kind}_{i}"],
                        f"full_fresh_unpruned_{kind}_{i}",
                    )
                )
                checks.append(
                    exact_pair(
                        actual[f"before_{kind}_{i}"],
                        replay[f"conditioned_{kind}_{i}"],
                        f"untouched_conditioned_{kind}_{i}",
                    )
                )
    return {
        "query": query,
        "checks": checks,
        "passed": all(c["exact"] for c in checks),
        "forwarded_positions": len(positions),
        "dense_positions": dense_length,
        "initial_conditioned_reference_available": query != 0,
    }


def check_boundary_association(capture, commit, boundary, slot):
    # Decoder snapshots cover the observed prefix; the final slot trace covers all layers.
    evidence = capture["evidence"]
    if (
        not evidence["envelope_association_known"]
        or any(
            evidence[name] != boundary["evidence"][name] or evidence[name] != slot[name]
            for name in ("current_images", "frame_references")
        )
        or capture["after_provenance"] != commit["slots"]
        or commit["slots"] != slot["slots"][:3]
        or len(commit["slots"]) != 3
    ):
        raise ValueError("Decoder boundary and committed frame/slot associations differ")


def analyze(root, reference_root, source_archive):
    import torch

    root, reference_root = Path(root).resolve(), Path(reference_root).resolve()
    pins = loaded_pins(root, source_archive=source_archive)
    header, decoder_rows = records(root, "decoder_boundaries.jsonl")
    captures = [r for r in decoder_rows if r["kind"] == "query"]
    commits = [r for r in decoder_rows if r["kind"] == "query_commit"]
    replays = [json.loads(line) for line in (root / "decoder_boundaries_replays.jsonl").open()]
    _, frames = records(root, "frame_coherence.jsonl")
    _, slots = records(root, "cache_slots.jsonl")
    _, vision = records(root, "vision_boundaries.jsonl")
    _, reference_frames = records(reference_root, "frame_coherence.jsonl")
    if not all(
        len(rows) == 10
        for rows in (captures, commits, replays, frames, slots, vision, reference_frames)
    ):
        raise ValueError("Expected exactly ten associated queries in all channels")
    if header["boundary_layer"] != 2 or header["full_model_or_action_reference"]:
        raise ValueError("Unsupported decoder boundary scope")
    if (root / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("Decoder observation did not exit successfully")
    joint = verify_join(root, frames, slots, vision)
    results, association = [], []
    for index, (capture, commit, replay, frame, slot, boundary, reference) in enumerate(
        zip(captures, commits, replays, frames, slots, vision, reference_frames, strict=True)
    ):
        if any(
            (r["episode"], r["query"]) != (0, index)
            for r in (capture, commit, replay, frame, slot, boundary, reference)
        ):
            raise ValueError("Query identity differs or repeats")
        if not all(capture[k] for k in ("known", "succeeded")) or capture["errors"]:
            raise ValueError("Unknown or failed decoder capture")
        if not all(
            commit[k]
            for k in (
                "known",
                "succeeded",
                "association_known",
                "input_images_unchanged",
                "provenance_known",
            )
        ):
            raise ValueError("Decoder query commit is unverified")
        if (
            not replay["capture_known"]
            or not replay["succeeded"]
            or replay["capture_sha256"] != capture["tensor_sha256"]
            or replay["full_model_or_action_reference"]
        ):
            raise ValueError("Replay is failed or associated with another capture")
        expected_conditioning = ["full_fresh_unpruned_prefix"]
        if index:
            expected_conditioning.append("cache_conditioned_layer_actual_boundary_input")
        if replay["conditioning"] != expected_conditioning:
            raise ValueError("Unsupported replay conditioning")
        check_boundary_association(capture, commit, boundary, slot)
        actual, private = verified_tensors(root, capture), verified_tensors(root, replay)
        features = load_tensors(root, boundary)
        binding = exact_pair(
            actual["dense_inputs"][:, 1:513], features["projected"], "dense_visual_embeddings"
        )
        if not binding["exact"]:
            raise ValueError("Dense decoder visual tokens differ from actual projector output")
        result = query_controls(index, actual, private, before_layers=capture["before_layers"])
        result["checks"].append(binding)
        results.append(result)
        association.append(
            {
                "query": index,
                "actions_equal_reference": frame["actions"] == reference["actions"],
                "images_equal_reference": slot["current_images"]
                == [
                    reference["array_fingerprints"][f"query_{s}_rgb"] for s in ("primary", "wrist")
                ],
            }
        )
    return {
        "run_root": str(root),
        "source_archive": str(Path(source_archive).resolve()),
        "loaded_source_files": len(pins["files"]),
        "loaded_sources": pins,
        "analysis_torch_version": torch.__version__,
        "capture_torch_version": header["torch_version"],
        "analysis_scope": "CPU comparison of saved tensors; no new model replay",
        "queries": results,
        "joint_camera_samples": joint["joint_camera_samples"],
        "reference_associations": association,
        "exact_controls_passed": all(r["passed"] for r in results),
        "reference_actions_images_passed": all(
            r["actions_equal_reference"] and r["images_equal_reference"] for r in association
        ),
        "registered_decoder_errors_measured": False,
        "intervention_supported": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "reference-root", "source-archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite decoder evidence")
    report = analyze(args.run_root, args.reference_root, args.source_archive)
    report["analyzer_sha256"] = digest(__file__)
    with args.output.open("x") as sink:
        json.dump(report, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "exact_controls_passed",
                    "reference_actions_images_passed",
                    "loaded_source_files",
                    "joint_camera_samples",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
