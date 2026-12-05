"""Validate same-run frame, sensor, cache, and already-computed feature bindings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analysis.stage1_frame_coherence_report import verified_arrays
from analysis.stage1_registered_frame_audit import analyze as analyze_registration
from analysis.stage1_sensor_origin_report import analyze as analyze_origins
from georeuse.experiments.frame_coherence_capture import CAMERAS
from georeuse.experiments.sensor_origin_observer import fingerprint
from georeuse.experiments.temporal_frame_protocol import image_fingerprint


def records(root, name):
    rows = [json.loads(line) for line in (root / name).read_text().splitlines()]
    if not rows or rows[0]["kind"] != "header" or len(rows) < 2:
        raise ValueError("Missing trace header or queries")
    return rows[0], rows[1:]


def private_path(root, name):
    if Path(name).name != name or (root / name).resolve().parent != root.resolve():
        raise ValueError("Evidence reference must be a private sibling file")
    return root / name


def load_tensors(root, row):
    import torch

    path = private_path(root, row["tensor_file"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["tensor_sha256"]:
        raise ValueError("Feature tensor file hash mismatch")
    tensors = torch.load(path, map_location="cpu", weights_only=True)
    if set(tensors) != {"pixel_values", "vision", "projected"}:
        raise ValueError("Unexpected feature tensor keys")
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise ValueError("Unsupported tensor value")
        layout = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        if layout != row["tensor_layouts"][name] or not torch.isfinite(tensor).all():
            raise ValueError("Tensor layout or finite-value contract failed")
    return tensors


def verify_join(root, frames, slots, boundaries, *, patches=256):
    if not frames or len(frames) != len(slots) or len(frames) != len(boundaries):
        raise ValueError("Joint trace query counts differ")
    seen, samples, tensor_files = set(), [], []
    for frame, slot, boundary in zip(frames, slots, boundaries, strict=True):
        keys = [(row["episode"], row["query"]) for row in (frame, slot, boundary)]
        key = keys[0]
        if len(set(keys)) != 1 or key in seen:
            raise ValueError("Joint query identities differ or repeat")
        seen.add(key)
        if not all(row["succeeded"] for row in (frame, slot, boundary)):
            raise ValueError("Failed query is not a feature reference")
        if not all(
            frame[name]
            for name in (
                "source_association_known",
                "input_images_unchanged",
                "geometry_complete",
            )
        ) or not all(
            slot[name]
            for name in (
                "envelope_association_known",
                "input_images_unchanged",
                "returned_cache",
            )
        ):
            raise ValueError("Unverified frame/cache association")
        if frame["actions"] != slot["actions"]:
            raise ValueError("Frame/cache action fingerprints differ")
        arrays = verified_arrays(root, frame)
        images = [image_fingerprint(arrays[f"query_{stream}_rgb"]) for stream in CAMERAS]
        if images != slot["current_images"] or images != boundary["evidence"]["current_images"]:
            raise ValueError("Frame images differ from actual feature query")
        references = slot["frame_references"]
        if references != boundary["evidence"]["frame_references"]:
            raise ValueError("Feature frame references differ")
        if len(references) != 2 or any(
            (ref["episode"], ref["query"], ref["camera"]) != (*key, stream)
            for ref, stream in zip(references, CAMERAS, strict=True)
        ):
            raise ValueError("Camera/query reference order differs")
        tensors = load_tensors(root, boundary)
        if tensors["pixel_values"].ndim != 4 or tensors["pixel_values"].shape[:2] != (1, 12):
            raise ValueError("Unsupported fused pixel input layout")
        for name in ("vision", "projected"):
            if tensors[name].ndim != 3 or tensors[name].shape[:2] != (1, 2 * patches):
                raise ValueError("Unsupported camera/patch feature layout")
        for stream, camera in CAMERAS.items():
            model = frame["model_sensor_origins"]["streams"][stream]
            fresh = frame["geometry_sensor_origins"][stream]["origins"]
            if not all(origin["known"] for origin in (*model.values(), *fresh.values())):
                raise ValueError("Unknown same-query sensor or metric lineage")
            witness = fresh["depth"]["conversion_lineage"]
            if witness["camera"] != camera or witness["kind"] != "normalized_to_metric_depth":
                raise ValueError("Unsupported metric conversion witness")
            if witness["output_fingerprint"] != json.loads(
                json.dumps(fingerprint(arrays[f"geometry_{stream}_depth_m"]))
            ):
                raise ValueError("Metric conversion output differs from private frame")
            samples.append(
                {
                    "episode": key[0],
                    "query": key[1],
                    "stream": stream,
                    "same_query_frame_feature_bound": True,
                    "fresh_metric_conversion_bound": True,
                }
            )
        tensor_files.append(
            {
                "file": boundary["tensor_file"],
                "sha256": boundary["tensor_sha256"],
                "layouts": boundary["tensor_layouts"],
            }
        )
    return {
        "queries": len(seen),
        "joint_camera_samples": len(samples),
        "samples": samples,
        "tensor_files": tensor_files,
    }


def loaded_pins(root, *, source_archive=None):
    pins = {}
    source_archive = Path(source_archive).resolve() if source_archive is not None else None

    def visit(value):
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                path = Path(value["path"])
                if not path.is_relative_to("/rhome/satyam/projects/georeuse-vla"):
                    raise ValueError("Loaded source outside project")
                if ".." in path.parts:
                    raise ValueError("Invalid loaded source path")
                witness = path
                if source_archive is not None:
                    witness = source_archive / path.relative_to(
                        "/rhome/satyam/projects/georeuse-vla")
                    if not witness.resolve().is_relative_to(source_archive):
                        raise ValueError("Archived source outside selected archive")
                digest = hashlib.sha256(witness.read_bytes()).hexdigest()
                if digest != value["sha256"] or pins.get(str(path), digest) != digest:
                    raise ValueError("Loaded source hash mismatch")
                pins[str(path)] = digest
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for path in root.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            visit(json.loads(line))
    device = json.loads((root / "logs/joint_renderer_device.json").read_text())
    if not device["device"]["verified_before_context"]:
        raise ValueError("Missing pre-context device verification")
    visit(device)
    return {"files": pins, "device": device["device"]}


def analyze(root, renderer_root, reference_root, *, source_archive=None):
    import torch

    root = Path(root).resolve()
    pins = loaded_pins(root, source_archive=source_archive)
    _, frames = records(root, "frame_coherence.jsonl")
    _, slots = records(root, "cache_slots.jsonl")
    header, boundaries = records(root, "vision_boundaries.jsonl")
    if header["camera_order"] != list(CAMERAS) or header["patches_per_camera"] != 256:
        raise ValueError("Unsupported pinned camera/patch order")
    joint = verify_join(root, frames, slots, boundaries)
    origins = analyze_origins(root, reference_root)
    registration = analyze_registration(root, renderer_root)
    _, references = records(Path(reference_root), "vision_boundaries.jsonl")
    if len(references) != len(boundaries):
        raise ValueError("Noninterference reference query count differs")
    equality = {name: 0 for name in ("pixel_values", "vision", "projected")}
    for row, ref in zip(boundaries, references, strict=True):
        if (row["episode"], row["query"]) != (ref["episode"], ref["query"]):
            raise ValueError("Noninterference reference identity differs")
        a, b = load_tensors(root, row), load_tensors(Path(reference_root), ref)
        for name in equality:
            equality[name] += bool(torch.equal(a[name], b[name]))
    return {
        "run_root": str(root),
        "joint": joint,
        "loaded_pins": pins,
        "origins": origins,
        "registration": registration,
        "reference_tensor_equal_queries": equality,
        "reference_scope": "noninterference only; no cross-run pose assignment",
        "same_query_frame_feature_lineage_validated": True,
        "geometry_refreshed_feature_reference_available": False,
        "registered_feature_errors_measured": False,
        "intervention_supported": False,
        "limitations": [
            "Captured features represent original model sensor inputs, not refreshed geometry RGB.",
            "Toy renderer rays transfer through audited source/array contracts; "
            "task landmarks remain unmeasured.",
            "Patch projection does not establish surface visibility or dynamic object alignment.",
            "No fresh decoder/KV replay, neural safety, quality parity, FLOPs or speedup claim.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "renderer-root", "reference-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, default=None)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite joint evidence")
    report = analyze(args.run_root, args.renderer_root, args.reference_root,
                     source_archive=args.source_archive)
    report["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "queries": report["joint"]["queries"],
                "joint_camera_samples": report["joint"]["joint_camera_samples"],
                "known_metric_pairs": report["origins"]["known_paired_sensor_origins"],
                "reference_tensor_equal_queries": report["reference_tensor_equal_queries"],
                "loaded_files": len(report["loaded_pins"]["files"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
