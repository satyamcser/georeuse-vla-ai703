"""Verify private frame evidence; unequal RGB is not automatically an epoch diagnosis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from georeuse.experiments.temporal_frame_protocol import image_fingerprint


def differences(source, target):
    if source.shape != target.shape:
        raise ValueError("Incompatible frame shapes")
    error = np.abs(source.astype(np.float64) - target.astype(np.float64))
    if not np.all(np.isfinite(error)):
        raise ValueError("Nonfinite frame comparison")
    return {"exact_equal": bool(np.array_equal(source, target)),
            "mean_absolute": float(np.mean(error)), "max_absolute": float(np.max(error)),
            "different_elements": int(np.count_nonzero(error)), "elements": int(error.size)}


def verified_arrays(root, row):
    name = row["array_file"]
    if Path(name).name != name:
        raise ValueError("Array reference must be a sibling filename")
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["array_sha256"]:
        raise ValueError("Array file hash mismatch")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if set(arrays) != set(row["array_fingerprints"]):
        raise ValueError("Array key mismatch")
    for key, array in arrays.items():
        if image_fingerprint(array) != row["array_fingerprints"][key]:
            raise ValueError("Array content fingerprint mismatch")
    return arrays


def analyze(root, reference_root=None):
    root = Path(root).resolve()
    if (root / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("Diagnostic did not finish successfully")
    records = [json.loads(line) for line in
               (root / "frame_coherence.jsonl").read_text().splitlines()]
    rows = records[1:]
    if not records or records[0]["kind"] != "header" or not rows:
        raise ValueError("Missing diagnostic header or queries")
    observations = []
    state_equal = 0
    time_equal = 0
    for index, row in enumerate(rows):
        if (row["episode"], row["query"]) != (0, index) or not row["succeeded"]:
            raise ValueError("Expected one successful episode with consecutive queries")
        arrays = verified_arrays(root, row)
        before, after = row["preparation_runtime_facts"], row["runtime_facts"]
        time_equal += before["sim_time"] == after["sim_time"]
        state_equal += all(before[key] == after[key] for key in (
            "sim_qpos", "sim_qvel", "sim_cam_xpos", "sim_cam_xmat",
        ))
        clipping = after["depth_conversion"]
        near = clipping["znear"] * clipping["extent"]
        far = clipping["zfar"] * clipping["extent"]
        for stream in ("primary", "wrist"):
            rgb = arrays[f"model_raw_{stream}_rgb"]
            fresh_rgb = arrays[f"geometry_{stream}_rgb"]
            normalized = np.asarray(arrays[f"model_raw_{stream}_normalized_depth"],
                                    dtype=np.float64).squeeze(axis=-1)
            model_depth = near / (1.0 - normalized * (1.0 - near / far))
            observations.append({"query": index, "camera": stream,
                                 "convention": after["image_convention"],
                                 "rgb": differences(rgb, fresh_rgb),
                                 "rgb_vertical_flip_comparison": differences(rgb[::-1], fresh_rgb),
                                 "depth_m": differences(model_depth,
                                                        arrays[f"geometry_{stream}_depth_m"])})
    result = {
        "run_root": str(root), "queries": len(rows), "camera_samples": len(observations),
        "known_source_associations": sum(row["source_association_known"] for row in rows),
        "all_array_files_and_content_hashes_verified": True,
        "equal_simulation_times": int(time_equal),
        "equal_passive_simulation_states": int(state_equal),
        "rgb_equal_samples": sum(item["rgb"]["exact_equal"] for item in observations),
        "depth_equal_samples": sum(item["depth_m"]["exact_equal"] for item in observations),
        "physical_registration_validated": False, "observations": observations,
        "limitations": [
            "Same passive simulation state does not date cached sensor RGB/depth observations.",
            "RGB inequality does not alone prove why sensor values differ or their exact age.",
            "Vertical flip comparison is image evidence, not a calibrated ray-map proof.",
            "No registered neural error, quality parity, FLOPs or production latency claim.",
            "Upstream checkpoint initialization retains config/backup writes; observer adds none.",
        ],
    }
    if reference_root is not None:
        def slot_rows(path):
            return [json.loads(line) for line in (Path(path) / "cache_slots.jsonl").read_text()
                    .splitlines() if json.loads(line)["kind"] == "query"]
        current, previous = slot_rows(root), slot_rows(reference_root)
        if len(current) != len(previous) or len(current) != len(rows):
            raise ValueError("Reference query counts differ")
        for a, b, row in zip(current, previous, rows, strict=True):
            if ((a["episode"], a["query"]) != (b["episode"], b["query"])
                    or (a["episode"], a["query"]) != (row["episode"], row["query"])
                    or a["actions"] != row["actions"]):
                raise ValueError("Reference query identities or captured actions differ")
            expected_images = [row["array_fingerprints"][f"query_{stream}_rgb"]
                               for stream in ("primary", "wrist")]
            if a["current_images"] != expected_images:
                raise ValueError("Slot/controller input image fingerprints differ")
        result["reference_action_hash_equal"] = sum(a["actions"] == b["actions"]
                                                    for a, b in zip(current, previous, strict=True))
        result["reference_model_rgb_hash_equal"] = sum(
            a["current_images"] == b["current_images"]
            for a, b in zip(current, previous, strict=True)
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run_root, args.reference_root)
    result["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    summary = {key: value for key, value in result.items() if key != "observations"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
