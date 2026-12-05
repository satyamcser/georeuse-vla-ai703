"""Derive the exact missing runtime helper pins from archived pinned sources."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

SCHEMA = "stage1-runtime-source-reference-repair-v1"
MANIFEST_SCHEMA = "source-declared-runtime-manifest-v1"
BASE_REFERENCE_SHA256 = "5bfc6e5e77e62ad9d74cebb8d38f801715841abe830553a9c5bee5f5b7a8aad7"
MANIFEST_SHA256 = "d2bed6a4ea5a7062dd3b7b3b36969623883aa99a4f6fb1674e5a8841bec66512"
SNAPSHOT_QUALNAME = "_snapshot"
SNAPSHOT_HELPERS = ("_snapshot", "_inspect_callables", "file_pin")
HELPER_ORIGINS = {
    "_snapshot": (
        "/rhome/satyam/projects/georeuse-vla/repo/"
        "georeuse/experiments/baseline_runtime_graph.py",
        "_snapshot",
    ),
    "_inspect_callables": (
        "/rhome/satyam/projects/georeuse-vla/repo/"
        "georeuse/experiments/baseline_runtime_capture.py",
        "_inspect_callables",
    ),
    "file_pin": (
        "/rhome/satyam/projects/georeuse-vla/repo/"
        "analysis/stage1_baseline_input_audit.py",
        "file_pin",
    ),
}
RUNTIME_OBSERVER_PATHS = {
    HELPER_ORIGINS["_snapshot"][0],
    HELPER_ORIGINS["_inspect_callables"][0],
    HELPER_ORIGINS["file_pin"][0],
    "/rhome/satyam/projects/georeuse-vla/repo/"
    "georeuse/experiments/baseline_prismatic_runtime.py",
}
REMOTE_REPO = Path("/rhome/satyam/projects/georeuse-vla/repo")
LOCAL_REPO = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_json(path: Path, digest: str) -> dict:
    if sha256(path) != digest:
        raise ValueError(f"Pinned JSON changed: {path}")
    value = json.loads(path.read_text())
    if type(value) is not dict:
        raise ValueError(f"Pinned JSON object required: {path}")
    return value


def local_archive(path: str) -> Path:
    remote = Path(path)
    try:
        relative = remote.relative_to(REMOTE_REPO)
    except ValueError as error:
        raise ValueError("Manifest archive path is outside the pinned remote repo") from error
    local = LOCAL_REPO / relative
    if not local.is_file():
        raise ValueError(f"Exact local archive mirror missing: {local}")
    return local


def snapshot_helpers(source: bytes) -> tuple[str, ...]:
    tree = ast.parse(source)
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == SNAPSHOT_QUALNAME
        ),
        None,
    )
    if function is None:
        raise ValueError("Pinned _snapshot function missing")
    assignments = [
        node
        for node in function.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "functions"
    ]
    if len(assignments) != 1 or not isinstance(assignments[0].value, ast.List):
        raise ValueError("Exact _snapshot function-list assignment required")
    names = tuple(
        element.id if isinstance(element, ast.Name) else ""
        for element in assignments[0].value.elts
    )
    if names != SNAPSHOT_HELPERS:
        raise ValueError("Pinned _snapshot direct helper list changed")
    return names


def runtime_projection(manifest: dict) -> set[str]:
    """Project only the callable set used by PrismaticRuntimeWitness."""
    sources = manifest["sources"]
    classes = manifest["classes"]
    paths = set(manifest["generated_sources"])

    def add_class(label: str) -> None:
        if label == "builtins.object":
            return
        entry = classes[label]
        paths.add(entry["path"])
        for member in entry["mro"]:
            if member != "builtins.object":
                paths.add(classes[member]["path"])

    for node in manifest["nodes"].values():
        add_class(node["class"])
    for wrapper in manifest["wrappers"]:
        paths.add(wrapper["origin"]["path"])
    for value in manifest["globals"].values():
        if value["kind"] == "function":
            paths.add(value["origin"]["path"])
        else:
            add_class(value["class"])
    paths.update(
        row["path"]
        for row in manifest["observer_callables"]
        if row["path"] in RUNTIME_OBSERVER_PATHS
    )
    if not paths <= sources.keys():
        raise ValueError("Projected runtime source is absent from exact manifest")
    return paths


def build(base: dict, manifest: dict) -> tuple[dict, dict]:
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("Pinned exact runtime manifest required")
    sources = manifest.get("sources")
    observers = manifest.get("observer_callables")
    runtime = base.get("runtime_sources")
    expected = base.get("expected_sources")
    if not all(type(value) is dict and value for value in (sources, runtime, expected)):
        raise ValueError("Complete source dictionaries required")
    if type(observers) is not list:
        raise ValueError("Manifest observer origins required")

    graph_path, _ = HELPER_ORIGINS["_snapshot"]
    graph_record = sources.get(graph_path)
    if type(graph_record) is not dict:
        raise ValueError("Pinned runtime graph source absent")
    graph_archive = local_archive(graph_record["archive"])
    if sha256(graph_archive) != graph_record["sha256"]:
        raise ValueError("Archived runtime graph source changed")
    names = snapshot_helpers(graph_archive.read_bytes())

    origins = {(row.get("path"), row.get("qualname")): row for row in observers}
    helper_pins = {}
    for name in names:
        path, qualname = HELPER_ORIGINS[name]
        if name != "_snapshot" and (path, qualname) not in origins:
            raise ValueError(f"Pinned helper origin missing: {name}")
        record = sources.get(path)
        if type(record) is not dict or record.get("sha256") != expected.get(path):
            raise ValueError(f"Helper pin is absent from complete source reference: {name}")
        if name == "_snapshot" and runtime.get(path) != record["sha256"]:
            raise ValueError("Pinned _snapshot source absent from runtime reference")
        helper_pins[path] = record["sha256"]

    missing = {path: digest for path, digest in helper_pins.items() if path not in runtime}
    if set(missing) != {
        HELPER_ORIGINS["_inspect_callables"][0],
        HELPER_ORIGINS["file_pin"][0],
    }:
        raise ValueError("Runtime reference delta is not the exact direct helper pair")
    repaired_runtime = {**runtime, **missing}
    if len(runtime) != 35 or len(repaired_runtime) != 37:
        raise ValueError("Unexpected runtime source denominator")
    if any(sources[path]["sha256"] != digest for path, digest in repaired_runtime.items()):
        raise ValueError("Runtime source pin differs from exact manifest")
    projection = runtime_projection(manifest)
    projected_pins = {path: sources[path]["sha256"] for path in projection}
    if repaired_runtime != projected_pins:
        raise ValueError("Repaired runtime set differs from exact manifest projection")
    excluded = sorted(sources.keys() - projection)

    repaired = dict(base)
    repaired["runtime_sources"] = dict(sorted(repaired_runtime.items()))
    evidence = {
        "schema": SCHEMA,
        "scope": "exact direct _snapshot helper omission repair only",
        "base_reference_sha256": BASE_REFERENCE_SHA256,
        "runtime_manifest_sha256": MANIFEST_SHA256,
        "snapshot_helpers": list(names),
        "added_runtime_sources": dict(sorted(missing.items())),
        "runtime_source_count_before": len(runtime),
        "runtime_source_count_after": len(repaired_runtime),
        "manifest_source_count": len(sources),
        "manifest_projection_source_count": len(projection),
        "excluded_nonruntime_observer_sources": excluded,
        "expected_source_count_unchanged": len(expected),
        "expected_sources_unchanged": repaired["expected_sources"] == expected,
        "broad_manifest_union_used": False,
        "candidate_runtime_state_used": False,
        "gpu_launch_authorized": False,
        "stage1_exit_certified": False,
    }
    return repaired, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-reference", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-reference", type=Path, required=True)
    parser.add_argument("--output-evidence", type=Path, required=True)
    args = parser.parse_args()
    base = checked_json(args.base_reference, BASE_REFERENCE_SHA256)
    manifest = checked_json(args.manifest, MANIFEST_SHA256)
    repaired, evidence = build(base, manifest)
    outputs = ((args.output_reference, repaired), (args.output_evidence, evidence))
    for path, value in outputs:
        payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with path.open("x") as stream:
            stream.write(payload)
        print(
            json.dumps(
                {"path": str(path), "sha256": hashlib.sha256(payload.encode()).hexdigest()}
            )
        )


if __name__ == "__main__":
    main()
