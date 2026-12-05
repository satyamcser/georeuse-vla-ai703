"""Read-only baseline input inventory; no model, simulator or GPU imports."""

from __future__ import annotations

import argparse
import ast
import codecs
import hashlib
import importlib
import io
import json
import pickle
import stat
import time
import zipfile
from pathlib import Path


def contained(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("Input/output escapes the authorized project")
    return path


def identity(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def file_pin(path, root):
    path = contained(path, root)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("Expected regular file")
    digest, count = hashlib.sha256(), 0
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
            count += len(chunk)
    after = path.stat()
    if identity(before) != identity(after) or count != before.st_size:
        raise ValueError("File changed during hashing")
    return {"path": str(path), "bytes": count, "sha256": digest.hexdigest()}


def tree_pins(path, root):
    path = contained(path, root)
    names = sorted(str(p.relative_to(path)) for p in path.rglob("*") if p.is_file())
    if not names:
        raise ValueError("Empty input tree")
    result = {name: file_pin(path / name, root) for name in names}
    after = sorted(str(p.relative_to(path)) for p in path.rglob("*") if p.is_file())
    if names != after:
        raise ValueError("Input tree membership changed")
    if len({row["path"] for row in result.values()}) != len(result):
        raise ValueError("Aliased input files")
    return result


def literal_assignment(source, name):
    matches = [
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    if len(matches) != 1:
        raise ValueError("Ambiguous source assignment")
    return ast.literal_eval(matches[0])


def task_names(mapping_source, benchmark_source):
    mapping = literal_assignment(mapping_source, "libero_task_map")
    orders = literal_assignment(benchmark_source, "task_orders")
    names = mapping["libero_spatial"]
    if (
        len(names) != 10
        or len(set(names)) != 10
        or orders[0] != list(range(10))
        or any(not isinstance(name, str) or Path(name).name != name for name in names)
    ):
        raise ValueError("Unsupported default Spatial task order")
    return names


class ArrayOnlyUnpickler(pickle.Unpickler):
    """Accept only the NumPy array/dtype globals present in pinned state assets."""

    def find_class(self, module, name):
        import numpy as np

        multiarray = importlib.import_module(
            "numpy._core.multiarray"
            if np.__version__.split(".")[0] == "2"
            else "numpy.core.multiarray"
        )
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): multiarray._reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("_codecs", "encode"): codecs.encode,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Unsupported state serialization global: {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, pid):
        raise ValueError("Tensor/storage references are not supported")


def array_states(raw):
    import numpy as np

    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("State archive exceeds data-only budget")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or len(names) != 2:
            raise ValueError("Unsupported state archive members")
        payloads = [name for name in names if name.endswith("/data.pkl")]
        versions = [name for name in names if name.endswith("/version")]
        if len(payloads) != 1 or len(versions) != 1:
            raise ValueError("Unsupported state archive format")
        if any(archive.getinfo(name).file_size > 2 * 1024 * 1024 for name in names):
            raise ValueError("Expanded archive exceeds budget")
        stream = io.BytesIO(archive.read(payloads[0]))
        states = ArrayOnlyUnpickler(stream).load()
        if stream.read():
            raise ValueError("Trailing serialized state data")
    if (
        not isinstance(states, np.ndarray)
        or states.ndim != 2
        or states.shape[0] < 5
        or states.shape[1] == 0
        or states.dtype.kind != "f"
        or not np.isfinite(states).all()
    ):
        raise ValueError("Expected finite floating state-vector matrix")
    return states


def state_pins(path, root):
    from georeuse.experiments.baseline_query_timing import state_fingerprint

    path = contained(path, root)
    pin = file_pin(path, root)
    raw = path.read_bytes()
    if len(raw) != pin["bytes"] or hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError("State asset changed before decoding")
    states = array_states(raw)
    fingerprints = [state_fingerprint(state) for state in states[:5]]
    if len({row["sha256"] for row in fingerprints}) != 5:
        raise ValueError("Duplicate proposed state vectors")
    return {
        "file": pin,
        "available_shape": list(states.shape),
        "dtype": str(states.dtype),
        "selected_indices": list(range(5)),
        "selected_vectors": fingerprints,
        "reader": "restricted NumPy-only pickle; no Torch/model/simulator import",
    }


def audit(root, checkpoint, libero, config, upstream):
    started = time.monotonic()
    root = Path(root).resolve()
    checkpoint, libero, config, upstream = (
        contained(path, root) for path in (checkpoint, libero, config, upstream)
    )
    source_paths = [
        libero / "benchmark/__init__.py",
        libero / "benchmark/libero_suite_task_map.py",
        libero / "__init__.py",
        upstream / "experiments/robot/openvla_utils.py",
        upstream / "experiments/robot/libero/run_libero_eval.py",
    ]
    sources = {str(path): file_pin(path, root) for path in source_paths}
    snapshots = {str(path): path.read_text() for path in source_paths}
    if any(
        hashlib.sha256(snapshots[str(path)].encode()).hexdigest() != sources[str(path)]["sha256"]
        for path in source_paths
    ):
        raise ValueError("Source snapshot changed")
    import yaml

    config_pin = file_pin(config, root)
    config_bytes = config.read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != config_pin["sha256"]:
        raise ValueError("LIBERO config changed")
    paths = yaml.safe_load(config_bytes)
    state_root = contained(paths["init_states"], root)
    bddl_root = contained(paths["bddl_files"], root)
    names = task_names(snapshots[str(source_paths[1])], snapshots[str(source_paths[0])])
    tasks = {
        str(index): {
            "name": name,
            "states": state_pins(state_root / "libero_spatial" / f"{name}.pruned_init", root),
            "bddl": file_pin(bddl_root / "libero_spatial" / f"{name}.bddl", root),
        }
        for index, name in enumerate(names)
    }
    checkpoint_pins = tree_pins(checkpoint, root)
    for path, pin in sources.items():
        if file_pin(path, root) != pin:
            raise ValueError("Source changed during audit")
    if file_pin(config, root) != config_pin:
        raise ValueError("Config changed during audit")
    return {
        "kind": "read-only-input-preflight-not-loader-consumption-proof",
        "checkpoint": str(checkpoint),
        "checkpoint_files": checkpoint_pins,
        "checkpoint_file_count": len(checkpoint_pins),
        "checkpoint_bytes": sum(row["bytes"] for row in checkpoint_pins.values()),
        "sources": sources,
        "source_snapshots": snapshots,
        "libero_config": config_pin,
        "libero_config_snapshot": config_bytes.decode(),
        "default_task_order": list(range(10)),
        "tasks": tasks,
        "selected_task_state_indices": 50,
        "seed_repeats_are_independent_states": False,
        "elapsed_cpu_read_seconds": time.monotonic() - started,
        "launch_ready": False,
        "stage1_exit_certified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "libero", "config", "upstream", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.root.resolve() not in (
        Path("/home/satyam/Documents/AI.703"),
        Path("/rhome/satyam/projects/georeuse-vla"),
    ):
        raise ValueError("Unauthorized audit root")
    output = contained(args.output, args.root)
    if output.exists():
        raise ValueError("Never overwrite an audit")
    result = audit(args.root, args.checkpoint, args.libero, args.config, args.upstream)
    result["analyzer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with output.open("x") as sink:
        json.dump(result, sink, indent=2, sort_keys=True, allow_nan=False)
        sink.write("\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "checkpoint_file_count",
                    "checkpoint_bytes",
                    "selected_task_state_indices",
                    "elapsed_cpu_read_seconds",
                    "launch_ready",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
