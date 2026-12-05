"""Validate a pinned comparison reference with imports and zero model construction."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import socket
import sys
from pathlib import Path

PROJECT = Path("/rhome/satyam/projects/georeuse-vla")
UPSTREAM = (
    PROJECT / "third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft"
)
LIBERO = PROJECT / "third_party/LIBERO_archive_8f1084e3132a39270c3a13ebe37270a43ece2a01"


def main():
    run = Path(__file__).resolve().parent
    if run.parent != PROJECT / "runs":
        raise ValueError("Unique contained CPU import audit root required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("OMP_NUM_THREADS") != "1":
        raise ValueError("Offline single-threaded probe with CUDA hidden required")
    if any(os.environ.get(k) != "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise ValueError("Offline hub and Transformers required")

    raw = (run / "python-book.json").read_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    if len(sys.argv) != 2 or pin != sys.argv[1]:
        raise ValueError("Independently pinned Python book required")
    with (run / "runner_pid.txt").open("x") as sink:
        sink.write(f"{os.getpid()}\n")
    book = json.loads(raw)
    files = {
        origin["path"]
        for spec in book["classes"].values()
        for row in spec["methods"].values()
        for origin in row.values()
        if "path" in origin
    }
    files.update(spec["origin"]["path"] for spec in book["endpoints"].values())
    files.update(book["generated_dataclasses"]["cfg"].values())
    for name in sorted(files):
        path = Path(name)
        if (
            path.resolve() != path
            or not path.is_relative_to(PROJECT)
            or hashlib.sha256(path.read_bytes()).hexdigest() != book["sources"].get(name)
        ):
            raise ValueError(f"Original method or endpoint source pin differs: {name}")

    overlay = run / "overlay"
    os.chdir(UPSTREAM)
    sys.path[:0] = [str(UPSTREAM), str(overlay), str(PROJECT / "repo"), str(LIBERO),
                    os.environ["HF_MODULES_CACHE"]]
    georeuse_experiments = importlib.import_module("georeuse.experiments")
    georeuse_experiments.__path__.insert(0, str(overlay / "georeuse/experiments"))
    from georeuse.experiments.baseline_python_reference import (
        PythonReferenceWitness,
        _export,
        _methods,
        _origin,
    )
    from georeuse.experiments.contained_import_logging import (
        contained_robosuite_logging,
        validate_loaded_robosuite_logger,
    )

    status = {
        "scope": "live CPU imports only",
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "python_book_sha256": pin,
        "class_exports_checked": 0,
        "endpoint_exports_checked": 0,
        "method_origins_checked": 0,
        "model_constructions": 0,
        "inference_calls": 0,
        "differences": {},
        "reference_valid": False,
    }
    try:
        with contained_robosuite_logging(run / "import-logs"):
            importlib.import_module("experiments.robot.libero.run_libero_eval")
            for row in (*book["classes"].values(), *book["endpoints"].values()):
                importlib.import_module(row["module"])
        validate_loaded_robosuite_logger(run / "import-logs")
        seen = set()
        for role, spec in book["classes"].items():
            cls, _ = _export({"module": spec["module"], "name": spec["name"]})
            mro = [base.__module__ + "." + base.__qualname__ for base in cls.__mro__]
            if mro != spec["mro"]:
                status["differences"][f"class:{role}"] = {"actual_mro": mro, "declared_mro": spec["mro"]}
            status["class_exports_checked"] += 1
            for base, label in zip(cls.__mro__, mro, strict=True):
                if base is object or label in seen or label not in spec["methods"]:
                    continue
                seen.add(label)
                expected = spec["methods"][label]
                methods = _methods(base)
                actual = {
                    name: expected[name] if "generated" in expected.get(name, {}) else _origin(pair[1])
                    for name, pair in methods.items()
                }
                differences = {
                    name: {"actual": actual.get(name), "declared": expected.get(name)}
                    for name in sorted(actual.keys() | expected.keys())
                    if actual.get(name) != expected.get(name)
                }
                if differences:
                    status["differences"][f"methods:{label}"] = differences
                status["method_origins_checked"] += len(actual)
        for role, spec in book["endpoints"].items():
            function, _ = _export({"module": spec["module"], "name": spec["name"]})
            actual = _origin(function)
            if actual != spec["origin"]:
                status["differences"][f"endpoint:{role}"] = {"actual": actual, "declared": spec["origin"]}
            status["endpoint_exports_checked"] += 1
        if not status["differences"]:
            witness = PythonReferenceWitness(book)
            try:
                witness.validate()
                status["reference_valid"] = True
            finally:
                witness.close()
                status["reference_status"] = witness.summary()
    except Exception as error:
        status["error"] = f"{type(error).__name__}: {error}"
    status["cuda_initialized"] = sys.modules["torch"].cuda.is_initialized() if "torch" in sys.modules else False
    with (run / "import-audit.json").open("x") as sink:
        json.dump(status, sink, sort_keys=True, indent=2)
        sink.write("\n")
    return 0 if status["reference_valid"] and not status["cuda_initialized"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
