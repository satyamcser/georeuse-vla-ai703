"""Report exact GenerateConfig callable/closure metadata without constructing a policy."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import FunctionType

ROOT = Path("/rhome/satyam/projects/georeuse-vla")


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CUDA must be hidden")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise ValueError("Single-thread CPU environment required")
    for name in (
        "TMPDIR",
        "PYTHONPYCACHEPREFIX",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "HF_HOME",
        "TRANSFORMERS_CACHE",
        "HF_MODULES_CACHE",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "LIBERO_CONFIG_PATH",
    ):
        if not Path(os.environ[name]).resolve().is_relative_to(ROOT):
            raise ValueError(f"Contained path required: {name}")

    from experiments.robot.libero import run_libero_eval as upstream

    rows = {}
    for name in ("__init__", "__repr__", "__eq__"):
        function = vars(upstream.GenerateConfig)[name]
        rows[name] = {
            "code_filename": function.__code__.co_filename,
            "qualname": function.__qualname__,
            "defaults_type": type(function.__defaults__).__name__,
            "kwdefaults_type": type(function.__kwdefaults__).__name__,
            "closure": [
                {
                    "type": type(value).__name__,
                    "code_filename": value.__code__.co_filename
                    if type(value) is FunctionType
                    else None,
                    "qualname": getattr(value, "__qualname__", None),
                }
                for cell in function.__closure__ or ()
                for value in (cell.cell_contents,)
            ],
        }
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
