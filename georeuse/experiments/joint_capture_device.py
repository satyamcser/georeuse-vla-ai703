"""Physical renderer binding for the opt-in joint frame/feature diagnostic."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
from importlib import import_module
from pathlib import Path

from analysis.stage1_renderer_ray_contract import (
    check_foreign_compute,
    verify_egl_device,
)

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
_OWNED_MANIFESTS = {}


def guard_joint_capture_device(args):
    """No-op unless all three observation channels are explicitly enabled."""
    if not all(
        getattr(args, name, None) is not None
        for name in (
            "vision_boundary_trace",
            "frame_coherence_trace",
            "sensor_origin_trace",
        )
    ):
        return None
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selected.isdigit() or os.environ.get("MUJOCO_EGL_DEVICE_ID") != selected:
        raise ValueError("Joint capture requires explicit matching physical CUDA/EGL selection")
    root = args.local_log_dir.resolve()
    if not root.is_relative_to(ROOT):
        raise ValueError("Joint device evidence must stay under the project")
    path = root / "joint_renderer_device.json"
    owned = _OWNED_MANIFESTS.get(path)
    if path.exists() and (owned is None or owned[0] != os.getpid() or path.read_text() != owned[1]):
        raise ValueError("Never overwrite joint device evidence")
    selected_uuid = subprocess.check_output(
        ["nvidia-smi", "-i", selected, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).strip()
    check_foreign_compute(selected_uuid)
    context = import_module("robosuite.renderers.context.egl_context")
    sources = {}
    for name, value in (
        ("egl", context),
        ("uuid_guard", verify_egl_device),
        ("integration", guard_joint_capture_device),
    ):
        source = Path(inspect.getfile(value)).resolve()
        if not source.is_relative_to(ROOT):
            raise ValueError("Loaded renderer guard source outside project")
        sources[name] = {
            "path": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    # The imported context class has not created a GL context; verify its device first.
    device = verify_egl_device(context.EGL, int(selected), selected_uuid)
    manifest = {
        "device": device,
        "loaded_sources": sources,
        "scope": "joint observation diagnostic; verified before rendering context",
    }
    serialized = json.dumps(manifest, indent=2) + "\n"
    if owned is not None:
        if not path.exists() or owned[1] != serialized:
            raise ValueError("Joint device evidence changed during repeated import")
        return manifest
    root.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    _OWNED_MANIFESTS[path] = (os.getpid(), serialized)
    return manifest
