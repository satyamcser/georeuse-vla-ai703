"""Renderer-only landmark/plane probe; no task model or production intervention."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import inspect
import json
import os
import subprocess
import uuid
from pathlib import Path

import numpy as np

ROOT = Path("/rhome/satyam/projects/georeuse-vla")
LANDMARKS = ((-0.4, 0.35, 0.31), (0.45, -0.25, 0.51), (0.2, 0.5, 0.71))


def toy_xml():
    return """<mujoco model="ray-contract">
    <compiler angle="degree"/>
    <statistic extent="5"/>
    <visual><global offwidth="256" offheight="256"/>
      <quality offsamples="0"/><map znear="0.01" zfar="10"/></visual>
    <worldbody>
      <light pos="0 0 4"/>
      <camera name="front" pos="0 0 3" quat="1 0 0 0" fovy="45"/>
      <camera name="tilted" pos="0.15 -0.1 3" euler="8 -6 12" fovy="45"/>
      <geom name="plane" type="plane" size="4 4 0.1" rgba="0.4 0.4 0.4 1"/>
      <geom name="mark0" type="box" pos="-0.4 0.35 0.3" size="0.08 0.06 0.01" rgba="1 0 0 1"/>
      <geom name="mark1" type="box" pos="0.45 -0.25 0.5" size="0.07 0.09 0.01" rgba="0 1 0 1"/>
      <geom name="mark2" type="box" pos="0.2 0.5 0.7" size="0.06 0.07 0.01" rgba="0 0 1 1"/>
    </worldbody></mujoco>"""


def raw_pixels_to_cv(rows, cols, height, *, bridge=True, half_pixel=True):
    """Corner-origin CV coordinates from raw bottom-up integer array indices."""
    offset = 0.5 if half_pixel else 0.0
    y = height - (rows + offset) if bridge else rows + offset
    return np.stack((cols + offset, y, np.ones_like(cols)), axis=-1)


def world_rays(pixels, intrinsics, world_from_cv):
    directions = pixels @ np.linalg.inv(intrinsics).T @ world_from_cv[:3, :3].T
    return world_from_cv[:3, 3], directions


def project_world(point, intrinsics, world_from_cv):
    point = np.asarray(point, dtype=np.float64)
    camera = world_from_cv[:3, :3].T @ (point - world_from_cv[:3, 3])
    if camera[2] <= 0:
        raise ValueError("Landmark is not in front of the camera")
    pixel = intrinsics @ camera
    return pixel[:2] / pixel[2]


def summarize_plane(rows, cols, metric, intrinsics, pose, height, *, bridge, half_pixel):
    pixels = raw_pixels_to_cv(rows, cols, height, bridge=bridge, half_pixel=half_pixel)
    origin, directions = world_rays(pixels, intrinsics, pose)
    expected = -origin[2] / directions[:, 2]
    points = origin + metric[rows, cols, None] * directions
    error = np.abs(metric[rows, cols] - expected)
    return {
        "samples": int(len(rows)),
        "mean_axial_depth_error_m": float(error.mean()),
        "max_axial_depth_error_m": float(error.max()),
        "max_world_plane_residual_m": float(np.abs(points[:, 2]).max()),
    }


def source_pin(value):
    path = Path(value) if isinstance(value, (str, Path)) else Path(inspect.getfile(value))
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Loaded dependency outside project: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def cuda_device_uuid(ordinal):
    """Resolve CUDA visibility remapping without creating a CUDA context."""
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", driver.cuDeviceGetUuid)
    get_uuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
    device = ctypes.c_int()
    value = (ctypes.c_ubyte * 16)()
    if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), ordinal):
        raise ValueError("CUDA driver device resolution failed")
    if get_uuid(ctypes.byref(value), device):
        raise ValueError("CUDA driver UUID query failed")
    return "GPU-" + str(uuid.UUID(bytes=bytes(value)))


def verify_egl_device(egl, selected, selected_uuid, *, resolve_uuid=cuda_device_uuid):
    """Match EGL's visibility-relative CUDA ordinal to the inventoried UUID."""
    devices = egl.eglQueryDevicesEXT()
    if not 0 <= selected < len(devices):
        raise ValueError("Selected EGL device index unavailable")
    query_type = ctypes.CFUNCTYPE(
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)
    )
    address = egl.eglGetProcAddress("eglQueryDeviceAttribEXT")
    if not address:
        raise ValueError("Cannot verify physical EGL/CUDA device mapping")
    query = query_type(address)
    ordinal = ctypes.c_ssize_t(-1)
    if not query(devices[selected], 0x323A, ctypes.byref(ordinal)) or ordinal.value < 0:
        raise ValueError("EGL CUDA ordinal query failed")
    actual_uuid = resolve_uuid(ordinal.value)
    if actual_uuid != selected_uuid:
        raise ValueError(f"EGL/CUDA UUID mismatch: selected={selected_uuid}, actual={actual_uuid}")
    return {
        "egl_device_index": selected,
        "cuda_visibility_ordinal": ordinal.value,
        "physical_uuid": actual_uuid,
        "attribute": "EGL_CUDA_DEVICE_NV",
        "verified_before_context": True,
    }


def check_foreign_compute(uuid):
    apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for row in apps.splitlines():
        fields = [field.strip() for field in row.split(",")]
        if len(fields) == 2 and fields[0] == uuid and fields[1] != str(os.getpid()):
            raise ValueError("Foreign selected-GPU compute occupant; no further renders")


def run(root):
    from georeuse.experiments.contained_import_logging import (
        contained_robosuite_logging,
        validate_loaded_robosuite_logger,
    )
    from georeuse.experiments.libero_correspondence import _metric_depth_from_normalized

    selected = int(os.environ["CUDA_VISIBLE_DEVICES"])
    if os.environ.get("MUJOCO_EGL_DEVICE_ID") != str(selected):
        raise ValueError("Explicit matching physical renderer GPU required")
    uuid = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(selected),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    check_foreign_compute(uuid)
    with contained_robosuite_logging(root / "logs") as redirected:
        import mujoco
        from robosuite import macros
        from robosuite.renderers.context import egl_context
        from robosuite.utils import binding_utils, camera_utils
    validate_loaded_robosuite_logger(root / "logs")
    pins = {
        "binding": source_pin(binding_utils),
        "calibration": source_pin(camera_utils),
        "egl": source_pin(egl_context),
        "macros": source_pin(macros),
        "mujoco": source_pin(mujoco),
        "probe": source_pin(__file__),
        "metric_conversion": source_pin(_metric_depth_from_normalized),
    }
    for binary in sorted(Path(mujoco.__file__).parent.glob("libmujoco.so*")):
        pins[binary.name] = source_pin(binary)
    expected = {
        "binding": "f282a5a48dd215363ce3f981ce4126d91639c6e00fa530f0615cd5ab598372a8",
        "calibration": "320d1fccc23ea09334d747093c12ec014fdad072b71308026cf1dfe48db98afb",
    }
    if any(pins[name]["sha256"] != digest for name, digest in expected.items()):
        raise ValueError("Actual loaded renderer/calibration source differs from audited pins")
    manifest = {
        "scope": "toy renderer only; not task frame or neural registration",
        "loaded_sources": pins,
        "mujoco_version": mujoco.__version__,
        "image_convention": macros.IMAGE_CONVENTION,
        "log_redirects": list(redirected),
        "device": None,
        "thresholds": {"plane_error_m": 0.0001, "landmark_centroid_px": 1.5},
        "physical_task_registration_validated": False,
    }
    (root / "loaded_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["device"] = verify_egl_device(egl_context.EGL, selected, uuid)
    (root / "loaded_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root / "scene.xml").write_text(toy_xml())
    sim = binding_utils.MjSim.from_xml_string(toy_xml())
    context = binding_utils.MjRenderContextOffscreen(
        sim, device_id=selected, max_width=256, max_height=256
    )
    arrays, cases = {}, []
    try:
        for camera in ("front", "tilted"):
            for width, height in ((128, 128), (160, 96)):
                tag = f"{camera}_{width}x{height}"
                check_foreign_compute(uuid)
                segmentation, normalized = sim.render(
                    width=width,
                    height=height,
                    camera_name=camera,
                    depth=True,
                    segmentation=True,
                    device_id=selected,
                )
                rgb = sim.render(width=width, height=height, camera_name=camera, device_id=selected)
                intrinsics = camera_utils.get_camera_intrinsic_matrix(sim, camera, height, width)
                pose = camera_utils.get_camera_extrinsic_matrix(sim, camera)
                metric = _metric_depth_from_normalized(sim, normalized)
                for name, value in (
                    ("rgb", rgb),
                    ("segmentation", segmentation),
                    ("normalized_depth", normalized),
                    ("metric_depth", metric),
                    ("intrinsics", intrinsics),
                    ("world_from_cv", pose),
                ):
                    arrays[f"{tag}_{name}"] = np.array(value, copy=True)
                mask = (segmentation[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (
                    segmentation[:, :, 1] == sim.model.geom_name2id("plane")
                )
                rows, cols = np.where(mask)
                if len(rows) < 100:
                    raise ValueError("Insufficient rendered plane samples")
                candidates = {}
                for name, bridge, half in (
                    ("cv_bridge_half_center", True, True),
                    ("no_row_bridge_half_center", False, True),
                    ("cv_bridge_integer_center", True, False),
                ):
                    candidates[name] = summarize_plane(
                        rows, cols, metric, intrinsics, pose, height, bridge=bridge, half_pixel=half
                    )
                landmarks = []
                for index, point in enumerate(LANDMARKS):
                    mask = (segmentation[:, :, 0] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (
                        segmentation[:, :, 1] == sim.model.geom_name2id(f"mark{index}")
                    )
                    rr, cc = np.where(mask)
                    if not len(rr):
                        raise ValueError("Known landmark not rendered")
                    pixels = raw_pixels_to_cv(rr, cc, height)
                    observed = pixels[:, :2].mean(axis=0)
                    expected_pixel = project_world(point, intrinsics, pose)
                    landmarks.append(
                        {
                            "geom": f"mark{index}",
                            "pixels": int(len(rr)),
                            "expected_cv_corner_pixel": expected_pixel.tolist(),
                            "observed_cv_corner_centroid": observed.tolist(),
                            "centroid_error_px": float(np.linalg.norm(observed - expected_pixel)),
                        }
                    )
                passed = (
                    candidates["cv_bridge_half_center"]["max_axial_depth_error_m"] < 0.0001
                    and max(row["centroid_error_px"] for row in landmarks) < 1.5
                )
                cases.append(
                    {
                        "case": tag,
                        "candidates": candidates,
                        "landmarks": landmarks,
                        "predeclared_gate_passed": passed,
                    }
                )
    except BaseException as error:
        np.savez_compressed(root / "partial_frames.npz", **arrays)
        (root / "partial_result.json").write_text(
            json.dumps(
                {
                    **manifest,
                    "cases": cases,
                    "complete": False,
                    "error": f"{type(error).__name__}:{error}",
                },
                indent=2,
            )
            + "\n"
        )
        raise
    finally:
        # Release only this probe's context through its original destructor.
        sim._render_context_offscreen = None
        del context
    np.savez_compressed(root / "frames.npz", **arrays)
    result = {
        **manifest,
        "cases": cases,
        "gate_passed": all(row["predeclared_gate_passed"] for row in cases),
        "frames_sha256": hashlib.sha256((root / "frames.npz").read_bytes()).hexdigest(),
    }
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"cases": len(cases), "gate_passed": result["gate_passed"]}))
    return result["gate_passed"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    if not root.is_relative_to(ROOT / "runs") or (root / "result.json").exists():
        raise ValueError("Use a new guarded project run root")
    os.chdir(root)
    try:
        return 0 if run(root) else 1
    except BaseException as error:
        (root / "failure.json").write_text(
            json.dumps(
                {
                    "complete": False,
                    "error": f"{type(error).__name__}:{error}",
                },
                indent=2,
            )
            + "\n"
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
