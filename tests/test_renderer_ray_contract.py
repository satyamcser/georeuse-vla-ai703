import ctypes
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.stage1_renderer_ray_contract import (
    LANDMARKS,
    cuda_device_uuid,
    project_world,
    raw_pixels_to_cv,
    summarize_plane,
    toy_xml,
    verify_egl_device,
    world_rays,
)


def test_toy_scene_is_asymmetric_and_has_two_known_cameras_and_no_assets():
    root = ET.fromstring(toy_xml())
    assert {node.attrib["name"] for node in root.findall("worldbody/camera")} == {"front", "tilted"}
    assert root.find("asset") is None
    for index, point in enumerate(LANDMARKS):
        node = root.find(f"worldbody/geom[@name='mark{index}']")
        pos = np.array(node.attrib["pos"].split(), dtype=float)
        size = np.array(node.attrib["size"].split(), dtype=float)
        np.testing.assert_allclose(point, pos + [0, 0, size[2]])


@pytest.mark.parametrize("shape", [(128, 128), (96, 160)])
def test_raw_row_bridge_half_centers_and_plane_depth_roundtrip(shape):
    height, width = shape
    angle = 0.13
    rotation = np.array(
        [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    )
    pose = np.eye(4)
    pose[:3, :3] = rotation @ np.diag([1, -1, -1])
    pose[:3, 3] = [0.1, -0.1, 3]
    k = np.array([[height, 0, width / 2], [0, height, height / 2], [0, 0, 1.0]])
    rows, cols = np.indices(shape)
    pixels = raw_pixels_to_cv(rows.ravel(), cols.ravel(), height)
    origin, directions = world_rays(pixels, k, pose)
    metric = (-origin[2] / directions[:, 2]).reshape(shape)
    points = origin + metric.ravel()[:, None] * directions
    for index in (0, len(points) // 2, len(points) - 1):
        np.testing.assert_allclose(project_world(points[index], k, pose), pixels[index, :2])
    correct = summarize_plane(
        rows.ravel(), cols.ravel(), metric, k, pose, height, bridge=True, half_pixel=True
    )
    wrong_axis = summarize_plane(
        rows.ravel(), cols.ravel(), metric, k, pose, height, bridge=False, half_pixel=True
    )
    wrong_center = summarize_plane(
        rows.ravel(), cols.ravel(), metric, k, pose, height, bridge=True, half_pixel=False
    )
    assert correct["max_axial_depth_error_m"] < 1e-12
    assert wrong_axis["max_axial_depth_error_m"] > 0.1
    assert wrong_center["max_axial_depth_error_m"] > 0.001
    np.testing.assert_array_equal(
        raw_pixels_to_cv(np.array([0, height - 1]), np.array([0, width - 1]), height)[:, :2],
        [[0.5, height - 0.5], [width - 0.5, 0.5]],
    )


def test_project_behind_camera_rejected():
    with pytest.raises(ValueError):
        project_world([0, 0, -1], np.eye(3), np.eye(4))


def test_egl_query_unavailable_fails_before_context():
    with pytest.raises(ValueError, match="mapping"):
        verify_egl_device(
            SimpleNamespace(
                eglQueryDevicesEXT=lambda: [object()], eglGetProcAddress=lambda name: None
            ),
            0,
            "GPU-selected",
        )
    with pytest.raises(ValueError, match="unavailable"):
        verify_egl_device(SimpleNamespace(eglQueryDevicesEXT=lambda: []), 1, "GPU-selected")


@pytest.mark.parametrize("actual_uuid", ["GPU-selected", "GPU-other"])
def test_egl_cuda_guard_resolves_visible_ordinal_and_requires_exact_uuid(actual_uuid):
    query_type = ctypes.CFUNCTYPE(
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)
    )

    @query_type
    def query(device, attribute, out):
        assert device == 2 and attribute == 0x323A
        out[0] = 0  # Visible ordinal 0 can be physical GPU1.
        return 1

    egl = SimpleNamespace(
        eglQueryDevicesEXT=lambda: [ctypes.c_void_p(1), ctypes.c_void_p(2)],
        eglGetProcAddress=lambda name: ctypes.cast(query, ctypes.c_void_p).value,
    )

    def resolve(ordinal):
        assert ordinal == 0
        return actual_uuid

    if actual_uuid != "GPU-selected":
        with pytest.raises(ValueError, match="mismatch"):
            verify_egl_device(egl, 1, "GPU-selected", resolve_uuid=resolve)
    else:
        result = verify_egl_device(egl, 1, "GPU-selected", resolve_uuid=resolve)
        assert result["verified_before_context"] and result["physical_uuid"] == "GPU-selected"


@pytest.mark.parametrize("failure", [None, "init", "device", "uuid"])
def test_cuda_uuid_resolution_uses_driver_queries_not_context_creation(monkeypatch, failure):
    events = []

    def init(flags):
        events.append("init")
        return int(failure == "init")

    def device(out, ordinal):
        events.append("device")
        assert ordinal == 0
        ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = 7
        return int(failure == "device")

    def get_uuid(out, dev):
        events.append("uuid")
        assert dev.value == 7
        ctypes.memmove(out, bytes(range(16)), 16)
        return int(failure == "uuid")

    driver = SimpleNamespace(cuInit=init, cuDeviceGet=device, cuDeviceGetUuid=get_uuid)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: driver)
    if failure:
        with pytest.raises(ValueError, match="failed"):
            cuda_device_uuid(0)
    else:
        assert cuda_device_uuid(0) == "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f"
        assert events == ["init", "device", "uuid"]
