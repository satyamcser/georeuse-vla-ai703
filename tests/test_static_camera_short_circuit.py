"""Static-camera short-circuit must reproduce eager decisions and never fire on motion."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from georeuse.experiments.vla_cache_rollout_geometry import SameFrameGeometryTracer
from georeuse.geometry import (
    camera_is_static,
    correspond_tokens,
    correspond_tokens_static_camera,
)
from georeuse.policy import WristRiskPolicy
from georeuse.types import CameraIntrinsics, ObservationFrame, SE3Transform, TokenGrid

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.03
GRID = TokenGrid(8, 8, 32, 32)


def _pose(dx: float = 0.0, angle: float = 0.41) -> SE3Transform:
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return SE3Transform(rotation, np.array([0.3 + dx, -0.2, 1.1]))


def _frame(depth: np.ndarray, pose: SE3Transform, t: float = 0.0) -> ObservationFrame:
    return ObservationFrame(
        rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        depth_m=depth,
        intrinsics=CameraIntrinsics(width=32, height=32, fx=30.0, fy=30.0, cx=16.0, cy=16.0),
        world_from_camera=pose,
        timestamp_s=t,
    )


def _scene_depth() -> np.ndarray:
    ys, xs = np.mgrid[0:32, 0:32]
    depth = 0.8 + 0.01 * xs + 0.005 * ys
    depth[0:4, 0:4] = 0.0  # invalid source depth
    depth[28:, 28:] = 0.0  # second invalid band (finite by type contract)
    return depth


def _assert_same_decisions(eager, fast) -> None:
    assert np.array_equal(eager.valid_mask, fast.valid_mask)
    assert np.array_equal(eager.target_token_indices, fast.target_token_indices)
    assert eager.world_points_m.tobytes() == fast.world_points_m.tobytes()
    np.testing.assert_allclose(eager.target_pixels, fast.target_pixels, atol=1e-9, equal_nan=True)


def test_static_camera_with_moving_object_matches_eager() -> None:
    source_depth = _scene_depth()
    target_depth = source_depth.copy()
    target_depth[10:20, 10:20] -= 0.2  # an object moved toward the camera: occludes
    target_depth[20:24, 4:12] += 0.5  # an object moved away: still visible
    source, target = _frame(source_depth, _pose()), _frame(target_depth, _pose(), 1.0)
    assert camera_is_static(source, target)
    eager = correspond_tokens(source, target, GRID, GRID, target_depth_tolerance_m=TOL)
    fast = correspond_tokens_static_camera(source, target, GRID, GRID, target_depth_tolerance_m=TOL)
    _assert_same_decisions(eager, fast)
    # Not a blind identity: occluded tokens are rejected in both paths.
    assert 0 < int(fast.valid_mask.sum()) < GRID.token_count - 4


@pytest.mark.parametrize("direction", [-np.inf, np.inf])
def test_depth_tolerance_edge_matches_eager(direction: float) -> None:
    source_depth = _scene_depth()
    target_depth = np.nextafter(source_depth - TOL, direction)
    source, target = _frame(source_depth, _pose()), _frame(target_depth, _pose(), 1.0)
    eager = correspond_tokens(source, target, GRID, GRID, target_depth_tolerance_m=TOL)
    fast = correspond_tokens_static_camera(source, target, GRID, GRID, target_depth_tolerance_m=TOL)
    _assert_same_decisions(eager, fast)


@pytest.mark.parametrize("dx", [0.03, 0.05, 2e-6])
def test_moved_camera_is_not_static(dx: float) -> None:
    source = _frame(_scene_depth(), _pose())
    target = _frame(_scene_depth(), _pose(dx=dx), 1.0)
    assert not camera_is_static(source, target, atol=1e-6)
    assert not camera_is_static(source, replace(target, intrinsics=CameraIntrinsics(
        width=32, height=32, fx=31.0, fy=30.0, cx=16.0, cy=16.0)))


def test_static_tolerance_and_bitwise_modes() -> None:
    source = _frame(_scene_depth(), _pose())
    nudged = _frame(_scene_depth(), _pose(dx=5e-7), 1.0)
    assert camera_is_static(source, nudged, atol=1e-6)
    assert not camera_is_static(source, nudged, atol=0.0)
    assert camera_is_static(source, _frame(_scene_depth(), _pose(), 1.0), atol=0.0)
    with pytest.raises(ValueError):
        camera_is_static(source, nudged, atol=-1.0)


def _selection(stream: str) -> dict:
    return {"stream": stream, "token_offset": 1, "remaining_patch_ids": list(range(0, 64, 3)),
            "top_attention_patch_ids": [5, 6]}


def _run_tracer(frames_seq, *, short_circuit: bool, tmp_path: Path):
    tracer = SameFrameGeometryTracer(
        trace_path=tmp_path / f"g{int(short_circuit)}.jsonl", token_grid_rows=8, token_grid_cols=8,
        geometry_trace_detail="none", static_camera_short_circuit=short_circuit,
    )
    captures = iter(frames_seq)
    tracer._capture_current_frames = lambda: next(captures)
    tracer.set_env(object(), camera_height=32, camera_width=32)
    policy = WristRiskPolicy()
    outputs, counts = [], []
    for _ in frames_seq:
        tracer.before_get_action()
        for stream in ("primary", "wrist"):
            tokens = tracer.risk_aware_kv_transport_target_filtered_token_ids(
                _selection(stream), policy
            )
            decision = tracer._pending_wrist_risk_decisions.get(stream)
            outputs.append((tokens, None if decision is None else
                            (decision.use_georeuse, decision.reason)))
        outputs.append(tracer.drain_pending_kv_moves())
        counts.append({k: v for k, v in tracer._current_timing.items() if "short_circuit" in k})
        tracer.after_get_action()
    return outputs, counts


def test_tracer_flag_default_off_and_moved_camera_never_short_circuits(tmp_path: Path) -> None:
    assert SameFrameGeometryTracer(trace_path=tmp_path / "x.jsonl").static_camera_short_circuit is False
    depth = _scene_depth()
    moving_object = depth.copy()
    moving_object[8:16, 8:16] -= 0.3
    seq = [
        {"primary": _frame(depth, _pose(), t), "wrist": _frame(depth, _pose(dx=0.2 * t), t)}
        for t in range(3)
    ]
    seq[2]["primary"] = _frame(moving_object, _pose(), 2.0)
    eager, eager_counts = _run_tracer(seq, short_circuit=False, tmp_path=tmp_path)
    fast, fast_counts = _run_tracer(seq, short_circuit=True, tmp_path=tmp_path)
    assert eager == fast
    assert all(not c for c in eager_counts)
    assert sum(c.get("static_camera_short_circuit_primary_count", 0) for c in fast_counts) == 2
    assert sum(c.get("static_camera_short_circuit_wrist_count", 0) for c in fast_counts) == 0
    # The moved wrist case is a real non-identity mapping, so an identity
    # short-circuit there would have been wrong.
    moved = correspond_tokens(seq[0]["wrist"], seq[1]["wrist"], GRID, GRID,
                              target_depth_tolerance_m=TOL)
    valid = moved.valid_mask
    assert valid.any()
    assert np.any(moved.target_token_indices[valid] != moved.source_token_indices[valid])


REPLAY_RUN = ROOT / "artifacts/remote/stage1-joint-frame-feature-20261004-host81-gpu1-1528"


@pytest.mark.skipif(not REPLAY_RUN.exists(), reason="saved replay capture not present")
def test_saved_replay_decisions_identical(tmp_path: Path) -> None:
    from analysis.geometry_static_camera_replay import load_queries, replay

    queries = load_queries()
    eager, _, _ = replay(queries, tmp_path / "e.unused", short_circuit=False)
    fast, _, tracer = replay(queries, tmp_path / "f.unused", short_circuit=True)
    assert eager == fast
    counts = [row.get("static_camera_short_circuit_primary_count", 0) for row in tracer.timing_rows]
    wrist = [row.get("static_camera_short_circuit_wrist_count", 0) for row in tracer.timing_rows]
    assert sum(counts) == 9 and sum(wrist) == 0
