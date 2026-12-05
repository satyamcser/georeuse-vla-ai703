"""CPU shadow of memoizing unchanged source-depth projections at a fixed pose."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from analysis.geometry_defer_saved_replay import ReplayTracer, load_queries
from georeuse.experiments.libero_correspondence import summarize_token_correspondence
from georeuse.geometry import projection
from georeuse.policy import WristRiskPolicy
from georeuse.types import CameraIntrinsics, ObservationFrame, SE3Transform, TokenGrid

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE_M = 0.03


def pose_key(frame):
    pose = frame.world_from_camera
    return frame.intrinsics, pose.rotation.tobytes(), pose.translation.tobytes()


class FixedCameraMemo:
    """Cache one source projection per token. Recheck visibility against fresh depth."""

    def __init__(self, grid):
        self.grid = grid
        self.pixels = projection.token_center_pixels(grid)
        self.ids = np.arange(grid.token_count, dtype=np.int64)
        self.xs = np.rint(self.pixels[:, 0]).astype(np.int64).clip(0, grid.image_width - 1)
        self.ys = np.rint(self.pixels[:, 1]).astype(np.int64).clip(0, grid.image_height - 1)
        self.key = None
        self.source_depth = None
        self.reused = 0
        self.projected = 0
        self.fallbacks = 0

    def __call__(self, source, target, *, tolerance=TOLERANCE_M):
        key = pose_key(source)
        if (
            key != pose_key(target) or source.depth_m is None or target.depth_m is None
            or tolerance < 0
            or (source.intrinsics.height, source.intrinsics.width)
            != (self.grid.image_height, self.grid.image_width)
        ):
            self.key = None
            self.fallbacks += 1
            return projection.correspond_tokens(
                source, target, self.grid, self.grid, target_depth_tolerance_m=tolerance
            )
        depth = source.depth_m[self.ys, self.xs]
        valid = projection.valid_depth_mask(depth.reshape(-1, 1)).ravel()
        if self.key != key:
            self.key = key
            self.source_depth = None
            count = self.grid.token_count
            self.world = np.full((count, 3), np.nan)
            self.target_pixels = np.full((count, 2), np.nan)
            self.target_depth = np.full(count, np.nan)
            self.in_bounds = np.zeros(count, dtype=bool)
            self.target_indices = np.full(count, -1, dtype=np.int64)
        changed = (
            np.ones(depth.shape, dtype=bool) if self.source_depth is None
            else depth.view(np.uint64) != self.source_depth.view(np.uint64)
        )
        self.reused += int((~changed & valid).sum())
        self.projected += int((changed & valid).sum())
        invalidated = changed & ~valid
        self.world[invalidated] = np.nan
        self.target_pixels[invalidated] = np.nan
        self.target_depth[invalidated] = np.nan
        self.in_bounds[invalidated] = False
        self.target_indices[invalidated] = -1
        refresh = changed & valid
        if np.any(refresh):
            camera = projection.backproject_pixels(self.pixels[refresh], depth[refresh], source.intrinsics)
            world = source.world_from_camera.transform_points(camera)
            projected = projection.project_world_points(world, target.world_from_camera, target.intrinsics)
            self.world[refresh] = world
            self.target_pixels[refresh] = projected.pixels
            self.target_depth[refresh] = projected.depth_m
            self.in_bounds[refresh] = projected.in_bounds
            self.target_indices[refresh] = projection.token_indices_for_pixels(projected.pixels, self.grid)
        self.source_depth = depth
        visible = projection._visibility_mask_from_projection(
            projection.ProjectionResult(self.target_pixels, self.target_depth, self.in_bounds),
            target.intrinsics,
            depth_m=target.depth_m,
            tolerance_m=tolerance,
        )
        return projection.TokenCorrespondence(
            self.ids.copy(), self.target_indices.copy(), self.pixels.copy(),
            self.target_pixels.copy(), self.world.copy(),
            valid & visible & (self.target_indices >= 0),
        )


def assert_same(expected, candidate):
    for field in (
        "source_token_indices", "target_token_indices", "source_pixels", "target_pixels",
        "world_points_m", "valid_mask",
    ):
        left, right = getattr(expected, field), getattr(candidate, field)
        if left.shape != right.shape or left.dtype != right.dtype or left.tobytes() != right.tobytes():
            raise ValueError(f"Projection bytes changed at {field}")


class MemoReplayTracer(ReplayTracer):
    def __init__(self, queries, output, *, memoize):
        super().__init__(queries, output, defer=False)
        self.memo = FixedCameraMemo(TokenGrid(16, 16, 256, 256)) if memoize else None

    def _compute_correspondence(self, stream, previous, current, grid):
        if self.memo is not None and stream == "primary":
            computed = self.memo(previous, current, tolerance=self.depth_tolerance_m)
        else:
            computed = projection.correspond_tokens(
                previous, current, grid, grid, target_depth_tolerance_m=self.depth_tolerance_m
            )
        self._current_correspondences[stream] = computed
        self._current_correspondence_summaries[stream] = summarize_token_correspondence(computed)


def replay(queries, output, *, memoize, check=False):
    tracer = MemoReplayTracer(queries, output, memoize=memoize)
    policy = WristRiskPolicy()
    outputs = []
    previous = None
    grid = TokenGrid(16, 16, 256, 256)
    for frames, selections in queries:
        tracer.before_get_action()
        if check and previous is not None:
            for stream, frame in frames.items():
                assert_same(
                    projection.correspond_tokens(
                        previous[stream], frame, grid, grid, target_depth_tolerance_m=TOLERANCE_M
                    ),
                    tracer._current_correspondences[stream],
                )
        for stream, selection in selections.items():
            tokens = tracer.risk_aware_kv_transport_target_filtered_token_ids(selection, policy)
            outputs.append((tokens, tracer._pending_wrist_risk_decisions.get(stream)))
        outputs.append(tracer.drain_pending_kv_moves())
        tracer.after_get_action()
        previous = frames
    return outputs, tracer.memo


def edge_cases():
    grid = TokenGrid(7, 9, 7, 9)
    intrinsics = CameraIntrinsics(width=9, height=7, cx=4.5, cy=3.5, fx=6, fy=6)
    angle = 0.73
    c, s = np.cos(angle), np.sin(angle)
    pose = SE3Transform(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([1., 2., 8.]))
    source_depth = np.linspace(0.4, 2.0, 63).reshape(7, 9)
    frame = ObservationFrame(np.zeros((7, 9, 3), dtype=np.uint8), source_depth, intrinsics, pose, 0.)
    memo = FixedCameraMemo(grid)
    cases = 0
    for direction in (-np.inf, np.inf):
        target = replace(frame, depth_m=np.nextafter(source_depth - TOLERANCE_M, direction))
        for source in (frame, frame, replace(frame, depth_m=source_depth * (source_depth > 0.8)), frame):
            actual = memo(source, target)
            expected = projection.correspond_tokens(
                source, target, grid, grid, target_depth_tolerance_m=TOLERANCE_M
            )
            assert_same(expected, actual)
            # Caller mutation of returned arrays must never poison the memo.
            actual.target_pixels[:] = -17
            cases += 1
    moved = replace(frame, world_from_camera=SE3Transform.identity())
    for target in (moved, frame):
        assert_same(
            projection.correspond_tokens(
                frame, target, grid, grid, target_depth_tolerance_m=TOLERANCE_M
            ),
            memo(frame, target),
        )
        cases += 1
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    if not output.is_relative_to(ROOT / "runs"):
        parser.error("Output must be under project runs")
    queries = load_queries()
    path = output.with_suffix(".unused")
    with output.open("x") as handle:
        report = {
            "scope": "Paired CPU replay on verified saved frames. No capture, model or CUDA.",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "projection_sha256": hashlib.sha256(Path(projection.__file__).read_bytes()).hexdigest(),
        }
        try:
            expected, _ = replay(queries, path, memoize=False)
            actual, memo = replay(queries, path, memoize=True, check=True)
            if expected != actual:
                raise ValueError("Recorded reuse masks, risk decisions, or KV moves changed")
            report.update(
                edge_cases=edge_cases(), saved_pairs=len(queries) - 1,
                memo_reused_valid_tokens=memo.reused, memo_projected_valid_tokens=memo.projected,
                memo_fallbacks=memo.fallbacks,
            )
            samples = [[], []]
            for block in range(33):
                for slot in ((0, 1) if block % 2 == 0 else (1, 0)):
                    start = perf_counter_ns()
                    replay(queries, path, memoize=bool(slot))
                    if block >= 12:
                        samples[slot].append((perf_counter_ns() - start) / len(queries) / 1e6)
            report.update(
                status="complete", reference_ms_per_query=samples[0], memo_ms_per_query=samples[1],
                median_paired_delta_ms_per_query=median(
                    new - old for old, new in zip(*samples, strict=True)
                ),
            )
        except Exception as error:
            report.update(status="failed", error=str(error))
            raise
        finally:
            json.dump(report, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
