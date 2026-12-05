"""Same-rollout geometry traces for VLA-Cache post-attention candidates."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from georeuse.cache import CacheTokenMove
from georeuse.experiments.libero_correspondence import (
    _capture_calibrated_frames,
    _correspondence_payload,
    summarize_token_correspondence,
)
from georeuse.experiments.vla_cache_attention_probe import TaskRelevantSelectionSummary
from georeuse.experiments.vla_cache_geometry_join import (
    join_post_attention_tokens_with_geometry,
)
from georeuse.geometry import (
    TokenCorrespondence,
    camera_is_static,
    correspond_tokens,
    correspond_tokens_static_camera,
    static_camera_grid_supported,
)
from georeuse.transport import TransportAction
from georeuse.types import ObservationFrame, TokenGrid

STREAM_TO_CAMERA = {
    "primary": "agentview",
    "wrist": "robot0_eye_in_hand",
}


class SameFrameGeometryTracer:
    """Trace geometry joins at the exact cached-query points of a rollout."""

    def __init__(
        self,
        *,
        trace_path: Path | str,
        depth_tolerance_m: float = 0.03,
        token_grid_rows: int = 16,
        token_grid_cols: int = 16,
        kv_trace_full_moves: bool = True,
        kv_trace_enabled: bool = True,
        geometry_trace_detail: str = "full",
        timing_trace_detail: str = "none",
        defer_correspondence: bool = False,
        static_camera_short_circuit: bool = False,
        static_camera_atol: float = 0.0,
    ) -> None:
        if depth_tolerance_m < 0.0:
            raise ValueError("depth_tolerance_m must be non-negative")
        if geometry_trace_detail not in {"full", "summary", "none"}:
            raise ValueError("geometry_trace_detail must be one of: full, summary, none")
        if timing_trace_detail not in {"none", "summary"}:
            raise ValueError("timing_trace_detail must be one of: none, summary")
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.depth_tolerance_m = depth_tolerance_m
        self.token_grid_rows = token_grid_rows
        self.token_grid_cols = token_grid_cols
        self.kv_trace_full_moves = bool(kv_trace_full_moves)
        self.kv_trace_enabled = bool(kv_trace_enabled)
        self.geometry_trace_detail = geometry_trace_detail
        self.timing_trace_detail = timing_trace_detail
        self.defer_correspondence = defer_correspondence
        # Default-off: skip reprojection for a camera whose intrinsics and pose
        # match the previous cache epoch. The depth/occlusion check still runs.
        # atol=0.0 (bitwise) is the exact-equivalence setting; atol>0 accepts
        # near-static poses and can differ from eager at tolerance boundaries.
        if static_camera_atol < 0.0:
            raise ValueError("static_camera_atol must be non-negative")
        self.static_camera_short_circuit = bool(static_camera_short_circuit)
        self.static_camera_atol = float(static_camera_atol)
        self._env: Any | None = None
        self._camera_height: int | None = None
        self._camera_width: int | None = None
        self._previous_frames: dict[str, ObservationFrame] = {}
        self._pending_frame_pairs: dict[
            str, tuple[ObservationFrame, ObservationFrame, TokenGrid]
        ] = {}
        self._previous_frames_before_defer: dict[str, ObservationFrame] | None = None
        self._current_correspondences: dict[str, TokenCorrespondence] = {}
        self._current_correspondence_summaries: dict[str, object] = {}
        self._current_geometry_joins: dict[str, object] = {}
        self._pending_selection_summaries: list[object] = []
        self._pending_kv_moves: list[CacheTokenMove] = []
        self._pending_wrist_risk_decisions: dict[str, object] = {}
        self._current_timing: dict[str, float | int] = {}
        self._query_index = -1
        self._record_index = 0
        self.geometry_capture_observer = None
        self.metric_depth_observer = None

    def set_env(self, env: Any, *, camera_height: int, camera_width: int) -> None:
        self._env = env
        self._camera_height = int(camera_height)
        self._camera_width = int(camera_width)
        self._previous_frames = {}
        self._pending_frame_pairs.clear()
        self._previous_frames_before_defer = None
        self._current_correspondences = {}
        self._current_correspondence_summaries = {}
        self._current_geometry_joins = {}
        self._pending_selection_summaries = []
        self._pending_kv_moves = []
        self._pending_wrist_risk_decisions = {}
        self._current_timing = {}
        self._query_index = -1

    def before_get_action(self, *, reset_history: bool = False) -> None:
        started = time.perf_counter()
        if self._env is None or self._camera_height is None or self._camera_width is None:
            return
        if reset_history:
            self._previous_frames = {}
        self._query_index += 1
        self._pending_selection_summaries = []
        self._pending_kv_moves = []
        self._pending_wrist_risk_decisions = {}
        self._current_geometry_joins = {}
        self._current_timing = {}
        self._pending_frame_pairs.clear()
        self._previous_frames_before_defer = (
            self._previous_frames if self.defer_correspondence else None
        )
        current_frames = self._capture_current_frames()
        self._current_correspondences = {}
        self._current_correspondence_summaries = {}
        grid = TokenGrid(
            rows=self.token_grid_rows,
            cols=self.token_grid_cols,
            image_height=self._camera_height,
            image_width=self._camera_width,
        )
        if self._can_defer(current_frames):
            self._pending_frame_pairs = {
                stream: (previous, current_frames[stream], grid)
                for stream, previous in self._previous_frames.items()
                if stream in STREAM_TO_CAMERA and stream in current_frames
            }
        else:
            for stream in STREAM_TO_CAMERA:
                previous = self._previous_frames.get(stream)
                current = current_frames.get(stream)
                if previous is not None and current is not None:
                    self._compute_correspondence(stream, previous, current, grid)
        self._previous_frames = current_frames
        self._add_timing("before_get_action_ms", _elapsed_ms(started))

    def _can_defer(self, current_frames: dict[str, ObservationFrame]) -> bool:
        if (
            not self.defer_correspondence
            or self.geometry_trace_detail != "none"
            or self.timing_trace_detail != "none"
            or self.geometry_capture_observer is not None
            or self.metric_depth_observer is not None
        ):
            return False
        # Retain eager error handling for incomplete or incompatible input pairs.
        for stream, previous in self._previous_frames.items():
            current = current_frames.get(stream)
            if stream not in STREAM_TO_CAMERA or current is None:
                continue
            if previous.depth_m is None or current.depth_m is None:
                return False
            for frame in (previous, current):
                if (frame.intrinsics.height, frame.intrinsics.width) != (
                    self._camera_height, self._camera_width
                ):
                    return False
        return True

    def _compute_correspondence(
        self, stream: str, previous: ObservationFrame, current: ObservationFrame, grid: TokenGrid
    ) -> None:
        correspondence_started = time.perf_counter()
        if (
            self.static_camera_short_circuit
            and previous.depth_m is not None
            and current.depth_m is not None
            and static_camera_grid_supported(grid)
            and camera_is_static(previous, current, atol=self.static_camera_atol)
        ):
            correspondence = correspond_tokens_static_camera(
                previous, current, grid, grid, target_depth_tolerance_m=self.depth_tolerance_m
            )
            self._increment_timing("static_camera_short_circuit_count", 1)
            self._increment_timing(f"static_camera_short_circuit_{stream}_count", 1)
        else:
            correspondence = correspond_tokens(
                previous, current, grid, grid, target_depth_tolerance_m=self.depth_tolerance_m
            )
        self._add_timing("correspondence_ms", _elapsed_ms(correspondence_started))
        self._add_timing(f"correspondence_{stream}_ms", _elapsed_ms(correspondence_started))
        self._current_correspondences[stream] = correspondence
        summary_started = time.perf_counter()
        self._current_correspondence_summaries[stream] = summarize_token_correspondence(
            correspondence
        )
        self._add_timing("correspondence_summary_ms", _elapsed_ms(summary_started))
        if self.geometry_trace_detail == "full":
            artifact_started = time.perf_counter()
            self._write_correspondence_artifact(stream, correspondence)
            self._add_timing("correspondence_artifact_ms", _elapsed_ms(artifact_started))

    def on_selection(self, selection_summary: object) -> None:
        self._pending_selection_summaries.append(selection_summary)
        self._increment_timing("selection_count", 1)

    def same_token_filtered_token_ids(self, selection_summary: object) -> list[int] | None:
        """Return original VLA token ids that are geometry-safe same-token reuse."""

        summary = _as_mapping(selection_summary)
        join = self._geometry_join(selection_summary)
        if join is None:
            return None
        token_offset = int(summary["token_offset"])
        allowed_raw_patches = {
            decision.source_token_index
            for decision in join.plan.decisions
            if decision.action is TransportAction.SAME_TOKEN_REUSE
        }
        filtered_token_ids = []
        for patch_id in summary["remaining_patch_ids"]:
            raw_patch_id = _rotate_patch_id_180(
                int(patch_id),
                rows=self.token_grid_rows,
                cols=self.token_grid_cols,
            )
            if raw_patch_id in allowed_raw_patches:
                filtered_token_ids.append(int(patch_id) + token_offset)
        return filtered_token_ids

    def transport_target_filtered_token_ids(self, selection_summary: object) -> list[int] | None:
        """Return current VLA token ids accepted by same-token or target transport.

        This is a conservative transport bridge for the upstream VLA-Cache pruning
        interface. Same-token entries keep their current position. Transported
        entries are expressed as the geometry target position in the current
        image. If the target position is in the stream's top-attention set, it is
        omitted so task-relevant current tokens remain recomputed.
        """

        summary = _as_mapping(selection_summary)
        join = self._geometry_join(selection_summary)
        if join is None:
            return None
        token_offset = int(summary["token_offset"])
        top_attention_patches = {
            int(patch_id) for patch_id in summary.get("top_attention_patch_ids", ())
        }
        filtered_token_ids = []
        for decision in join.plan.decisions:
            if not decision.reusable or decision.target_token_index is None:
                continue
            target_vla_patch_id = _rotate_patch_id_180(
                decision.target_token_index,
                rows=self.token_grid_rows,
                cols=self.token_grid_cols,
            )
            if target_vla_patch_id in top_attention_patches:
                continue
            filtered_token_ids.append(target_vla_patch_id + token_offset)
        return sorted(dict.fromkeys(filtered_token_ids))

    def kv_transport_target_filtered_token_ids(
        self,
        selection_summary: object,
    ) -> list[int] | None:
        """Return transport-target ids and stage corresponding KV moves."""

        token_ids = self.transport_target_filtered_token_ids(selection_summary)
        self._pending_kv_moves.extend(self.kv_transport_token_moves(selection_summary))
        return token_ids

    def risk_aware_transport_target_filtered_token_ids(
        self,
        selection_summary: object,
        wrist_risk_policy: Any,
    ) -> list[int] | None:
        """Return GeoReuse ids unless the wrist risk policy chooses fallback."""

        decision = self.wrist_risk_decision(selection_summary, wrist_risk_policy)
        if decision is not None and not decision.use_georeuse:
            return None
        return self.transport_target_filtered_token_ids(selection_summary)

    def risk_aware_kv_transport_target_filtered_token_ids(
        self,
        selection_summary: object,
        wrist_risk_policy: Any,
    ) -> list[int] | None:
        """Return GeoReuse ids and stage KV moves unless wrist risk falls back."""

        decision = self.wrist_risk_decision(selection_summary, wrist_risk_policy)
        if decision is not None and not decision.use_georeuse:
            return None
        return self.kv_transport_target_filtered_token_ids(selection_summary)

    def wrist_risk_decision(self, selection_summary: object, wrist_risk_policy: Any):
        """Evaluate and record a per-query wrist-risk decision."""

        summary = _as_mapping(selection_summary)
        stream = str(summary["stream"])
        join = self._geometry_join(selection_summary)
        if join is None:
            return None
        correspondence_summary = self._current_correspondence_summaries.get(stream)
        decision_started = time.perf_counter()
        decision = wrist_risk_policy.decide(
            stream=stream,
            geometry_summary=asdict(join.summary),
            correspondence_summary=(
                asdict(correspondence_summary)
                if correspondence_summary is not None
                else None
            ),
        )
        self._add_timing("wrist_risk_decision_ms", _elapsed_ms(decision_started))
        self._add_timing(
            f"wrist_risk_decision_{stream}_ms",
            _elapsed_ms(decision_started),
        )
        self._pending_wrist_risk_decisions[stream] = decision
        return decision

    def kv_transport_token_moves(self, selection_summary: object) -> list[CacheTokenMove]:
        """Return previous-cache source to current target token moves."""

        started = time.perf_counter()
        summary = _as_mapping(selection_summary)
        join = self._geometry_join(selection_summary)
        if join is None:
            return []
        token_offset = int(summary["token_offset"])
        top_attention_patches = {
            int(patch_id) for patch_id in summary.get("top_attention_patch_ids", ())
        }
        moves = []
        for decision in join.plan.decisions:
            if (
                decision.action is not TransportAction.TRANSPORT
                or decision.target_token_index is None
            ):
                continue
            source_vla_patch_id = _rotate_patch_id_180(
                decision.source_token_index,
                rows=self.token_grid_rows,
                cols=self.token_grid_cols,
            )
            target_vla_patch_id = _rotate_patch_id_180(
                decision.target_token_index,
                rows=self.token_grid_rows,
                cols=self.token_grid_cols,
            )
            if target_vla_patch_id in top_attention_patches:
                continue
            moves.append(
                CacheTokenMove(
                    source_token_id=source_vla_patch_id + token_offset,
                    target_token_id=target_vla_patch_id + token_offset,
                )
            )
        self._add_timing("kv_move_staging_ms", _elapsed_ms(started))
        self._increment_timing("kv_move_staging_calls", 1)
        self._increment_timing("kv_move_staging_moves", len(moves))
        return moves

    def drain_pending_kv_moves(self) -> list[CacheTokenMove]:
        """Return and clear staged KV moves for the current model query."""

        moves = self._pending_kv_moves
        self._pending_kv_moves = []
        return moves

    def after_get_action(self) -> None:
        started = time.perf_counter()
        if self.geometry_trace_detail == "none":
            self._pending_frame_pairs.clear()
            self._previous_frames_before_defer = None
            self._pending_selection_summaries = []
            self._add_timing("after_get_action_ms", _elapsed_ms(started))
            self._write_timing_record()
            return
        for selection_summary in self._pending_selection_summaries:
            summary = _as_mapping(selection_summary)
            stream = str(summary["stream"])
            join = self._geometry_join(selection_summary)
            if join is None:
                self._write_record(
                    {
                        "record_index": self._record_index,
                        "query_index": self._query_index,
                        "stream": stream,
                        "status": "missing_previous_geometry",
                        "selection_summary": dict(summary),
                    }
                )
                continue
            record = {
                "record_index": self._record_index,
                "query_index": self._query_index,
                "stream": stream,
                "status": "ok",
                "selection_summary": (
                    dict(summary)
                    if self.geometry_trace_detail == "full"
                    else _compact_selection_summary(summary)
                ),
                "correspondence_summary": asdict(
                    self._current_correspondence_summaries[stream]
                ),
                "geometry_join_summary": asdict(join.summary),
                "wrist_risk_decision": (
                    asdict(self._pending_wrist_risk_decisions[stream])
                    if stream in self._pending_wrist_risk_decisions
                    else None
                ),
                "patch_orientation_note": (
                    "VLA patch ids were rotated 180 degrees into raw robosuite "
                    "camera patch coordinates before geometry joining."
                ),
            }
            if self.geometry_trace_detail == "full":
                record["candidate_patch_ids_raw"] = list(join.candidate_patch_ids)
            record_started = time.perf_counter()
            self._write_record(record)
            self._add_timing("geometry_trace_record_ms", _elapsed_ms(record_started))
        self._pending_selection_summaries = []
        self._add_timing("after_get_action_ms", _elapsed_ms(started))
        self._write_timing_record()

    def abort_deferred_query(self) -> None:
        """Keep the frame from the last completed action and discard staged work."""
        if self._previous_frames_before_defer is not None:
            self._previous_frames = self._previous_frames_before_defer
        self._previous_frames_before_defer = None
        self._pending_frame_pairs.clear()
        self._current_correspondences.clear()
        self._current_correspondence_summaries.clear()
        self._current_geometry_joins.clear()
        self._pending_selection_summaries.clear()
        self._pending_kv_moves.clear()
        self._pending_wrist_risk_decisions.clear()

    def _geometry_join(self, selection_summary: object):
        summary = _as_mapping(selection_summary)
        stream = str(summary["stream"])
        pair = self._pending_frame_pairs.pop(stream, None)
        if pair is not None:
            try:
                self._compute_correspondence(stream, *pair)
            except Exception:
                # A failed geometry query must not promote its frames for the next query.
                self.abort_deferred_query()
                raise
        correspondence = self._current_correspondences.get(stream)
        if correspondence is None:
            return None
        cached = self._current_geometry_joins.get(stream)
        if cached is not None:
            self._increment_timing("geometry_join_cache_hits", 1)
            return cached
        started = time.perf_counter()
        token_offset = int(summary["token_offset"])
        raw_token_ids = _vla_patch_ids_to_raw_token_ids(
            summary["remaining_patch_ids"],
            token_offset=token_offset,
            rows=self.token_grid_rows,
            cols=self.token_grid_cols,
        )
        join = join_post_attention_tokens_with_geometry(
            stream=stream,
            remaining_token_ids=raw_token_ids,
            token_offset=token_offset,
            correspondence=correspondence,
        )
        self._add_timing("geometry_join_ms", _elapsed_ms(started))
        self._add_timing(f"geometry_join_{stream}_ms", _elapsed_ms(started))
        self._increment_timing("geometry_join_calls", 1)
        self._current_geometry_joins[stream] = join
        return join

    def record_model_action_ms(self, elapsed_ms: float) -> None:
        """Record the wrapped upstream get_action duration for this query."""

        self._add_timing("model_action_ms", elapsed_ms)

    def write_kv_transport_record(
        self,
        *,
        moves: list[CacheTokenMove],
        transport_summary: object,
    ) -> None:
        """Write one JSONL record for actual KV-cache transport."""

        if not self.kv_trace_enabled:
            return
        path = self.trace_path.parent / "vla_cache_kv_transport_trace.jsonl"
        record = {
            "query_index": self._query_index,
            "move_count": len(moves),
            "transport_summary": asdict(transport_summary),
        }
        if self.kv_trace_full_moves:
            record["moves"] = [asdict(move) for move in moves]
        started = time.perf_counter()
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._add_timing("kv_transport_record_ms", _elapsed_ms(started))

    def _capture_current_frames(self) -> dict[str, ObservationFrame]:
        started = time.perf_counter()
        camera_names = tuple(STREAM_TO_CAMERA.values())
        observer_options = {}
        if self.metric_depth_observer is not None:
            observer_options["metric_depth_observer"] = self.metric_depth_observer
        captured = _capture_calibrated_frames(
            self._env,
            camera_names=camera_names,
            camera_height=self._camera_height,
            camera_width=self._camera_width,
            timestamp_s=float(self._query_index),
            **observer_options,
        )
        total_elapsed_ms = _elapsed_ms(started)
        self._add_timing("capture_frames_ms", total_elapsed_ms)
        self._add_timing("capture_frame_batch_ms", total_elapsed_ms)
        if self.geometry_capture_observer is not None:
            self.geometry_capture_observer(captured, self._env, self._query_index)
        frames = {}
        for stream, camera_name in STREAM_TO_CAMERA.items():
            frames[stream] = captured[camera_name][2]
        return frames

    def _write_correspondence_artifact(
        self,
        stream: str,
        correspondence: TokenCorrespondence,
    ) -> None:
        path = (
            self.trace_path.parent
            / f"geometry_correspondence_query_{self._query_index:04d}_{stream}.json"
        )
        path.write_text(
            json.dumps(_correspondence_payload(correspondence), sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _write_record(self, record: dict[str, object]) -> None:
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._record_index += 1

    def _add_timing(self, name: str, elapsed_ms: float) -> None:
        self._current_timing[name] = float(self._current_timing.get(name, 0.0)) + elapsed_ms

    def _increment_timing(self, name: str, amount: int) -> None:
        self._current_timing[name] = int(self._current_timing.get(name, 0)) + int(amount)

    def _write_timing_record(self) -> None:
        if self.timing_trace_detail == "none" or self._query_index < 0:
            return
        path = self.trace_path.parent / "vla_cache_geometry_timing_trace.jsonl"
        record = {
            "query_index": self._query_index,
            "pending_selection_count": len(self._pending_selection_summaries),
            "timing_ms": {
                key: value
                for key, value in sorted(self._current_timing.items())
                if key.endswith("_ms")
            },
            "counts": {
                key: value
                for key, value in sorted(self._current_timing.items())
                if not key.endswith("_ms")
            },
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _vla_patch_ids_to_raw_token_ids(
    patch_ids: object,
    *,
    token_offset: int,
    rows: int,
    cols: int,
) -> list[int]:
    raw_token_ids = []
    for patch_id in patch_ids:
        raw_patch_id = _rotate_patch_id_180(int(patch_id), rows=rows, cols=cols)
        raw_token_ids.append(raw_patch_id + token_offset)
    return raw_token_ids


def _rotate_patch_id_180(patch_id: int, *, rows: int, cols: int) -> int:
    if patch_id < 0 or patch_id >= rows * cols:
        raise ValueError("patch_id out of range")
    row, col = divmod(patch_id, cols)
    rotated_row = rows - 1 - row
    rotated_col = cols - 1 - col
    return rotated_row * cols + rotated_col


def _as_mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, TaskRelevantSelectionSummary):
        # Selection fields are scalars and immutable tuples; recursive copying is unnecessary.
        return {field.name: getattr(value, field.name) for field in fields(value)}
    return asdict(value)


def _compact_selection_summary(summary: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in dict(summary).items()
        if key not in {"remaining_patch_ids", "remaining_token_ids", "top_attention_patch_ids"}
    }
