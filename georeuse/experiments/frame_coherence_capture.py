"""Opt-in private observation snapshots; never refresh sensors or change policy."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np

from georeuse.experiments.temporal_frame_protocol import image_fingerprint

CAMERAS = {"primary": "agentview", "wrist": "robot0_eye_in_hand"}
POLICY_IMAGES = {"primary": "full_image", "wrist": "wrist_image"}


def _source_pin(value):
    path = Path(inspect.getfile(inspect.unwrap(value))).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def pin_frame_sources(upstream):
    return {name: _source_pin(getattr(upstream, name)) for name in (
        "prepare_observation", "get_action", "get_libero_image", "get_libero_wrist_image",
    )}


def passive_geometry_runtime_facts(env):
    """Read existing state and loaded source objects; never call sensors or import robosuite."""
    facts = {"physical_registration_validated": False, "unknown_fields": []}
    macros = sys.modules.get("robosuite.macros")
    facts["image_convention"] = getattr(macros, "IMAGE_CONVENTION", None)
    if facts["image_convention"] is None:
        facts["unknown_fields"].append("image_convention")
    owner = env.env
    facts["sensor_sources"] = {}
    for camera in CAMERAS.values():
        for suffix in ("image", "depth"):
            name = f"{camera}_{suffix}"
            observable = getattr(owner, "_observables", {}).get(name)
            sensor = getattr(observable, "_sensor", None)
            try:
                facts["sensor_sources"][name] = _source_pin(sensor)
            except (TypeError, OSError):
                facts["unknown_fields"].append(name)
    sim = getattr(env, "sim", None)
    data = getattr(sim, "data", None)
    for name in ("time", "qpos", "qvel", "cam_xpos", "cam_xmat"):
        value = getattr(data, name, None)
        if value is None:
            facts["unknown_fields"].append(f"sim_{name}")
        else:
            facts[f"sim_{name}"] = np.asarray(value).tolist()
    model = getattr(sim, "model", None)
    camera_names = getattr(model, "camera_names", None)
    if camera_names is not None:
        facts["sim_camera_names"] = list(camera_names)
    stat = getattr(model, "stat", None)
    clipping = getattr(getattr(model, "vis", None), "map", None)
    facts["depth_conversion"] = {
        "extent": getattr(stat, "extent", None),
        "znear": getattr(clipping, "znear", None),
        "zfar": getattr(clipping, "zfar", None),
    }
    for name, value in facts["depth_conversion"].items():
        if value is None:
            facts["unknown_fields"].append(f"depth_{name}")
        else:
            facts["depth_conversion"][name] = float(value)
    camera_utils = sys.modules.get("robosuite.utils.camera_utils")
    facts["calibration_sources"] = {}
    for name in ("get_camera_intrinsic_matrix", "get_camera_extrinsic_matrix",
                 "get_camera_transform_matrix"):
        try:
            facts["calibration_sources"][name] = _source_pin(getattr(camera_utils, name))
        except (AttributeError, TypeError, OSError):
            facts["unknown_fields"].append(name)
    if macros is not None:
        facts["macros_source"] = _source_pin(macros)
    logger = sys.modules.get("robosuite.utils.log_utils")
    if logger is not None:
        facts["logger_source"] = _source_pin(logger)
    return facts


class FrameCoherenceCapture:
    """Bind prepared raw observations and an existing geometry refresh to queries."""

    def __init__(self, path, *, loaded_sources=None, preparation_facts=None,
                 sensor_origin_reader=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sink = self.path.open("x", encoding="utf-8")
        self.pending = None
        self.active = None
        self.last_cache = None
        self.episode = -1
        self.query = 0
        self.hooks = []
        self.closed = False
        self.preparation_facts = preparation_facts
        self.sensor_origin_reader = sensor_origin_reader
        self._write({
            "kind": "header", "schema_version": 1,
            "scope": "instrumented observation coherence; not production latency",
            "camera_order": list(CAMERAS), "loaded_sources": loaded_sources or {},
            "conditioning": "existing preparation and geometry refresh only; no extra refresh",
        })

    def _write(self, row):
        self.sink.write(json.dumps(row, sort_keys=True) + "\n")
        self.sink.flush()

    @staticmethod
    def _snapshot(value):
        array = np.array(value, copy=True, order="C")
        if array.dtype.hasobject:
            raise ValueError("Only numeric observation arrays can be captured")
        array.setflags(write=False)
        return array

    def wrap_prepare(self, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if self.closed or self.active is not None:
                raise ValueError("Preparation must be outside an active query")
            self.pending = None
            observation = args[0] if args else kwargs["obs"]
            snapshots = {}
            facts = (json.loads(json.dumps(self.preparation_facts()))
                     if self.preparation_facts is not None else None)
            origins = (self.sensor_origin_reader(observation)
                       if self.sensor_origin_reader is not None else None)
            for stream, camera in CAMERAS.items():
                for suffix, label in (("image", "rgb"), ("depth", "normalized_depth")):
                    key = f"{camera}_{suffix}"
                    if key in observation:
                        snapshots[f"model_raw_{stream}_{label}"] = self._snapshot(observation[key])
            for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"):
                if key in observation:
                    snapshots[f"model_raw_{key}"] = self._snapshot(observation[key])
            result = function(*args, **kwargs)
            prepared = result[0]
            images = {stream: prepared[key] for stream, key in POLICY_IMAGES.items()}
            for stream, image in images.items():
                snapshots[f"prepared_{stream}_rgb"] = self._snapshot(image)
            if "state" in prepared:
                snapshots["prepared_state"] = self._snapshot(prepared["state"])
            self.pending = {"images": images, "arrays": snapshots, "runtime_facts": facts}
            if self.sensor_origin_reader is not None:
                self.pending["sensor_origins"] = origins
            return result
        return wrapped

    def record_geometry(self, captured, *, runtime_facts, geometry_query):
        """Observe the caller's already-captured tuples; does not access a simulator."""
        if self.active is None:
            return
        if type(geometry_query) is not int or geometry_query < 0:
            raise ValueError("Geometry query must be a nonnegative integer")
        if "geometry_query" in self.active["row"]:
            raise ValueError("Only one geometry capture is supported per query")
        arrays = self.active["arrays"]
        self.active["row"]["geometry_query"] = int(geometry_query)
        self.active["row"]["runtime_facts"] = json.loads(json.dumps(runtime_facts))
        for stream, camera in CAMERAS.items():
            observation, calibration, frame = captured[camera]
            if self.sensor_origin_reader is not None:
                context = self.sensor_origin_reader(observation)
                self.active["row"].setdefault("geometry_sensor_origins", {})[stream] = {
                    "context": {key: value for key, value in context.items() if key != "streams"},
                    "origins": context["streams"][stream],
                }
            calibration = calibration[camera] if camera in calibration else calibration
            arrays[f"geometry_{stream}_rgb"] = self._snapshot(frame.rgb)
            if frame.depth_m is not None:
                arrays[f"geometry_{stream}_depth_m"] = self._snapshot(frame.depth_m)
            arrays[f"geometry_{stream}_intrinsics"] = self._snapshot(calibration["intrinsics"])
            arrays[f"geometry_{stream}_world_from_camera"] = self._snapshot(
                calibration["world_from_camera"]
            )
            for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"):
                if observation is not None and key in observation:
                    arrays[f"geometry_{stream}_{key}"] = self._snapshot(observation[key])

    def wrap_action(self, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if self.closed or self.active is not None:
                raise ValueError("One non-nested query scope required")
            observation = args[2] if len(args) > 2 else kwargs["observation"]
            cache = kwargs.get("last_caches")
            if cache is None:
                self.episode += 1
                self.query = 0
            elif self.episode < 0:
                self.episode = 0
            key = self.episode, self.query
            pending, self.pending = self.pending, None
            images = {stream: observation[name] for stream, name in POLICY_IMAGES.items()}
            arrays = {f"query_{stream}_rgb": self._snapshot(image)
                      for stream, image in images.items()}
            bound = pending is not None and all(
                images[stream] is pending["images"][stream]
                and image_fingerprint(images[stream]) == image_fingerprint(
                    pending["arrays"][f"prepared_{stream}_rgb"]
                ) for stream in CAMERAS
            )
            if bound and "prepared_state" in pending["arrays"]:
                bound = "state" in observation and image_fingerprint(observation["state"]) == (
                    image_fingerprint(pending["arrays"]["prepared_state"])
                )
            if bound:
                arrays.update(pending["arrays"])
            row = {
                "kind": "query", "episode": key[0], "query": key[1],
                "has_cache": cache is not None,
                "cache_envelope_known": cache is None or cache is self.last_cache,
                "prepared_source_bound": bool(bound), "succeeded": False,
                "preparation_runtime_facts": pending["runtime_facts"] if bound else None,
                "physical_registration_validated": False,
            }
            if self.sensor_origin_reader is not None:
                row["model_sensor_origins"] = pending.get("sensor_origins") if bound else None
            self.active = {"row": row, "arrays": arrays}
            try:
                result = function(*args, **kwargs)
                row["actions"] = image_fingerprint(result[0])
                self.last_cache = result[1]
                row["succeeded"] = True
                return result
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
                self.last_cache = None
                raise
            finally:
                row["input_images_unchanged"] = all(
                    image_fingerprint(images[stream]) == image_fingerprint(
                        arrays[f"query_{stream}_rgb"]
                    ) for stream in CAMERAS
                )
                raw_complete = all(f"model_raw_{stream}_rgb" in arrays for stream in CAMERAS)
                geometry_complete = all(
                    f"geometry_{stream}_{suffix}" in arrays for stream in CAMERAS
                    for suffix in ("rgb", "depth_m", "intrinsics", "world_from_camera")
                )
                row["raw_source_complete"] = raw_complete
                row["geometry_complete"] = geometry_complete
                row["source_association_known"] = bool(
                    bound and row["input_images_unchanged"] and row["cache_envelope_known"]
                    and row["succeeded"] and raw_complete and geometry_complete
                    and "geometry_query" in row
                )
                row["raw_geometry_rgb_equal"] = {
                    stream: (bool(np.array_equal(arrays[f"model_raw_{stream}_rgb"],
                                                 arrays[f"geometry_{stream}_rgb"]))
                             if bound and f"model_raw_{stream}_rgb" in arrays
                             and f"geometry_{stream}_rgb" in arrays else None)
                    for stream in CAMERAS
                }
                self.active = None
                self.query += 1
                array_path = self.path.with_name(
                    f"{self.path.stem}_episode_{key[0]:04d}_query_{key[1]:04d}.npz"
                )
                with array_path.open("xb") as handle:
                    np.savez_compressed(handle, **arrays)
                row["array_file"] = array_path.name
                row["array_sha256"] = hashlib.sha256(array_path.read_bytes()).hexdigest()
                row["array_fingerprints"] = {name: image_fingerprint(value)
                                             for name, value in arrays.items()}
                self._write(row)
        return wrapped

    def install(self, upstream):
        if self.closed or self.hooks:
            raise ValueError("Observer already installed or closed")
        functions = {name: getattr(upstream, name)
                     for name in ("prepare_observation", "get_action")}
        if any(not callable(function) for function in functions.values()):
            raise ValueError("Pinned callable prepare/action functions required")
        wrappers = {
            "prepare_observation": self.wrap_prepare(functions["prepare_observation"]),
            "get_action": self.wrap_action(functions["get_action"]),
        }
        for name, function in functions.items():
            setattr(upstream, name, wrappers[name])
            self.hooks.append((upstream, name, function, wrappers[name]))

    def close(self):
        if self.active is not None:
            raise ValueError("Do not close inside a query")
        if self.closed:
            return
        if any(getattr(target, name) is not wrapper for target, name, _, wrapper in self.hooks):
            raise ValueError("Hook ownership changed; refusing to replace another hook")
        for target, name, original, _ in reversed(self.hooks):
            setattr(target, name, original)
        self.hooks.clear()
        self.pending = self.last_cache = None
        self.sink.close()
        self.closed = True


def install_frame_coherence_capture(upstream=None, *, path=None, loaded_sources=None,
                                    preparation_facts=None, sensor_origin_reader=None):
    """Disabled defaults return before inspecting or changing the upstream runner."""
    if path is None:
        return None
    capture = FrameCoherenceCapture(path, loaded_sources=loaded_sources,
                                    preparation_facts=preparation_facts,
                                    sensor_origin_reader=sensor_origin_reader)
    try:
        capture.install(upstream)
    except Exception:
        capture.close()
        raise
    return capture
