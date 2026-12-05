"""Opt-in lifecycle integration for passive camera sensor-origin metadata."""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np

from georeuse.experiments.frame_coherence_capture import CAMERAS
from georeuse.experiments.metric_depth_lineage import MetricDepthLineage
from georeuse.experiments.sensor_origin_observer import SensorOriginObserver, source_pin


def passive_sensor_state(env):
    """Read only existing simulator arrays/scalars, never sample or forward."""
    sim = env.sim
    data, model = sim.data, sim.model
    state = {"physical_registration_validated": False, "unknown_fields": []}
    for name in ("time", "qpos", "qvel", "cam_xpos", "cam_xmat"):
        value = getattr(data, name, None)
        if value is None:
            state["unknown_fields"].append(name)
        else:
            state[name] = np.asarray(value).tolist()
    for name in ("camera_names", "cam_fovy"):
        value = getattr(model, name, None)
        if value is None:
            state["unknown_fields"].append(name)
        else:
            state[name] = list(value) if name == "camera_names" else np.asarray(value).tolist()
    macros = sys.modules.get("robosuite.macros")
    state["image_convention"] = getattr(macros, "IMAGE_CONVENTION", None)
    if state["image_convention"] is None:
        state["unknown_fields"].append("image_convention")
    stat = getattr(model, "stat", None)
    clipping = getattr(getattr(model, "vis", None), "map", None)
    state["depth_conversion"] = {}
    for name, value in (
        ("extent", getattr(stat, "extent", None)),
        ("znear", getattr(clipping, "znear", None)),
        ("zfar", getattr(clipping, "zfar", None)),
    ):
        state["depth_conversion"][name] = None if value is None else float(value)
        if value is None:
            state["unknown_fields"].append(f"depth_{name}")
    return state


class SensorOriginTrace:
    """Hook existing environment creation/reset, leaving initial reset samples unknown."""

    def __init__(self, upstream, path):
        original = upstream.get_libero_env
        if getattr(original, "_sensor_origin_controller", None) is not None:
            raise ValueError("Sensor-origin environment hook already installed")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sink = self.path.open("x", encoding="utf-8")
        self.upstream = upstream
        self.original = original
        self.env = None
        self.owner = None
        self.registry = None
        self.observer = None
        self.metric_lineage = MetricDepthLineage()
        self.reset_hook = None
        self.closed = False
        self.environment = -1
        self.reset_epoch = 0
        self.unknown_reason = "environment_not_created"
        try:
            self._write(
                {
                    "kind": "header",
                    "schema_version": 1,
                    "scope": "sensor-origin lifecycle; query origins are in frame-coherence trace",
                    "not_production_latency": True,
                    "physical_registration_validated": False,
                    "environment_factory_source": source_pin(original),
                }
            )
        except BaseException:
            self.sink.close()
            raise

        @functools.wraps(original)
        def create(*args, **kwargs):
            result = original(*args, **kwargs)
            self._detach()
            self.environment += 1
            self.reset_epoch = 0
            try:
                self.env = result[0]
                self.owner = self.env.env
                self._install_reset()
                self._bind()
            except Exception as error:
                self._detach()
                self.unknown_reason = f"unsupported_environment:{type(error).__name__}"
                self._write({"kind": "observer_unknown", "reason": self.unknown_reason})
            return result

        create._sensor_origin_controller = self
        self.wrapper = create
        upstream.get_libero_env = create

    def _write(self, row):
        self.sink.write(json.dumps(row, sort_keys=True) + "\n")
        self.sink.flush()

    def _state(self):
        state = passive_sensor_state(self.env)
        state.update(environment=self.environment, reset_epoch=self.reset_epoch)
        return state

    def _release_observer(self):
        self.metric_lineage.clear()
        if self.observer is not None:
            self.observer.close()
            self.observer = None
        self.registry = None

    def _bind(self):
        try:
            registry = self.owner._observables
            self.observer = SensorOriginObserver(
                registry,
                {f"{camera}_image": f"{camera}_depth" for camera in CAMERAS.values()},
                self._state,
            )
            self.registry = registry
            self.unknown_reason = None
            loaded = {}
            for name in (
                "reset",
                "step",
                "_update_observables",
                "_get_observations",
                "_create_camera_sensors",
            ):
                try:
                    function = (
                        self.reset_hook["original"]
                        if name == "reset"
                        else getattr(self.owner, name)
                    )
                    loaded[name] = source_pin(function)
                except (OSError, TypeError, AttributeError):
                    loaded[name] = {"unknown": "uninspectable_method_source"}
            for name in ("render", "forward", "step"):
                try:
                    loaded[f"sim.{name}"] = source_pin(getattr(self.env.sim, name))
                except (OSError, TypeError, AttributeError):
                    loaded[f"sim.{name}"] = {"unknown": "uninspectable_sim_method_source"}
            self._write(
                {
                    "kind": "observer_installed",
                    "environment": self.environment,
                    "reset_epoch": self.reset_epoch,
                    "loaded_environment_sources": loaded,
                    "observable_sources": self.observer.pins,
                    "observable_settings": self.observer.settings,
                    "initial_observation_origins_known": False,
                }
            )
        except Exception as error:
            self._release_observer()
            self.unknown_reason = f"installation_failed:{type(error).__name__}:{error}"
            self._write({"kind": "observer_unknown", "reason": self.unknown_reason})

    def _install_reset(self):
        owner = self.owner
        original = owner.reset
        had_instance = "reset" in vars(owner)
        if getattr(original, "_sensor_origin_controller", None) is not None:
            raise ValueError("Environment reset already observed")

        @functools.wraps(original)
        def reset(*args, **kwargs):
            self.reset_epoch += 1
            self._release_observer()
            self.unknown_reason = "reset_sampling_unobserved"
            self._write(
                {
                    "kind": "reset_begin",
                    "environment": self.environment,
                    "reset_epoch": self.reset_epoch,
                }
            )
            try:
                result = original(*args, **kwargs)
            except BaseException:
                self.unknown_reason = "failed_reset_partial_mutations_unknown"
                self._write(
                    {
                        "kind": "reset_failed",
                        "environment": self.environment,
                        "reset_epoch": self.reset_epoch,
                    }
                )
                raise
            self._bind()
            return result

        reset._sensor_origin_controller = self
        self.reset_hook = {
            "owner": owner,
            "original": original,
            "wrapper": reset,
            "had_instance": had_instance,
        }
        owner.reset = reset

    def origins(self, observation):
        """Bind raw arrays before private copying; unsupported aliases stay unknown."""
        valid = False
        try:
            valid = (
                not self.closed
                and self.observer is not None
                and self.env.env is self.owner
                and self.owner._observables is self.registry
                and self.owner.reset is self.reset_hook["wrapper"]
            )
            state = self._state()
        except Exception:
            state = {"unknown": "passive_state_unavailable"}
        streams = {}
        for stream, camera in CAMERAS.items():
            streams[stream] = {}
            for suffix, label in (("image", "rgb"), ("depth", "depth")):
                name = f"{camera}_{suffix}"
                streams[stream][label] = (
                    self.observer.lookup(name, observation.get(name))
                    if valid
                    else {
                        "known": False,
                        "reason": self.unknown_reason or "registry_or_owner_changed",
                    }
                )
                if valid and label == "depth" and not streams[stream][label]["known"]:
                    streams[stream][label] = self.metric_lineage.lookup(
                        camera, observation.get(name),
                        environment=self.environment, reset_epoch=self.reset_epoch,
                    )
        return {
            "environment": self.environment,
            "reset_epoch": self.reset_epoch,
            "registry_known": valid,
            "lookup_state": state,
            "streams": streams,
            "physical_registration_validated": False,
        }

    def record_metric_depth(self, env, camera, normalized, metric):
        """Witness the existing conversion, never sample sensors or mutate arrays."""
        self.metric_lineage.bindings.pop(camera, None)
        try:
            if env is not self.env or camera not in CAMERAS.values():
                return
            context = self.origins({f"{camera}_depth": normalized})
            stream = next(key for key, value in CAMERAS.items() if value == camera)
            from georeuse.experiments.libero_correspondence import _metric_depth_from_normalized

            self.metric_lineage.record(
                camera, normalized, metric,
                origin=context["streams"][stream]["depth"],
                coefficients=context["lookup_state"]["depth_conversion"],
                source=source_pin(_metric_depth_from_normalized),
            )
        except Exception:
            self.metric_lineage.bindings.pop(camera, None)

    def _detach(self):
        self._release_observer()
        if self.reset_hook is not None:
            hook = self.reset_hook
            if vars(hook["owner"]).get("reset") is hook["wrapper"]:
                if hook["had_instance"]:
                    hook["owner"].reset = hook["original"]
                else:
                    delattr(hook["owner"], "reset")
            self.reset_hook = None

    def close(self):
        if self.closed:
            return
        self._detach()
        if self.upstream.get_libero_env is self.wrapper:
            self.upstream.get_libero_env = self.original
        self.sink.close()
        self.closed = True


def install_sensor_origin_trace(upstream=None, path=None):
    if path is None:
        return None
    return SensorOriginTrace(upstream, path)
