"""Typed witnesses for existing normalized-to-metric depth conversions."""

from __future__ import annotations

import copy

import numpy as np

from georeuse.experiments.sensor_origin_observer import fingerprint


class MetricDepthLineage:
    """Retain only private metric outputs witnessed at a known conversion site."""

    def __init__(self):
        self.bindings = {}

    def clear(self):
        self.bindings.clear()

    def record(self, camera, normalized, metric, *, origin, coefficients, source):
        self.bindings.pop(camera, None)
        if not origin.get("known"):
            return
        if (
            not isinstance(normalized, np.ndarray)
            or normalized.ndim != 3
            or normalized.shape[-1] != 1
            or not isinstance(metric, np.ndarray)
            or metric.shape != normalized.shape[:2]
            or metric.dtype != np.float64
            or np.shares_memory(normalized, metric)
        ):
            return
        extent, znear, zfar = (float(coefficients[key]) for key in ("extent", "znear", "zfar"))
        if not np.all(np.isfinite([extent, znear, zfar])) or not (extent > 0 and 0 < znear < zfar):
            return
        expected = np.array(normalized[:, :, 0], dtype=np.float64, copy=True)
        if not np.all(np.isfinite(expected)) or not np.all((expected >= 0) & (expected <= 1)):
            return
        near, far = znear * extent, zfar * extent
        np.multiply(expected, 1.0 - near / far, out=expected)
        np.subtract(1.0, expected, out=expected)
        np.divide(near, expected, out=expected)
        if not np.all(np.isfinite(metric)) or not np.array_equal(expected, metric):
            return
        witness = {
            "kind": "normalized_to_metric_depth",
            "camera": camera,
            "coefficients": dict(extent=extent, znear=znear, zfar=zfar),
            "input_fingerprint": fingerprint(normalized),
            "output_fingerprint": fingerprint(metric),
            "source": copy.deepcopy(source),
            "physical_registration_validated": False,
        }
        result = copy.deepcopy(origin)
        result["conversion_lineage"] = witness
        self.bindings[camera] = (metric, fingerprint(metric), result)

    def lookup(self, camera, metric, *, environment, reset_epoch):
        try:
            binding = self.bindings.get(camera)
            if binding is not None:
                value, digest, origin = binding
                state = origin["state_before"]
                if (
                    metric is value
                    and fingerprint(metric) == digest
                    and state["environment"] == environment
                    and state["reset_epoch"] == reset_epoch
                ):
                    return copy.deepcopy(origin)
        except (KeyError, TypeError, ValueError):
            pass
        return {"known": False, "reason": "unverified_metric_conversion_lineage"}
