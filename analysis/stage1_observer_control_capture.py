"""Capture and compare the same policy boundary for an observer on/off control."""

from __future__ import annotations

import hashlib
import inspect
import sys

from georeuse.experiments.temporal_frame_protocol import image_fingerprint

CACHE_QUERY_COUNT = 2
MAX_QUERIES = 220
MAX_TENSOR_BYTES = 64 * 1024 * 1024


def _tensor_fingerprint(value, torch):
    if (type(value) is not torch.Tensor or value.layout != torch.strided
            or value.numel() * value.element_size() > MAX_TENSOR_BYTES):
        raise ValueError("Expected a bounded dense cache tensor")
    # Transfer before flattening or making a contiguous copy to keep scratch on CPU.
    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return {
        "shape": list(value.shape), "dtype": str(value.dtype), "stride": list(value.stride()),
        "sha256": hashlib.sha256(memoryview(raw)).hexdigest(),
    }


def _cache_fingerprint(envelope, torch):
    if type(envelope) is not dict or set(envelope) != {"past_key_values", "attentions"}:
        raise ValueError("Expected the pinned official cache envelope")
    cache = envelope["past_key_values"]
    keys, values = cache.key_cache, cache.value_cache
    attentions = envelope["attentions"]
    if (type(keys) is not list or type(values) is not list
            or type(attentions) is not tuple or not 1 <= len(keys) <= 64
            or len(keys) != len(values) or len(keys) != len(attentions)):
        raise ValueError("Expected associated key, value, and attention layers")
    return {name: [_tensor_fingerprint(tensor, torch) for tensor in tensors]
            for name, tensors in (("keys", keys), ("values", values), ("attentions", attentions))}


class ObserverControlCapture:
    """Read the genuine Python query boundary without replacing action or predictor exports."""

    def __init__(self, action, predictor, torch, mode):
        if mode not in ("off", "on"):
            raise ValueError("Expected an observer control mode")
        self.action = inspect.unwrap(action).__code__
        self.predictor = inspect.unwrap(predictor).__code__
        self.torch = torch
        self.mode = mode
        self.queries = []
        self.predictions = 0
        self.error = None
        self._active = None
        self._previous_cache = None
        self._callback = self._observe
        self._installed = False
        self._restored = False

    def install(self):
        if self._installed or sys.getprofile() is not None:
            raise ValueError("The observer control requires an unowned Python profiler slot")
        sys.setprofile(self._callback)
        self._installed = True

    def close(self):
        if self._installed:
            if sys.getprofile() is self._callback:
                sys.setprofile(None)
                self._restored = True
            else:
                self.error = self.error or "Profiler ownership changed"
        self._active = self._previous_cache = None

    def _observe(self, frame, event, value):
        if self.error is not None or event not in ("call", "return"):
            return
        try:
            if frame.f_code is self.predictor and event == "call":
                if self._active is None:
                    raise ValueError("Prediction outside the original action call")
                self.predictions += 1
                self._active["predictions"] += 1
            if frame.f_code is self.action:
                if event == "call":
                    self._begin(frame.f_locals)
                else:
                    self._finish(value)
        except Exception as error:  # Diagnostic errors are retained without changing policy results.
            self.error = f"{type(error).__name__}: {error}"

    def _begin(self, arguments):
        index = len(self.queries)
        if self._active is not None or index >= MAX_QUERIES:
            raise ValueError("Unexpected nested or excessive policy queries")
        if arguments["last_caches"] is not self._previous_cache:
            raise ValueError("Query used a different cache envelope than the prior return")
        if arguments["cfg"].use_vla_cache is not True:
            raise ValueError("Observer control requires the official cache-enabled policy")
        obs = arguments["obs"]
        self._active = {
            "query": index, "warm": index > 0, "predictions": 0,
            "inputs": {key: image_fingerprint(obs[key]) for key in ("full_image", "wrist_image", "state")},
            "previous_images": [image_fingerprint(image) for image in obs["prev_images"]],
            "task_description": arguments["task_label"],
        }

    def _finish(self, value):
        if self._active is None or type(value) is not tuple or len(value) != 4:
            raise ValueError("Original policy did not complete an observed query")
        actions, cache, _, metrics = value
        row = self._active
        row["actions"] = image_fingerprint(actions)
        row["static_tokens"] = {key: metrics[key] for key in (
            "num_static_tokens_primary", "num_static_tokens_wrist",
        )}
        if row["predictions"] != 1 or cache is None:
            raise ValueError("One original prediction and cache return required per control query")
        if row["query"] < CACHE_QUERY_COUNT:
            row["cache"] = _cache_fingerprint(cache, self.torch)
        self.queries.append(row)
        self._previous_cache = cache
        self._active = None

    def result(self):
        return {
            "mode": self.mode, "queries": self.queries, "predictions": self.predictions,
            "profiler_restored": self._restored, "error": self.error,
            "valid": (self._restored and self.error is None
                      and CACHE_QUERY_COUNT <= len(self.queries) == self.predictions),
        }


def compare_control(off, on):
    """Return a bounded parity outcome, retaining any differing query indices."""
    if (off["mode"], on["mode"]) != ("off", "on") or not (off["valid"] and on["valid"]):
        raise ValueError("Completed observer-off/on evidence required in order")
    counts = [len(arm["queries"]) for arm in (off, on)]
    if any(
        arm["profiler_restored"] is not True or arm["error"] is not None
        or arm["timing_observer_installed"] is not (arm["mode"] == "on")
        or len(arm["queries"]) < CACHE_QUERY_COUNT
        or arm["predictions"] != len(arm["queries"])
        or any(row["query"] != index or row["warm"] is not (index > 0)
               or row["predictions"] != 1 or ("cache" in row) is not (index < CACHE_QUERY_COUNT)
               for index, row in enumerate(arm["queries"]))
        for arm in (off, on)
    ):
        raise ValueError("Incomplete cache or query evidence")
    differences = [index for index, (left, right) in enumerate(zip(off["queries"], on["queries"]))
                   if left != right]
    successes = [arm["successes"] for arm in (off, on)]
    if any(type(count) is not int or count not in (0, 1) for count in successes):
        raise ValueError("Expected one episode outcome per mode")
    return {"query_counts": counts, "different_query_indices": differences, "successes": successes,
            "cache_queries_per_arm": CACHE_QUERY_COUNT,
            "exact_parity": counts[0] == counts[1] and not differences and successes[0] == successes[1]}
