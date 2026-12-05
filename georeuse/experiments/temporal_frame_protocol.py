"""Explicit temporal controls without modifying the pinned upstream rollout."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import numpy as np


def image_fingerprint(image) -> dict:
    array = np.asarray(image)
    return {
        "shape": list(array.shape), "dtype": str(array.dtype),
        "sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
    }


class TemporalFrameProtocol:
    """Keep image history at successful model-query cache epochs, not control steps."""

    def __init__(self, protocol="faithful-upstream", trace_path=None):
        if protocol not in ("faithful-upstream", "cache-epoch"):
            raise ValueError("Unknown temporal protocol")
        self.protocol = protocol
        self.trace_path = Path(trace_path) if trace_path is not None else None
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            self.trace_path.touch(exist_ok=False)
        self.cache = None
        self.images = None
        self.prepared_images = None
        self.pixel_tensor = None
        self.episode_index = -1
        self.query_index = 0
        self.active = None

    def wrap_action(self, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            observation = args[2] if len(args) > 2 else kwargs["observation"]
            cache = kwargs.get("last_caches")
            if cache is None:
                if self.episode_index < 0 or self.cache is not None:
                    self.episode_index += 1
                    self.query_index = 0
                self.cache = self.images = self.prepared_images = self.pixel_tensor = None
            elif cache is not self.cache and self.protocol == "cache-epoch":
                raise ValueError("Cache epoch is unknown; refusing mismatched image history")
            current = [observation["full_image"], observation["wrist_image"]]
            forwarded = observation
            if self.protocol == "cache-epoch" and cache is not None:
                if self.images is None:
                    raise ValueError("Cache epoch has no image snapshot")
                forwarded = dict(observation, prev_images=[image.copy() for image in self.images])
            row = None
            if self.trace_path is not None:
                row = {
                    "protocol": self.protocol, "episode_index": self.episode_index,
                    "query_index": self.query_index, "has_cache": cache is not None,
                    "cache_identity_matches": cache is self.cache,
                    "current_images": [image_fingerprint(image) for image in current],
                    "passed_previous_images": [image_fingerprint(image)
                                               for image in forwarded["prev_images"]],
                    "cache_epoch_images": ([image_fingerprint(image) for image in self.images]
                                           if self.images is not None else None),
                    "cache_epoch_prepared_images": self.prepared_images,
                    "cache_epoch_pixel_tensor": self.pixel_tensor,
                    "prepared_calls": [], "static_calls": [],
                }
            self.active = row
            snapshots = ([np.array(image, copy=True) for image in current]
                         if self.protocol == "cache-epoch" or row is not None else None)
            positional = list(args)
            keyword = dict(kwargs)
            if len(positional) > 2:
                positional[2] = forwarded
            else:
                keyword["observation"] = forwarded
            try:
                result = function(*positional, **keyword)
                new_cache = result[1]
                if row is not None:
                    row["succeeded"] = True
                    row["returned_cache"] = new_cache is not None
                    row["metrics"] = result[3]
                self.cache = new_cache
                self.images = snapshots if new_cache is not None else None
                self.prepared_images = (
                    row["prepared_calls"][0] if row is not None and row["prepared_calls"]
                    and new_cache is not None else None
                )
                self.pixel_tensor = (row.get("model_pixel_tensor") if row is not None
                                     and new_cache is not None else None)
                self.query_index += 1
                return result
            except Exception as error:
                if row is not None:
                    row["succeeded"] = False
                    row["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                self.active = None
                if row is not None:
                    with self.trace_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, sort_keys=True) + "\n")

        return wrapped

    def wrap_prepare(self, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            result = function(*args, **kwargs)
            if self.active is not None:
                self.active["prepared_calls"].append([image_fingerprint(image) for image in result])
            return result

        return wrapped

    def wrap_static(self, function):
        @functools.wraps(function)
        def wrapped(current, previous, *args, **kwargs):
            result = function(current, previous, *args, **kwargs)
            if self.active is not None:
                self.active["static_calls"].append({
                    "current": image_fingerprint(current),
                    "previous": image_fingerprint(previous),
                    "identical": bool(np.array_equal(np.asarray(current), np.asarray(previous))),
                    "selected_patch_ids": [int(item) for item in result],
                })
            return result

        return wrapped

    def wrap_predict(self, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if self.active is not None:
                tensor = kwargs["pixel_values"].detach().cpu().contiguous()
                import torch

                raw = tensor.view(torch.uint8).numpy().tobytes()
                self.active["model_pixel_tensor"] = {
                    "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            return function(*args, **kwargs)

        return wrapped


def install_temporal_frame_protocol(
    upstream, openvla_utils, *, protocol, trace_path=None, replace_action=setattr,
):
    """Install opt-in hooks before model initialization; faithful trace-off is a no-op."""
    if protocol == "faithful-upstream" and trace_path is None:
        return None
    controller = TemporalFrameProtocol(protocol, trace_path)
    replace_action(upstream, "get_action", controller.wrap_action(upstream.get_action))
    if trace_path is not None:
        openvla_utils.prepare_images_for_vla = controller.wrap_prepare(
            openvla_utils.prepare_images_for_vla
        )
        openvla_utils.find_static_patches = controller.wrap_static(
            openvla_utils.find_static_patches
        )
        original_initialize = upstream.initialize_model

        @functools.wraps(original_initialize)
        def initialize(*args, **kwargs):
            result = original_initialize(*args, **kwargs)
            result[0].predict_action = controller.wrap_predict(result[0].predict_action)
            return result

        upstream.initialize_model = initialize
    return controller
