"""Explicit query/controller integration for observation-only cache diagnostics."""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import inspect
import json
import math
import textwrap
from dataclasses import asdict
from pathlib import Path

from georeuse.experiments.cache_slot_observer import CacheSlotObserver
from georeuse.experiments.cache_slot_provenance import FrameReference
from georeuse.experiments.temporal_frame_protocol import image_fingerprint
from georeuse.experiments.vla_cache_rollout_geometry import _rotate_patch_id_180

CACHE_SHA = "c0954c7675ca8d9e4f52a5a7f2bf81e28c52985d47490418cdf481b4a056e422"
LLAMA_SHA = "34b00dd58c9887780a7947329cb96468a7fe1427e8fa49dc773ce2c1afc627d4"


def source_pin(value):
    path = Path(inspect.getfile(inspect.unwrap(value))).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def validate_bos_insertion(function):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    expected = ast.parse(
        "torch.cat([input_embeddings[:, :1, :], projected_patch_embeddings, "
        "input_embeddings[:, 1:, :]], dim=1)", mode="eval",
    ).body
    values = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == "multimodal_embeddings"
                      for target in node.targets)]
    if len(values) != 1 or ast.dump(values[0]) != ast.dump(expected):
        raise ValueError("Unsupported actual multimodal vision/BOS insertion contract")


class CacheSlotTrace:
    """Trace original computation epochs; RGB references alone are not 3D evidence."""

    def __init__(self, observer, path, *, patches_per_camera, loaded_sources=None):
        self.observer = observer
        self.path = Path(path)
        self.patches = patches_per_camera
        self.grid = math.isqrt(patches_per_camera)
        if self.grid * self.grid != patches_per_camera or patches_per_camera < 1:
            raise ValueError("Diagnostic requires a square patch grid")
        self.episode = -1
        self.query = 0
        self.last_cache = None
        self._action = None
        self.boundary_capture = None
        self.decoder_capture = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sink = self.path.open("x", encoding="utf-8")
        self._write({
            "kind": "header", "schema_version": 1, "protocol": "cache-epoch",
            "scope": "instrumented metadata only; not neural safety or production timing",
            "frame_scope": "current model-query RGB only; no depth/pose equivalence asserted",
            "camera_order": ["primary", "wrist"], "visual_start": 1,
            "geometry_patch_rotation": "existing 180-degree VLA/raw-grid mapping; not RGB equality",
            "patches_per_camera": self.patches, "loaded_sources": loaded_sources or {},
        })

    def _write(self, row):
        self.sink.write(json.dumps(row, sort_keys=True) + "\n")
        self.sink.flush()

    def wrap_action(self, function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            obs = args[2] if len(args) > 2 else kwargs["observation"]
            cache = kwargs.get("last_caches")
            reset = cache is None
            if reset:
                self.episode += 1
                self.query = 0
            current = [obs["full_image"], obs["wrist_image"]]
            if any("wrist" in key and key != "wrist_image" for key in obs):
                raise ValueError("Unsupported extra camera input")
            references = [FrameReference(
                self.episode, self.query, camera,
                f"{self.path.name}#episode={self.episode}&query={self.query}&camera={camera}",
            ) for camera in ("primary", "wrist")]
            frames = {1 + camera * self.patches + patch: references[camera]
                      for camera in range(2) for patch in range(self.patches)}
            association_known = reset or cache is self.last_cache
            row = {
                "kind": "query", "episode": self.episode, "query": self.query,
                "has_cache": not reset, "envelope_association_known": association_known,
                "frame_references": [asdict(frame) for frame in references],
                "current_images": [image_fingerprint(image) for image in current],
            }
            self.observer.begin_query(self.episode, self.query, frames=frames, reset=reset)
            if not association_known:
                self.observer.ledger.invalidate("unassociated cache envelope")
            succeeded = False
            try:
                scope = (self.boundary_capture.query(
                    self.episode, self.query, evidence={
                        "current_images": row["current_images"],
                        "frame_references": row["frame_references"],
                    },
                ) if self.boundary_capture is not None else contextlib.nullcontext())
                with contextlib.ExitStack() as stack:
                    stack.enter_context(scope)
                    if self.decoder_capture is not None:
                        stack.enter_context(self.decoder_capture.query(
                            self.episode, self.query, evidence={
                                "current_images": row["current_images"],
                                "frame_references": row["frame_references"],
                                "envelope_association_known": association_known,
                            },
                        ))
                    result = function(*args, **kwargs)
                new_cache = result[1]
                actual_cache = (new_cache.get("past_key_values")
                                if isinstance(new_cache, dict) else None)
                if actual_cache is None:
                    self.observer.ledger.invalidate("no associated returned cache")
                elif not self.observer._aliases(actual_cache):
                    self.observer._unknown(actual_cache, "unassociated returned cache tensors")
                self.last_cache = new_cache
                row["returned_cache"] = new_cache is not None
                row["input_images_unchanged"] = row["current_images"] == [
                    image_fingerprint(image) for image in current
                ]
                if not row["input_images_unchanged"]:
                    self.observer.ledger.invalidate("query RGB mutated; frame evidence unproven")
                row["actions"] = image_fingerprint(result[0])
                succeeded = True
                return result
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                self.observer.finish_query(succeeded=succeeded)
                row["succeeded"] = succeeded
                row["events"] = self.observer.events
                row["layouts"] = [asdict(layout) for layout in self.observer.ledger.layouts]
                row["slots"] = [[asdict(slot) for slot in layer]
                                for layer in self.observer.ledger.layers]
                if self.decoder_capture is not None:
                    self.decoder_capture.commit_query(
                        self.episode, self.query, succeeded=succeeded,
                        association_known=association_known and actual_cache is not None
                        and self.observer._aliases(actual_cache)
                        if succeeded else False,
                        input_images_unchanged=row.get("input_images_unchanged", False),
                        slots=row["slots"][:3],
                    )
                self._write(row)
                self.query += 1

        return wrapped

    def install_action(self, upstream):
        original = upstream.get_action
        installed = self.wrap_action(original)
        upstream.get_action = installed
        self._action = (upstream, original, installed)

    def close(self):
        try:
            if self._action is not None:
                upstream, original, installed = self._action
                if upstream.get_action is not installed:
                    raise ValueError("Action hook ownership changed")
                upstream.get_action = original
                self._action = None
            self.observer.uninstall()
        finally:
            try:
                if self.boundary_capture is not None:
                    self.boundary_capture.close()
            finally:
                try:
                    if self.decoder_capture is not None:
                        self.decoder_capture.close()
                finally:
                    self.sink.close()

    def patch_address(self, token):
        if token < 1 or token > 2 * self.patches:
            return None
        camera, patch = divmod(token - 1, self.patches)
        return {
            "camera": ("primary", "wrist")[camera], "vla_patch_id": patch,
            "geometry_patch_id": _rotate_patch_id_180(patch, rows=self.grid, cols=self.grid),
        }


def install_cache_slot_trace(upstream, model, *, trace_path=None, protocol="faithful-upstream",
                             cache_mode="off", use_vla_cache=False, boundary_trace_path=None,
                             decoder_trace_path=None):
    """Default trace-off returns before inspecting the model or changing anything."""
    if trace_path is None:
        if boundary_trace_path is not None or decoder_trace_path is not None:
            raise ValueError("Boundary trace requires an explicit slot trace")
        return None
    if protocol != "cache-epoch" or cache_mode != "off" or not use_vla_cache:
        raise ValueError("Slot trace initially requires official VLA-Cache/cache-epoch only")
    from transformers.cache_utils import DynamicCache

    decoder = model.language_model.get_decoder()
    layers = tuple(decoder.layers)
    sources = {
        "cache": source_pin(DynamicCache), "decoder": source_pin(type(decoder)),
        "model": source_pin(type(model)), "upstream_action": source_pin(upstream.get_action),
    }
    if sources["cache"]["sha256"] != CACHE_SHA or sources["decoder"]["sha256"] != LLAMA_SHA:
        raise ValueError("Loaded cache/decoder source differs from verified contracts")
    if len(layers) != 32 or any(source_pin(type(layer))["sha256"] != LLAMA_SHA for layer in layers):
        raise ValueError("Unsupported decoder layer implementation")
    validate_bos_insertion(model._build_multimodal_attention)
    patches = model.vision_backbone.get_num_patches()
    if patches != 256 or model.vision_backbone.get_num_images_in_input() != 2:
        raise ValueError("Trace currently supports pinned two-camera 256-patch OpenVLA")
    if boundary_trace_path is not None:
        modules = {"vision_boundary": model.vision_backbone, "projector_boundary": model.projector}
        for name, module in modules.items():
            sources[name] = source_pin(type(module))
            if sources[name]["sha256"] != sources["model"]["sha256"]:
                raise ValueError("Unsupported loaded vision/projector boundary implementation")
        sources["vision_featurizer"] = source_pin(type(model.vision_backbone.featurizer))
        sources["fused_vision_featurizer"] = source_pin(
            type(model.vision_backbone.fused_featurizer)
        )
        sources["projector_linear"] = source_pin(type(model.projector.fc1))
    reference = None
    if decoder_trace_path is not None:
        from georeuse.experiments.isolated_decoder_reference import IsolatedDecoderReference

        # Clone before any observer can replace global methods or install hooks.
        reference = IsolatedDecoderReference(decoder)
        sources.update({"private_reference_" + name: pin
                        for name, pin in reference.loaded_sources.items()})
        sources["private_reference_runtime"] = source_pin(IsolatedDecoderReference)
    observer = CacheSlotObserver(DynamicCache, layers)
    controller = CacheSlotTrace(observer, trace_path, patches_per_camera=patches,
                                loaded_sources=sources)
    try:
        if decoder_trace_path is not None:
            from georeuse.experiments.decoder_boundary_capture import (
                install_decoder_boundary_capture,
            )

            sources["decoder_capture_runtime"] = source_pin(install_decoder_boundary_capture)
            controller.decoder_capture = install_decoder_boundary_capture(
                decoder, path=decoder_trace_path, reference=reference, loaded_sources=sources,
                provenance_reader=lambda: [
                    [asdict(slot) for slot in layer]
                    for layer in observer.ledger.pending_snapshot()[:3]
                ],
            )
            controller.decoder_capture.require_query_commit = True
        if boundary_trace_path is not None:
            from georeuse.experiments.vision_boundary_capture import install_vision_boundary_capture

            controller.boundary_capture = install_vision_boundary_capture(
                model.vision_backbone, model.projector, path=boundary_trace_path,
                patches_per_camera=patches, loaded_sources=sources,
            )
        observer.install()
        controller.install_action(upstream)
    except Exception:
        controller.close()
        raise
    return controller
