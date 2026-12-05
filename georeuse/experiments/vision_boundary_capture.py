"""Observe already-computed vision/projector outputs; never replay the model."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path


class VisionBoundaryCapture:
    """Explicit query scopes with private CPU snapshots and removable module hooks."""

    def __init__(self, vision, projector, path, *, patches_per_camera=256,
                 loaded_sources=None):
        import torch

        self.torch = torch
        self.modules = {"vision": vision, "projected": projector}
        if any(not isinstance(module, torch.nn.Module) or module.training
               for module in self.modules.values()):
            raise ValueError("Boundary capture requires evaluation-mode torch modules")
        if vision is projector or type(patches_per_camera) is not int or patches_per_camera < 1:
            raise ValueError("Separate modules and positive patch count required")
        self.patches = patches_per_camera
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sink = self.path.open("x", encoding="utf-8")
        self.handles = []
        self.active = None
        self.seen = set()
        self.closed = False
        self._write({
            "kind": "header", "schema_version": 1,
            "boundaries": ["vision", "projected"], "camera_order": ["primary", "wrist"],
            "patches_per_camera": self.patches, "loaded_sources": loaded_sources or {},
            "scope": "already-computed fresh pre-decoder features; NOT fresh KV or latency",
            "conditioning": "actual model query; no extra forward/cache/config/RNG changes",
        })

    def _write(self, row):
        self.sink.write(json.dumps(row, sort_keys=True) + "\n")
        self.sink.flush()

    def _snapshot(self, tensor):
        if not isinstance(tensor, self.torch.Tensor) or not tensor.is_floating_point():
            raise ValueError("Expected a floating-point tensor boundary")
        return tensor.detach().to(device="cpu").clone().contiguous()

    def _hook(self, name):
        def observe(module, args, output):
            if self.active is None:
                return None
            if module.training:
                raise ValueError("Module became training-mode during diagnostic")
            if name in self.active["tensors"] or len(args) != 1:
                raise ValueError("Unsupported repeated/conditioned boundary call")
            snapshot = self._snapshot(output)
            if snapshot.ndim != 3 or snapshot.shape[:2] != (1, 2 * self.patches):
                raise ValueError("Unsupported boundary batch/camera/patch layout")
            if name == "vision":
                pixels = self._snapshot(args[0])
                if pixels.ndim != 4 or pixels.shape[0] != 1 or pixels.shape[1] != 12:
                    raise ValueError("Expected pinned fused two-camera pixel layout")
                self.active["tensors"]["pixel_values"] = pixels
            else:
                vision = self.active["tensors"].get("vision")
                if vision is None or not self.torch.equal(self._snapshot(args[0]), vision):
                    raise ValueError("Projector input differs from captured fresh vision output")
            self.active["tensors"][name] = snapshot
            return None
        return observe

    def install(self):
        if self.handles or self.closed:
            raise ValueError("Capture already installed or closed")
        try:
            for name, module in self.modules.items():
                self.handles.append(module.register_forward_hook(self._hook(name)))
        except Exception:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            raise

    @contextlib.contextmanager
    def query(self, episode, query, *, evidence=None):
        if self.closed or not self.handles or self.active is not None:
            raise ValueError("Capture requires one installed non-nested query scope")
        if any(type(value) is not int or value < 0 for value in (episode, query)):
            raise ValueError("Invalid episode/query")
        key = episode, query
        if key in self.seen:
            raise ValueError("Query already recorded; never overwrite diagnostic evidence")
        self.seen.add(key)
        self.active = {"episode": episode, "query": query, "tensors": {},
                       "evidence": evidence or {}, "succeeded": False}
        try:
            yield self.active
            if set(self.active["tensors"]) != {"vision", "projected", "pixel_values"}:
                raise ValueError("Incomplete fresh boundary capture")
            self.active["succeeded"] = True
        except Exception as error:
            self.active["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            row, self.active = self.active, None
            tensors = row.pop("tensors")
            tensor_path = self.path.with_name(
                f"{self.path.stem}_episode_{episode:04d}_query_{query:04d}.pt"
            )
            with tensor_path.open("xb") as handle:
                self.torch.save(tensors, handle)
            row.update({
                "kind": "query", "tensor_file": tensor_path.name,
                "tensor_sha256": hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
                "tensor_layouts": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                   for name, value in tensors.items()},
            })
            self._write(row)

    def close(self):
        if self.active is not None:
            raise ValueError("Do not close inside an active query")
        if self.closed:
            return
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.sink.close()
        self.closed = True


def install_vision_boundary_capture(vision=None, projector=None, *, path=None,
                                    patches_per_camera=256, loaded_sources=None):
    """Default disabled path does not inspect modules or import torch."""
    if path is None:
        return None
    capture = VisionBoundaryCapture(vision, projector, path,
                                   patches_per_camera=patches_per_camera,
                                   loaded_sources=loaded_sources)
    try:
        capture.install()
    except Exception:
        capture.close()
        raise
    return capture
