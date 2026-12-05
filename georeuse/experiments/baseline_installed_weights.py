"""Opt-in installed-state bytes; loader consumption and inference remain separate."""

from __future__ import annotations

import copy
import hashlib
import math
from collections import OrderedDict

from georeuse.experiments.baseline_runtime_capture import callable_source_pins
from georeuse.experiments.baseline_runtime_graph import _raw

CHUNK = 8 * 1024 * 1024
MAX_TENSOR_BYTES = 400 * 1024 * 1024
MAX_TOTAL_BYTES = 32 * 1024 * 1024 * 1024


def registered_state(module, torch):
    """Read raw persistent slots without calling model/state-dictionary callbacks."""
    state, active = {}, set()
    nodes = 0

    def visit(value, prefix):
        nonlocal nodes
        nodes += 1
        if nodes > 10000 or id(value) in active:
            raise ValueError("Cyclic or oversized registered weight graph")
        if not isinstance(value, torch.nn.Module):
            raise ValueError("Registered Torch module required")
        active.add(id(value))
        try:
            raw = _raw(value)
            if type(value).get_extra_state is not torch.nn.Module.get_extra_state:
                raise ValueError("Custom extra state is outside this weight contract")
            if raw.get("training") is not False:
                raise ValueError("Installed baseline modules must be in evaluation mode")
            excluded = raw.get("_non_persistent_buffers_set")
            if type(excluded) is not set:
                raise ValueError("Explicit nonpersistent buffer set required")
            for kind in ("_parameters", "_buffers", "_modules"):
                mapping = raw.get(kind)
                if type(mapping) not in (dict, OrderedDict) or any(
                    type(name) is not str or not name or "." in name for name in mapping
                ):
                    raise ValueError("Explicit registered weight names required")
                for name, child in mapping.items():
                    if child is None or (kind == "_buffers" and name in excluded):
                        continue
                    key = prefix + name
                    if kind == "_modules":
                        visit(child, key + ".")
                    else:
                        if type(child) not in (torch.Tensor, torch.nn.Parameter) or key in state:
                            raise ValueError("Exact registered tensors and unique keys required")
                        state[key] = child
                        if len(state) > 10000:
                            raise ValueError("Installed weight entry budget exceeded")
        finally:
            active.remove(id(value))

    visit(module, "")
    return state


def tensor_binding(value):
    return (
        id(value),
        value.dtype,
        tuple(value.shape),
        str(value.device),
        tuple(value.stride()),
        value._version,
        value.data_ptr(),
    )


def bfloat16_digest(value, torch, device):
    if (
        type(value) not in (torch.Tensor, torch.nn.Parameter)
        or value.dtype is not torch.bfloat16
        or str(value.device) != device
        or value.layout != torch.strided
        or not value.is_contiguous()
        or value.ndim > 16
        or value.numel() * value.element_size() > MAX_TENSOR_BYTES
    ):
        raise ValueError("Bounded dense BF16 weights on the declared device required")
    before = tensor_binding(value)
    flat = value.detach().reshape(-1)
    digest = hashlib.sha256()
    # GPU-to-CPU observation is explicit and outside all inference timing scopes.
    for offset in range(0, flat.numel(), CHUNK // 2):
        chunk = flat[offset : offset + CHUNK // 2].to(device="cpu")
        digest.update(memoryview(chunk.view(torch.uint8).numpy()))
    if tensor_binding(value) != before:
        raise ValueError("Installed tensor changed during byte observation")
    return digest.hexdigest()


def compare_registered(module, reference, torch, device):
    rows = reference.get("tensors") if type(reference) is dict else None
    if type(rows) is not dict or not 1 <= len(rows) <= 10000:
        raise ValueError("Nonempty independent weight references required")
    if type(device) is not str or not (
        device == "cpu" or device.startswith("cuda:") and device[5:].isdigit()
    ):
        raise ValueError("Explicit CPU or indexed CUDA device required")
    total = 0
    for name, row in rows.items():
        if type(name) is not str or not name or type(row) is not dict:
            raise ValueError("Explicit independent weight entries required")
        shape, digest = row.get("shape"), row.get("declared_bfloat16_bytes_sha256")
        if (
            type(shape) is not list
            or len(shape) > 16
            or any(type(v) is not int or v < 0 for v in shape)
            or type(digest) is not str
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Independent BF16 shape/digest required")
        size = 2 * math.prod(shape)
        total += size
        if size > MAX_TENSOR_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError("Independent weight byte budget exceeded")
    state = registered_state(module, torch)
    if set(state) != set(rows):
        raise ValueError("Installed weight name denominator differs")
    before = {name: tensor_binding(value) for name, value in state.items()}
    for name, value in state.items():
        row = rows[name]
        if list(value.shape) != row["shape"] or (
            bfloat16_digest(value, torch, device) != row["declared_bfloat16_bytes_sha256"]
        ):
            raise ValueError(f"Installed weight shape/bytes differ: {name}")
    after = registered_state(module, torch)
    if before != {name: tensor_binding(value) for name, value in after.items()}:
        raise ValueError("Installed weight bindings changed during observation")
    return {"matched_entries": len(rows), "bfloat16_bytes": total, "device": device}


class InstalledWeightReader:
    """PrivateSetup-compatible reader; never initializes, repairs or runs a policy."""

    def __init__(self, runtime_reader, references, torch, device):
        if (
            not callable(runtime_reader)
            or type(references) is not dict
            or set(references) != {"model", "head", "proprio"}
        ):
            raise ValueError("Reader and all three independent policy weight roles required")
        self._reader = runtime_reader
        self._references = copy.deepcopy(references)
        self._torch, self._device = torch, device
        self._roots = None
        self.closed, self.valid, self.reads = False, True, 0
        self._matched = None

    def read(self, values, cfg):
        if self.closed or not self.valid:
            raise ValueError("Installed weight reader is closed/invalid")
        try:
            if type(values) is not tuple or len(values) != 5 or values[3] is not None:
                raise ValueError("Actual original five-component L1 tuple required")
            roots = values[:3]
            if self._roots is not None and any(
                a is not b for a, b in zip(self._roots, roots, strict=True)
            ):
                raise ValueError("Installed policy root identity changed")
            sources = self._reader(values, cfg)
            if type(sources) is not dict or not sources:
                raise ValueError("Required actual runtime reader source pins missing")
            matched = {
                role: compare_registered(module, self._references[role], self._torch, self._device)
                for role, module in zip(("model", "head", "proprio"), roots, strict=True)
            }
            if self._matched is not None and matched != self._matched:
                raise ValueError("Installed weight denominator changed")
            self._roots, self._matched = roots, matched
            self.reads += 1
            return {**sources, **callable_source_pins(InstalledWeightReader, compare_registered)}
        except BaseException:
            self.valid = False
            raise

    def summary(self):
        return copy.deepcopy(
            {
                "scope": "persistent registered policy weight bytes only",
                "closed": self.closed,
                "valid": self.valid,
                "reads": self.reads,
                "matched": self._matched,
                "installed_weight_bytes_verified": self._matched is not None and self.valid,
                "loader_consumption_verified": False,
                "native_backend_verified": False,
                "gpu_observation_validated": False,
                "gpu_launch_authorized": False,
                "stage1_exit_certified": False,
            }
        )

    def close(self):
        self.closed = True
        self._reader = self._roots = self._torch = self._references = None


def installed_weight_reader(
    runtime_reader=None, references=None, torch=None, device=None, *, enabled=False
):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Installed weight reader requires explicit boolean opt-in")
    return InstalledWeightReader(runtime_reader, references, torch, device)
