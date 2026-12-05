"""Opt-in pre-query policy composition; no initialization, launch or acceptance."""

from __future__ import annotations

import copy
import hashlib
import random
import sys
from pathlib import Path
from types import FunctionType, ModuleType

from georeuse.experiments import baseline_installed_weights as weights
from georeuse.experiments import baseline_native_bindings as native
from georeuse.experiments import baseline_prismatic_runtime as runtime
from georeuse.experiments import baseline_tokenizer_state as tokenizer
from georeuse.experiments.baseline_runtime_capture import (
    _inspect_callables,
    _same_bindings,
    callable_source_pins,
    file_pin,
)
from georeuse.experiments.baseline_runtime_graph import _literal, _raw

BACKEND_GETTERS = (
    "_get_cudnn_enabled",
    "_get_cudnn_benchmark",
    "_get_cudnn_deterministic",
    "_get_cudnn_allow_tf32",
    "_get_cublas_allow_tf32",
    "_get_deterministic_algorithms",
    "_get_flash_sdp_enabled",
    "_get_mem_efficient_sdp_enabled",
    "_get_math_sdp_enabled",
)


def backend_bindings(torch):
    """Declare exact original Torch2.2 exports, never discover expected values."""
    image = torch._C
    bindings = {name: (image, name, image, (name,)) for name in BACKEND_GETTERS}
    bindings.update(
        {
            "linear": (torch.nn.functional, "linear", image, ("_nn", "linear")),
            "sdpa": (
                torch.nn.functional,
                "scaled_dot_product_attention",
                image,
                ("_nn", "scaled_dot_product_attention"),
            ),
        }
    )
    return bindings


def _merge(*records):
    result = {}
    for record in records:
        if type(record) is not dict or not record:
            raise ValueError("Nonempty complete component source records required")
        for path, digest in record.items():
            if path in result and result[path] != digest:
                raise ValueError("Conflicting component source references")
            result[path] = digest
    return result


def _observer_functions(torch):
    functions = [
        FullPolicyReader.read,
        FullPolicyReader._python,
        FullPolicyReader._flags,
        FullPolicyReader._state,
        backend_bindings,
        _merge,
        _observer_functions,
        _literal,
        _raw,
        _inspect_callables,
        _same_bindings,
        callable_source_pins,
        file_pin,
        random.getstate,
        torch.get_rng_state,
        torch.cuda.get_rng_state,
        torch.cuda.is_initialized,
    ]
    for module in (weights, native, runtime, tokenizer):
        for value in vars(module).values():
            if type(value) is FunctionType and value.__module__ == module.__name__:
                functions.append(value)
    for cls in (
        weights.InstalledWeightReader,
        native.NativeBindingWitness,
        runtime.PrismaticRuntimeWitness,
        tokenizer.TokenizerStateWitness,
    ):
        functions.extend(v for v in vars(cls).values() if type(v) is FunctionType)
    return tuple(functions)


class FullPolicyReader:
    """Own all four witnesses and feed their exact source union to PrivateSetup.

    All references must precede actual initialization. This does not manufacture
    native/source references from a candidate, initialize a policy or authorize
    inference. The caller still owes loader, staging, launch and file-effect gates.
    """

    def __init__(
        self,
        *,
        contract,
        runtime_sources,
        weight_references,
        tokenizer_bindings,
        tokenizer_native_reference,
        tokenizer_state_reference,
        backend_native_reference,
        backend_flags,
        expected_sources,
        torch,
        numpy,
        device,
        generated_bindings=(),
    ):
        if type(generated_bindings) is not tuple:
            raise ValueError("Explicit immutable generated config bindings required")
        if (
            type(backend_flags) is not dict
            or set(backend_flags) != set(BACKEND_GETTERS)
            or any(type(v) is not bool for v in backend_flags.values())
        ):
            raise ValueError("All independently declared backend boolean flags required")
        if device != "cpu" and (
            type(device) is not str or not device.startswith("cuda:") or not device[5:].isdigit()
        ):
            raise ValueError("Explicit CPU or indexed CUDA device required")
        if type(expected_sources) is not dict or not expected_sources:
            raise ValueError("Independent complete composition source reference required")
        if type(torch) is not ModuleType or type(numpy) is not ModuleType:
            raise ValueError("Actual loaded Torch and NumPy modules required")
        self._torch, self._numpy, self._device = torch, numpy, device
        self._expected = dict(expected_sources)
        self._flags_expected = dict(backend_flags)
        self._roots = None
        self._matched_sources = None
        self._runtime = self._weights = self._tokenizer = self._native = None
        self._backend_bindings = backend_bindings(torch)
        self._numpy_get_state = numpy.random.get_state
        self._generator = torch.default_generator
        self._functions = _observer_functions(torch)
        self._bindings = _inspect_callables(self._functions)[1]
        self._globals = [
            (function.__globals__, name, function.__globals__[name])
            for function in self._functions
            for name in function.__code__.co_names
            if name in function.__globals__
        ]
        self.closed, self.valid, self.reads = False, True, 0
        self.errors = []
        try:
            for path, digest in self._expected.items():
                if file_pin(path, Path(path).parent)["sha256"] != digest:
                    raise ValueError("Composition source changed before witness installation")
            runtime_options = (
                {"generated_bindings": generated_bindings} if generated_bindings else {}
            )
            self._runtime = runtime.PrismaticRuntimeWitness(
                contract, runtime_sources, **runtime_options
            )
            self._native = native.NativeBindingWitness(
                self._backend_bindings, backend_native_reference
            )
            self._tokenizer = tokenizer.TokenizerStateWitness(
                tokenizer_bindings, tokenizer_native_reference, tokenizer_state_reference
            )
            self._weights = weights.InstalledWeightReader(
                self._runtime.read, weight_references, torch, device
            )
            self._python()
        except BaseException:
            self.valid = False
            try:
                self.close()
            except BaseException:
                pass  # Preserve the original construction error; cleanup is not claimed.
            raise

    def _python(self):
        if not _same_bindings(
            self._bindings, _inspect_callables(_observer_functions(self._torch))[1]
        ):
            raise ValueError("Composition observer callable/code identity changed")
        if any(namespace.get(name) is not value for namespace, name, value in self._globals):
            raise ValueError("Composition observer global identity changed")
        for module in (self._torch, self._numpy, weights, native, runtime, tokenizer):
            if sys.modules.get(module.__name__) is not module:
                raise ValueError("Composition loaded module registry identity changed")
        if (
            self._torch.default_generator is not self._generator
            or self._numpy.random.get_state is not self._numpy_get_state
        ):
            raise ValueError("Observation RNG endpoint identity changed")

    def _flags(self):
        self._native.validate()
        actual = {
            name: self._backend_bindings[name][0].__dict__[name]() for name in BACKEND_GETTERS
        }
        if any(type(v) is not bool for v in actual.values()) or actual != self._flags_expected:
            raise ValueError("Independent backend flag values differ")
        self._native.validate()
        return actual

    def _state(self, values, cfg):
        torch = self._torch
        if self._device != "cpu" and not torch.cuda.is_initialized():
            raise ValueError("GPU observation requires already initialized original policy")
        cpu_rng = torch.get_rng_state()
        cuda_rng = None if self._device == "cpu" else torch.cuda.get_rng_state(self._device)
        np_rng = self._numpy_get_state()
        rng = (
            random.getstate(),
            hashlib.sha256(memoryview(cpu_rng.numpy())).hexdigest(),
            None if cuda_rng is None else hashlib.sha256(memoryview(cuda_rng.numpy())).hexdigest(),
            np_rng[0],
            hashlib.sha256(memoryview(np_rng[1])).hexdigest(),
            np_rng[2:],
        )
        tensors = [
            {
                name: weights.tensor_binding(value)
                for name, value in weights.registered_state(v, torch).items()
            }
            for v in values[:3]
        ]
        # PrivateSetup separately binds the checkpoint Path; all other config is literal metadata.
        config = {
            name: value for name, value in _raw(cfg).items() if name != "pretrained_checkpoint"
        }
        metadata = _literal(config, {"nodes": 4096, "bytes": 2 * 1024 * 1024})
        return rng, tensors, metadata, self._flags(), torch.cuda.is_initialized()

    def read(self, values, cfg):
        if self.closed or not self.valid:
            raise ValueError("Full-policy reader is closed/invalid")
        try:
            self._python()
            if type(values) is not tuple or len(values) != 5 or values[3] is not None:
                raise ValueError("Original five-component L1 tuple required")
            roots = (*values, cfg)
            if self._roots is not None and any(
                a is not b for a, b in zip(self._roots, roots, strict=True)
            ):
                raise ValueError("Full-policy tuple/config root identity changed")
            before = self._state(values, cfg)
            sources = self._weights.read(values, cfg)
            processor = values[4]
            actual_tokenizer = _raw(processor).get("tokenizer")
            sources = _merge(
                sources,
                self._tokenizer.read(actual_tokenizer),
                self._native.validate()["source_pins"],
                callable_source_pins(*self._functions),
            )
            self._python()
            if before != self._state(values, cfg):
                raise ValueError("Observer changed RNG/tensor/config/backend state")
            # Recheck role/config/global bindings after every component, before accepting evidence.
            self._runtime.read(values, cfg)
            self._python()
            if before != self._state(values, cfg):
                raise ValueError("Post-observation role check changed original state")
            if sources != self._expected:
                raise ValueError("Actual full-policy composition source set differs")
            self._roots, self._matched_sources = roots, sources
            self.reads += 1
            return dict(sources)
        except BaseException as error:
            self.valid = False
            self.errors.append(type(error).__name__)
            raise

    def summary(self):
        return copy.deepcopy(
            {
                "scope": "composed pre-query policy bindings/state, outside inference timing",
                "valid": self.valid,
                "closed": self.closed,
                "reads": self.reads,
                "errors": self.errors,
                "components": {
                    name: witness.summary() if witness is not None else None
                    for name, witness in (
                        ("runtime", self._runtime),
                        ("weights", self._weights),
                        ("tokenizer", self._tokenizer),
                        ("native", self._native),
                    )
                },
                "source_pins": self._matched_sources,
                "checkpoint_consumption_verified": False,
                "live_backend_validated": False,
                "gpu_launch_authorized": False,
                "stage1_exit_certified": False,
            }
        )

    def close(self):
        if self.closed:
            return
        first_error = None
        for witness in (self._weights, self._tokenizer, self._native, self._runtime):
            if witness is not None:
                try:
                    witness.close()
                except BaseException as error:
                    self.valid = False
                    if first_error is None:
                        first_error = error
        self.closed = True
        self._roots = self._functions = self._bindings = self._globals = None
        self._torch = self._numpy = self._generator = self._numpy_get_state = None
        self._backend_bindings = None
        if first_error is not None:
            raise first_error


def full_policy_reader(*, enabled=False, **options):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Full-policy composition requires explicit boolean opt-in")
    return FullPolicyReader(**options)
