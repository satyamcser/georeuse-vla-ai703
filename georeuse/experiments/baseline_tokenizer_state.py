"""Opt-in complete serialized tokenizer state, not full-policy certification."""

from __future__ import annotations

import hashlib
import json
import random
from types import MethodDescriptorType, ModuleType

from analysis.stage1_baseline_timing_report import strict_json
from georeuse.experiments.baseline_native_bindings import capture_native_bindings
from georeuse.experiments.baseline_runtime_capture import callable_source_pins
from georeuse.experiments.baseline_runtime_graph import _raw

MAX_STATE_BYTES = 8 * 1024 * 1024
SECTIONS = {
    "version",
    "truncation",
    "padding",
    "added_tokens",
    "normalizer",
    "pre_tokenizer",
    "post_processor",
    "decoder",
    "model",
}


def state_digest(text):
    if type(text) is not str or len(text) > MAX_STATE_BYTES:
        raise ValueError("Bounded complete tokenizer JSON string required")
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_STATE_BYTES:
        raise ValueError("Tokenizer state byte budget exceeded")
    try:
        state = strict_json(text)
    except (RecursionError, ValueError) as error:
        raise ValueError("Invalid complete tokenizer JSON") from error
    if type(state) is not dict or set(state) != SECTIONS:
        raise ValueError("Complete independent tokenizer state sections required")
    if type(state["model"]) is not dict or state["model"].get("type") != "BPE":
        raise ValueError("Only independently declared BPE tokenizer supported")
    if state["padding"] is not None or state["truncation"] is not None:
        raise ValueError("Declared baseline requires no tokenizer padding/truncation")
    canonical = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class TokenizerStateWitness:
    """Private-setup reader component; native serialization only, never encoding."""

    def __init__(self, bindings, expected_native, reference):
        digest = state_digest(reference)
        if type(bindings) is not dict or set(bindings) != {"tokenizer"}:
            raise ValueError("Explicit tokenizer export binding required")
        spec = bindings["tokenizer"]
        if type(spec) is not tuple or len(spec) != 4 or type(spec[0]) is not ModuleType:
            raise ValueError("Explicit loaded tokenizer module required")
        if spec[1] != "Tokenizer":
            raise ValueError("Actual native Tokenizer export required")
        cls = spec[0].__dict__.get("Tokenizer")
        if type(cls) is not type:
            raise ValueError("Exact native tokenizer class required")
        descriptor = type.__getattribute__(cls, "__dict__").get("to_str")
        if type(descriptor) is not MethodDescriptorType:
            raise ValueError("Actual native serialization descriptor required")
        self._native = capture_native_bindings(bindings, enabled=True, expected=expected_native)
        self._class, self._descriptor, self._digest = cls, descriptor, digest
        self._roots = None
        self.reads = 0
        self.closed, self.valid = False, True

    def read(self, tokenizer):
        if self.closed or not self.valid:
            raise ValueError("Tokenizer witness is closed/invalid")
        try:
            record = self._native.validate()
            backend = _raw(tokenizer).get("_tokenizer")
            if type(backend) is not self._class or (
                type.__getattribute__(self._class, "__dict__").get("to_str") is not self._descriptor
            ):
                raise ValueError("Actual tokenizer serialization/instance binding changed")
            if self._roots is not None and (
                self._roots[0] is not tokenizer or self._roots[1] is not backend
            ):
                raise ValueError("Tokenizer/backend identity changed")
            rng = random.getstate()
            # Invoke only the witnessed native serialization descriptor, not a carrier callback.
            first = state_digest(self._descriptor(backend, pretty=False))
            second = state_digest(self._descriptor(backend, pretty=False))
            if first != self._digest or second != first or random.getstate() != rng:
                raise ValueError("Independent complete tokenizer state/RNG differs")
            after = self._native.validate()
            if after != record or _raw(tokenizer).get("_tokenizer") is not backend:
                raise ValueError("Tokenizer binding changed during observation")
            self._roots = tokenizer, backend
            self.reads += 1
            return {
                **record["source_pins"],
                **callable_source_pins(TokenizerStateWitness, state_digest, strict_json),
            }
        except BaseException:
            self.valid = False
            raise

    def summary(self):
        return {
            "scope": "complete serialized native BPE state and export/image association only",
            "valid": self.valid,
            "closed": self.closed,
            "reads": self.reads,
            "tokenizer_state_verified": self.valid and self.reads > 0,
            "canonical_state_sha256": self._digest,
            "native": self._native.summary(),
            "tokenizer_encoding_calls": 0,
            "full_policy_initialized": False,
            "checkpoint_consumption_verified": False,
            "transitive_native_dependencies_verified": False,
            "gpu_launch_authorized": False,
            "stage1_exit_certified": False,
        }

    def close(self):
        if self.closed:
            return
        self._native.close()
        self._roots = self._class = self._descriptor = None
        self.closed = True


def capture_tokenizer_state(bindings=None, expected_native=None, reference=None, *, enabled=False):
    if enabled is False or enabled is None:
        return None
    if enabled is not True:
        raise ValueError("Tokenizer observation requires explicit boolean opt-in")
    return TokenizerStateWitness(bindings, expected_native, reference)
