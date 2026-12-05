"""Private pinned decoder references, not a live-model hook or policy."""

from __future__ import annotations

import copy
import hashlib
import inspect
import random
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from georeuse.experiments.cache_slot_trace import CACHE_SHA, LLAMA_SHA


def _pin(obj):
    path = Path(inspect.getfile(obj)).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def allocation_headroom(device, parameter_bytes, reserve_bytes):
    import torch

    if type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ValueError("Nonnegative CUDA workspace reserve required")
    guard = {"parameter_bytes": parameter_bytes, "cuda_reserve_bytes": reserve_bytes}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        guard.update(free_bytes=free, total_bytes=total, device=str(device))
        if free < parameter_bytes + reserve_bytes:
            raise ValueError("Insufficient CUDA headroom before private prefix allocation")
    return guard


@contextmanager
def _private_rng(device):
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@contextmanager
def _execution(reference, device):
    import torch

    try:
        with _private_rng(device), torch.inference_mode():
            yield
    except BaseException:
        reference._failed = True
        raise


class IsolatedDecoderReference:
    """Clone the prefix through the actual first pruning layer (inclusive).

    No original model is retained or called. Full-fresh here means an unpruned
    prefix on supplied current multimodal embeddings, NOT a full action/model
    reference. A conditioned layer recomputes supplied boundary states against
    private OLD cache context; its conditioning is deliberately different.
    """

    def __init__(self, decoder, *, max_parameter_bytes=2 * 1024**3, cuda_reserve_bytes=1024**3):
        import torch
        from transformers.cache_utils import DynamicCache
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaModel

        if type(decoder) is not LlamaModel:
            raise ValueError("Only the pinned LlamaModel is supported")
        self.cache_class = DynamicCache
        self._model_class = LlamaModel
        self._layer_class = LlamaDecoderLayer
        self._failed = False
        self.loaded_sources = {
            "decoder": _pin(LlamaModel),
            "cache": _pin(DynamicCache),
            "torch": _pin(torch),
            "torch_functional": _pin(torch.nn.functional),
        }
        if decoder.config._attn_implementation == "flash_attention_2":
            llama_module = inspect.getmodule(LlamaModel)
            for name in ("flash_attn_func", "flash_attn_varlen_func"):
                function = getattr(llama_module, name, None)
                if function is None:
                    raise ValueError("Loaded Flash attention functions unavailable")
                self.loaded_sources[name] = _pin(function)
        self._validate_methods()
        if tuple(decoder.pruning_loc) != (2, 6, 9, 11) or len(decoder.layers) < 3:
            raise ValueError("Unsupported first pruning boundary")
        self.boundary_layer = decoder.pruning_loc[0]
        if decoder.training or decoder.gradient_checkpointing:
            raise ValueError("Reference requires evaluation without checkpointing")
        if decoder.config.pretraining_tp != 1 or decoder.config.rope_scaling is not None:
            raise ValueError("Unsupported tensor-parallel or scaled rotary contract")
        if decoder.config._attn_implementation not in ("eager", "sdpa", "flash_attention_2"):
            raise ValueError("Unsupported attention implementation")
        prefix = tuple(decoder.layers[: self.boundary_layer + 1])
        self.parameter_bytes = sum(
            tensor.numel() * tensor.element_size()
            for layer in prefix
            for tensor in (*layer.parameters(), *layer.buffers())
        )
        if (
            type(max_parameter_bytes) is not int
            or max_parameter_bytes <= 0
            or self.parameter_bytes > max_parameter_bytes
        ):
            raise ValueError("Private prefix parameter/buffer byte budget exceeded")
        devices = {
            tensor.device for layer in prefix for tensor in (*layer.parameters(), *layer.buffers())
        }
        if len(devices) != 1:
            raise ValueError("Private prefix requires one physical device")
        device = next(iter(devices))
        self.allocation_guard = allocation_headroom(
            device, self.parameter_bytes, cuda_reserve_bytes
        )
        self._source_owner = weakref.ref(decoder)
        self._source_parameters = tuple(
            (weakref.ref(parameter), parameter._version)
            for layer in prefix
            for parameter in layer.parameters()
        )
        for layer in prefix:
            if type(layer) is not LlamaDecoderLayer:
                raise ValueError("Unsupported decoder layer")
            for module in layer.modules():
                if "forward" in vars(module) or any(
                    getattr(module, name, {})
                    for name in (
                        "_forward_hooks",
                        "_forward_pre_hooks",
                        "_backward_hooks",
                    )
                ):
                    raise ValueError("Active module hook/override is unsupported")
                if module.training or hasattr(module, "past_key_value"):
                    raise ValueError("Training or static cache attribute is unsupported")
                self.loaded_sources.setdefault(type(module).__name__, _pin(type(module)))
        self.config = copy.deepcopy(decoder.config)
        self.layers = torch.nn.ModuleList(copy.deepcopy(prefix))
        for parameter in self.layers.parameters():
            parameter.requires_grad_(False)
        source_tensors = [
            tensor
            for layer in prefix
            for tensor in (
                *layer.parameters(),
                *layer.buffers(),
            )
        ]
        source_storage = {
            (tensor.device, tensor.untyped_storage().data_ptr())
            for tensor in source_tensors
            if tensor.numel()
        }
        for tensor in (*self.layers.parameters(), *self.layers.buffers()):
            if (
                tensor.numel()
                and (tensor.device, tensor.untyped_storage().data_ptr()) in source_storage
            ):
                raise ValueError("Private prefix unexpectedly shares tensor storage")
        self._mask_context = SimpleNamespace(config=self.config, layers=self.layers)

    def validate_capture_owner(self, decoder):
        actual = tuple(
            parameter for layer in decoder.layers[:3] for parameter in layer.parameters()
        )
        if (
            self._source_owner() is not decoder
            or len(actual) != len(self._source_parameters)
            or any(
                ref() is not parameter or parameter._version != version
                for parameter, (ref, version) in zip(actual, self._source_parameters, strict=True)
            )
        ):
            raise ValueError("Private reference source owner/weights no longer match capture")
        if (
            decoder.training
            or decoder.gradient_checkpointing
            or tuple(decoder.pruning_loc) != (2, 6, 9, 11)
            or any(
                getattr(decoder.config, name) != getattr(self.config, name)
                for name in (
                    "hidden_size",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "_attn_implementation",
                    "rope_scaling",
                    "rope_theta",
                    "pretraining_tp",
                )
            )
        ):
            raise ValueError("Private reference source configuration changed")

    def _validate_methods(self):
        import torch

        if self._failed:
            raise ValueError("Private reference invalidated after failed execution")
        if any(
            getattr(torch.nn.modules.module, name, {})
            for name in (
                "_global_forward_hooks",
                "_global_forward_pre_hooks",
                "_global_backward_hooks",
            )
        ):
            raise ValueError("Active global module hook is unsupported")
        expected = {
            self._model_class: LLAMA_SHA,
            self._layer_class: LLAMA_SHA,
            self.cache_class: CACHE_SHA,
        }
        for cls, sha in expected.items():
            if _pin(cls)["sha256"] != sha:
                raise ValueError("Loaded reference source differs from pinned contract")
        for cls, names, sha in (
            (self.cache_class, ("update",), CACHE_SHA),
            (self._model_class, ("_update_causal_mask",), LLAMA_SHA),
            (self._layer_class, ("forward",), LLAMA_SHA),
        ):
            for name in names:
                if _pin(getattr(cls, name))["sha256"] != sha:
                    raise ValueError("Active method hook/override is unsupported")

    def _inputs(self, hidden):
        import torch

        self._validate_methods()
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 3
            or hidden.shape[0] != 1
            or hidden.shape[1] < 2
            or hidden.shape[2] != self.config.hidden_size
            or not hidden.is_floating_point()
            or not torch.isfinite(hidden).all()
        ):
            raise ValueError("Expected finite batch-one multi-token boundary states")
        parameter = next(self.layers.parameters())
        if hidden.device != parameter.device or hidden.dtype != parameter.dtype:
            raise ValueError("Reference input device/dtype differs from private weights")
        return hidden.detach().clone()

    def _clone_cache(self, cache):
        import torch

        if type(cache) is self.cache_class:
            # Read only: unlike from_legacy_cache, these lists do not update counters.
            pairs = tuple(zip(cache.key_cache, cache.value_cache, strict=True))
        elif type(cache) is tuple:
            pairs = cache
        else:
            raise ValueError("Unsupported cache envelope")
        if len(pairs) < len(self.layers):
            raise ValueError("Cache lacks the required prefix layers")
        cloned = []
        parameter = next(self.layers.parameters())
        lengths = set()
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        for pair in pairs[: len(self.layers)]:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("Unsupported key/value pair")
            key, value = pair
            if (
                not isinstance(key, torch.Tensor)
                or not isinstance(value, torch.Tensor)
                or key.ndim != 4
                or key.shape != value.shape
                or key.shape[:2] != (1, self.config.num_key_value_heads)
                or key.shape[-1] != head_dim
                or key.shape[2] < 2
                or key.dtype != parameter.dtype
                or value.dtype != parameter.dtype
                or key.device != parameter.device
                or value.device != parameter.device
                or not torch.isfinite(key).all()
                or not torch.isfinite(value).all()
            ):
                raise ValueError("Unsupported finite batch-one KV layout/device/dtype")
            lengths.add(key.shape[2])
            cloned.append((key.detach().clone(), value.detach().clone()))
        if len(lengths) != 1:
            raise ValueError("Unequal prefix cache lengths")
        private_cache = self.cache_class()
        for index, (key, value) in enumerate(cloned):
            private_cache.update(key, value, index)
        return private_cache

    def _run_layer(self, index, hidden, positions, mask, cache):
        import torch

        result = self.layers[index](
            hidden,
            attention_mask=mask,
            position_ids=positions.unsqueeze(0),
            past_key_value=cache,
            output_attentions=True,
            use_cache=True,
            cache_position=positions,
        )
        if result[2] is not cache or not torch.isfinite(result[0]).all():
            raise ValueError("Unsupported returned layer/cache result")
        return result[0]

    def full_fresh_prefix(self, inputs_embeds, attention_mask):
        import torch

        hidden = self._inputs(inputs_embeds)
        if (
            attention_mask.shape != hidden.shape[:2]
            or attention_mask.device != hidden.device
            or not torch.all(attention_mask == 1)
        ):
            raise ValueError("Dense prefix reference requires an unpadded all-one mask")
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        cache = self.cache_class()
        rows = []
        with _execution(self, hidden.device):
            mask = self._model_class._update_causal_mask(
                self._mask_context,
                attention_mask.detach().clone(),
                hidden,
                positions,
                0,
                True,
            )
            for index in range(len(self.layers)):
                hidden = self._run_layer(index, hidden, positions, mask, cache)
                rows.append(
                    {
                        "layer": index,
                        "positions": positions.clone(),
                        "hidden_states": hidden.clone(),
                    }
                )
        return {
            "conditioning": "full_fresh_unpruned_prefix",
            "boundary_layer": self.boundary_layer,
            "layers": rows,
            "cache": cache,
            "full_model_or_action_reference": False,
        }

    def cache_conditioned_layer(self, layer, hidden_states, cache_position, causal_mask, old_cache):
        import torch

        hidden = self._inputs(hidden_states)
        if layer != self.boundary_layer:
            raise ValueError("Conditioned reference currently supports first pruning layer only")
        cache = self._clone_cache(old_cache)
        length = cache.key_cache[layer].shape[2]
        if (
            cache_position.ndim != 1
            or cache_position.dtype != torch.long
            or cache_position.device != hidden.device
            or cache_position.numel() != hidden.shape[1]
            or not torch.all(cache_position[1:] > cache_position[:-1])
            or cache_position.min() < 0
            or cache_position.max() >= length
        ):
            raise ValueError("Expected sorted unique actual physical overwrite positions")
        if causal_mask is not None and (
            causal_mask.shape != (1, 1, hidden.shape[1], length)
            or causal_mask.device != hidden.device
            or causal_mask.dtype != hidden.dtype
        ):
            raise ValueError("Expected actual forwarded causal mask shape/device/dtype")
        if causal_mask is None and self.config._attn_implementation == "eager":
            raise ValueError("Explicit actual mask required for conditioned eager reference")
        positions = cache_position.detach().clone()
        mask = causal_mask.detach().clone() if causal_mask is not None else None
        with _execution(self, hidden.device):
            hidden = self._run_layer(layer, hidden, positions, mask, cache)
        return {
            "conditioning": "cache_conditioned_layer_actual_boundary_input",
            "boundary_layer": layer,
            "positions": positions,
            "hidden_states": hidden,
            "cache": cache,
            "full_model_or_action_reference": False,
        }
