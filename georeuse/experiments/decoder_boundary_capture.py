"""Private observation of dense inputs and the first actual pruning boundary."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
import json
from pathlib import Path


class DecoderBoundaryCapture:
    """Observe original calls only; unsupported associations remain unknown.

    The private reference must be constructed BEFORE any live observer hooks.
    This class neither constructs it nor invokes it during an original query.
    """

    def __init__(
        self,
        decoder,
        path,
        *,
        reference,
        loaded_sources=None,
        provenance_reader=None,
        max_snapshot_bytes=1024**3,
    ):
        import torch

        if (
            decoder.training
            or tuple(decoder.pruning_loc) != (2, 6, 9, 11)
            or reference.boundary_layer != 2
            or len(decoder.layers) < 3
        ):
            raise ValueError("Unsupported decoder capture boundary")
        if type(max_snapshot_bytes) is not int or max_snapshot_bytes <= 0:
            raise ValueError("Positive snapshot byte budget required")
        reference.validate_capture_owner(decoder)
        self.torch, self.decoder, self.reference = torch, decoder, reference
        self.layer = decoder.layers[2]
        self.signatures = {
            "dense": inspect.signature(decoder.forward),
            "layer": inspect.signature(self.layer.forward),
        }
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sink = self.path.open("x", encoding="utf-8")
        self.provenance_reader = provenance_reader
        self.max_bytes, self.snapshot_bytes = max_snapshot_bytes, 0
        self.active, self.handles, self.records, self.seen = None, [], [], set()
        self.closed = False
        self.require_query_commit = False
        self._write(
            {
                "kind": "header",
                "schema_version": 1,
                "boundary_layer": 2,
                "scope": "original decoder observation; no extra forward or action change",
                "loaded_sources": loaded_sources or reference.loaded_sources,
                "attention_backend": reference.config._attn_implementation,
                "torch_version": torch.__version__,
                "prefix_parameter_bytes": sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in reference.layers.parameters()
                ),
                "max_snapshot_bytes": self.max_bytes,
                "allocation_guard": reference.allocation_guard,
                "conditioning": [
                    "full_fresh_unpruned_prefix",
                    "cache_conditioned_layer_actual_boundary_input",
                ],
                "full_model_or_action_reference": False,
                "provenance_scope": "provisional boundary snapshots; query commit separate",
            }
        )

    def _write(self, row):
        self.sink.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self.sink.flush()

    def _tensor(self, name, tensor):
        if tensor is None:
            self.active["none_tensors"].append(name)
            return
        if not isinstance(tensor, self.torch.Tensor):
            raise ValueError("Unsupported non-tensor input/output")
        byte_count = tensor.numel() * tensor.element_size()
        if self.snapshot_bytes + byte_count > self.max_bytes:
            raise ValueError("Private CPU snapshot byte budget exceeded")
        self.active["tensors"][name] = tensor.detach().to("cpu").clone().contiguous()
        self.snapshot_bytes += byte_count

    def _cache(self, name, cache):
        if type(cache) is not self.reference.cache_class:
            raise ValueError("Unverified cache class/envelope")
        if len(cache.key_cache) != len(cache.value_cache):
            raise ValueError("Unequal cache layer counts")
        length = min(3, len(cache.key_cache))
        self.active[name + "_layers"] = length
        self.active[name + "_seen_tokens"] = int(cache._seen_tokens)
        for index in range(length):
            self._tensor(f"{name}_key_{index}", cache.key_cache[index])
            self._tensor(f"{name}_value_{index}", cache.value_cache[index])

    def _observe(self, operation):
        if self.active is None or not self.active["known"]:
            return
        try:
            self.reference.validate_capture_owner(self.decoder)
            operation()
        except Exception as error:
            # Observation failure is not a tensor rollback or a model failure.
            self.active["known"] = False
            self.active["errors"].append(f"{type(error).__name__}: {error}")

    def _dense(self, module, args, kwargs):
        def capture():
            if "dense_inputs" in self.active["tensors"]:
                raise ValueError("Repeated decoder call within query")
            bound = self.signatures["dense"].bind(*args, **kwargs).arguments
            hidden, mask = bound.get("inputs_embeds"), bound.get("attention_mask")
            if (
                bound.get("input_ids") is not None
                or hidden is None
                or hidden.ndim != 3
                or hidden.shape[0] != 1
                or hidden.shape[1] < 2
                or mask is None
                or mask.shape != hidden.shape[:2]
                or not self.torch.all(mask == 1)
            ):
                raise ValueError("Unsupported dense multimodal input/mask")
            self._tensor("dense_inputs", hidden)
            self._tensor("dense_attention_mask", mask)

        self._observe(capture)
        return None

    def _before(self, module, args, kwargs):
        def capture():
            if "boundary_inputs" in self.active["tensors"]:
                raise ValueError("Repeated boundary call within query")
            bound = self.signatures["layer"].bind(*args, **kwargs).arguments
            if not bound.get("use_cache") or not bound.get("output_attentions"):
                raise ValueError("Unsupported actual layer flags")
            hidden, positions = bound.get("hidden_states"), bound.get("cache_position")
            ids = bound.get("position_ids")
            if (
                hidden is None
                or hidden.ndim != 3
                or hidden.shape[0] != 1
                or hidden.shape[1] < 2
                or positions is None
                or ids is None
                or positions.ndim != 1
                or positions.numel() != hidden.shape[1]
                or not self.torch.equal(ids, positions.unsqueeze(0))
                or not self.torch.all(positions[1:] > positions[:-1])
            ):
                raise ValueError("Unsupported actual forwarded layer positions/layout")
            self._tensor("boundary_inputs", hidden)
            self._tensor("cache_position", positions)
            self._tensor("position_ids", ids)
            self._tensor("causal_mask", bound.get("attention_mask"))
            self._cache("before", bound.get("past_key_value"))
            self.active["before_provenance"] = (
                copy.deepcopy(self.provenance_reader()) if self.provenance_reader else None
            )

        self._observe(capture)
        return None

    def _after(self, module, args, kwargs, output):
        def capture():
            if not isinstance(output, tuple) or len(output) != 3:
                raise ValueError("Unsupported actual layer output")
            if "boundary_output" in self.active["tensors"]:
                raise ValueError("Repeated boundary result within query")
            self._tensor("boundary_output", output[0])
            self._cache("after", output[2])
            self.active["after_provenance"] = (
                copy.deepcopy(self.provenance_reader()) if self.provenance_reader else None
            )

        self._observe(capture)
        return None

    def install(self):
        if self.handles or self.closed:
            raise ValueError("Capture already installed or closed")
        try:
            self.handles.append(
                self.decoder.register_forward_pre_hook(self._dense, with_kwargs=True)
            )
            self.handles.append(
                self.layer.register_forward_pre_hook(self._before, with_kwargs=True)
            )
            self.handles.append(self.layer.register_forward_hook(self._after, with_kwargs=True))
        except Exception:
            self.close()
            raise

    @contextlib.contextmanager
    def query(self, episode, query, *, evidence=None):
        if self.closed or not self.handles or self.active is not None:
            raise ValueError("Capture requires one installed non-nested query scope")
        key = episode, query
        if any(type(value) is not int or value < 0 for value in key) or key in self.seen:
            raise ValueError("Invalid or already recorded query")
        self.seen.add(key)
        self.active = {
            "kind": "query",
            "episode": episode,
            "query": query,
            "known": True,
            "succeeded": False,
            "errors": [],
            "tensors": {},
            "none_tensors": [],
            "evidence": copy.deepcopy(evidence or {}),
        }
        try:
            yield self.active
            required = {
                "dense_inputs",
                "dense_attention_mask",
                "boundary_inputs",
                "boundary_output",
                "cache_position",
                "position_ids",
                "after_key_2",
                "after_value_2",
            }
            if not required.issubset(self.active["tensors"]):
                self.active["known"] = False
                self.active["errors"].append("Incomplete original boundary observation")
            self.active["succeeded"] = True
        except BaseException as error:
            self.active["known"] = False
            self.active["errors"].append(f"Original query failed: {type(error).__name__}: {error}")
            raise
        finally:
            row, self.active = self.active, None
            tensors = row.pop("tensors")
            tensor_path = self.path.with_name(
                f"{self.path.stem}_episode_{episode:04d}_query_{query:04d}.pt"
            )
            with tensor_path.open("xb") as handle:
                self.torch.save(tensors, handle)
            row.update(
                {
                    "tensor_file": tensor_path.name,
                    "tensor_sha256": hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
                    "tensor_layouts": {
                        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                        for name, tensor in tensors.items()
                    },
                }
            )
            self._write(row)
            self.records.append(row)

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

    def commit_query(
        self, episode, query, *, succeeded, association_known, input_images_unchanged, slots
    ):
        if self.active is not None or self.closed:
            raise ValueError("Commit requires a completed query and open capture")
        rows = [row for row in self.records if (row["episode"], row["query"]) == (episode, query)]
        if len(rows) != 1 or "query_commit" in rows[0]:
            raise ValueError("Missing or duplicate query commit")
        row = rows[0]
        commit = {
            "succeeded": succeeded,
            "association_known": association_known,
            "input_images_unchanged": input_images_unchanged,
            "slots": copy.deepcopy(slots),
            "scope": "committed query state",
        }
        commit["provenance_known"] = bool(slots) and all(
            slot["computation_query"] is not None and slot["unknown_reason"] is None
            for layer in slots
            for slot in layer
        )
        row["query_commit"] = commit
        if not (succeeded and association_known and input_images_unchanged):
            row["known"] = False
            row["errors"].append("Failed or unassociated controller query commit")
        self._write(
            {
                "kind": "query_commit",
                "episode": episode,
                "query": query,
                "known": row["known"],
                **commit,
            }
        )

    def replay(self, row):
        """Explicit private computation AFTER observer hooks are restored."""
        if not self.closed or self.handles:
            raise ValueError("Close capture before private replay")
        if not row["known"] or not row["succeeded"]:
            raise ValueError("Unknown/failed query cannot be replayed as valid evidence")
        if not any(row is owned for owned in self.records):
            raise ValueError("Unowned query record")
        if self.require_query_commit and "query_commit" not in row:
            raise ValueError("Controller query commit missing")
        self.reference._validate_methods()
        path = self.path.with_name(row["tensor_file"])
        if (
            path.parent != self.path.parent
            or hashlib.sha256(path.read_bytes()).hexdigest() != row["tensor_sha256"]
        ):
            raise ValueError("Unverified private tensor file")
        values = self.torch.load(path, map_location="cpu", weights_only=True)
        device = next(self.reference.layers.parameters()).device
        values = {name: value.to(device=device) for name, value in values.items()}
        full = self.reference.full_fresh_prefix(
            values["dense_inputs"], values["dense_attention_mask"]
        )
        conditioned = None
        if row["before_layers"] == 3:
            old = tuple((values[f"before_key_{i}"], values[f"before_value_{i}"]) for i in range(3))
            conditioned = self.reference.cache_conditioned_layer(
                2,
                values["boundary_inputs"],
                values["cache_position"],
                values.get("causal_mask"),
                old,
            )
        return {
            "full_fresh_prefix": full,
            "cache_conditioned_layer": conditioned,
            "actual": values,
            "evidence": copy.deepcopy(row),
        }

    def save_replays(self):
        """Persist tensor-only private results after every live observer is closed."""
        if not self.closed:
            raise ValueError("Close capture before private replay")
        self.reference._validate_methods()
        path = self.path.with_name(self.path.stem + "_replays.jsonl")
        rows = []
        with path.open("x", encoding="utf-8") as sink:
            for source in self.records:
                row = {
                    "kind": "private_replay",
                    "episode": source["episode"],
                    "query": source["query"],
                    "succeeded": False,
                    "capture_known": source["known"],
                    "capture_sha256": source["tensor_sha256"],
                    "full_model_or_action_reference": False,
                }
                try:
                    result = self.replay(source)
                    tensors = {}
                    full = result["full_fresh_prefix"]
                    for layer in full["layers"]:
                        i = layer["layer"]
                        tensors[f"full_hidden_{i}"] = layer["hidden_states"].cpu()
                        tensors[f"full_positions_{i}"] = layer["positions"].cpu()
                        tensors[f"full_key_{i}"] = full["cache"].key_cache[i].cpu()
                        tensors[f"full_value_{i}"] = full["cache"].value_cache[i].cpu()
                    conditioned = result["cache_conditioned_layer"]
                    row["conditioning"] = [full["conditioning"]]
                    if conditioned is not None:
                        row["conditioning"].append(conditioned["conditioning"])
                        tensors["conditioned_hidden"] = conditioned["hidden_states"].cpu()
                        tensors["conditioned_positions"] = conditioned["positions"].cpu()
                        for i, (key, value) in enumerate(conditioned["cache"]):
                            tensors[f"conditioned_key_{i}"] = key.cpu()
                            tensors[f"conditioned_value_{i}"] = value.cpu()
                    output = self.path.with_name(
                        f"{self.path.stem}_replay_episode_{source['episode']:04d}"
                        f"_query_{source['query']:04d}.pt"
                    )
                    with output.open("xb") as handle:
                        self.torch.save(tensors, handle)
                    row.update(
                        succeeded=True,
                        tensor_file=output.name,
                        tensor_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                        tensor_layouts={
                            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                            for name, tensor in tensors.items()
                        },
                    )
                    del result, tensors, full, conditioned
                except Exception as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                sink.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                sink.flush()
                rows.append(row)
        return rows


def install_decoder_boundary_capture(
    decoder=None,
    *,
    path=None,
    reference=None,
    loaded_sources=None,
    provenance_reader=None,
    max_snapshot_bytes=1024**3,
):
    """Default-off returns before inspecting modules or importing torch."""
    if path is None:
        return None
    capture = DecoderBoundaryCapture(
        decoder,
        path,
        reference=reference,
        loaded_sources=loaded_sources,
        provenance_reader=provenance_reader,
        max_snapshot_bytes=max_snapshot_bytes,
    )
    try:
        capture.install()
    except Exception:
        capture.close()
        raise
    return capture
