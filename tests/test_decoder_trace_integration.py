import copy
import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from test_decoder_boundary_capture import invoke
from test_isolated_decoder_reference import model as model

from georeuse.experiments.cache_slot_observer import CacheSlotObserver
from georeuse.experiments.cache_slot_trace import CacheSlotTrace, install_cache_slot_trace
from georeuse.experiments.decoder_boundary_capture import install_decoder_boundary_capture
from georeuse.experiments.isolated_decoder_reference import IsolatedDecoderReference

torch = pytest.importorskip("torch")


def setup(model, tmp_path):
    reference = IsolatedDecoderReference(model)
    observer = CacheSlotObserver(reference.cache_class, model.layers)
    trace = CacheSlotTrace(observer, tmp_path / "slots.jsonl", patches_per_camera=4)
    trace.decoder_capture = install_decoder_boundary_capture(
        model,
        path=tmp_path / "decoder.jsonl",
        reference=reference,
        provenance_reader=lambda: [
            [asdict(slot) for slot in layer] for layer in observer.ledger.pending_snapshot()[:3]
        ],
    )
    trace.decoder_capture.require_query_commit = True
    observer.install()
    return trace


def execute(model, trace=None, *, failure=False, mutation=False, unassociated=False):
    seen = []

    def action(cfg, model, observation, task, last_caches=None):
        model.config.proportion_attn_var = None if last_caches is None else [0.5] * 12
        result = invoke(
            model,
            torch.arange(128).reshape(1, 8, 16).float() / 100 + len(seen),
            last_caches["past_key_values"] if last_caches else None,
        )
        output = (
            result.last_hidden_state.detach().numpy(),
            {"past_key_values": result.past_key_values},
            [],
            {},
        )
        seen.append(output)
        if mutation:
            observation["full_image"][:] = 1
        if failure:
            raise RuntimeError("partial original query")
        return output

    upstream = SimpleNamespace(get_action=action)
    if trace:
        trace.install_action(upstream)
    cache = None
    try:
        for _query in range(3):
            observation = {
                "full_image": np.zeros((2, 2, 3), dtype=np.uint8),
                "wrist_image": np.zeros((2, 2, 3), dtype=np.uint8),
            }
            result = upstream.get_action(None, model, observation, "task", last_caches=cache)
            assert result is seen[-1]
            cache = dict(result[1]) if unassociated else result[1]
    finally:
        if trace:
            trace.close()
            assert upstream.get_action is action
    return seen


def test_actual_controller_commit_epochs_close_and_private_saved_replays(model, tmp_path):
    baseline = copy.deepcopy(model)
    off = execute(baseline)
    trace = setup(model, tmp_path)
    on = execute(model, trace)
    assert model.num_forward == baseline.num_forward == 3
    assert model.all_FLOPs == baseline.all_FLOPs
    for actual, expected in zip(on, off, strict=True):
        assert np.array_equal(actual[0], expected[0])
        for a, e in zip(actual[1]["past_key_values"], expected[1]["past_key_values"], strict=True):
            assert torch.equal(a[0], e[0]) and torch.equal(a[1], e[1])
    rows = trace.decoder_capture.records
    assert [(row["episode"], row["query"]) for row in rows] == [(0, i) for i in range(3)]
    assert all(row["query_commit"]["provenance_known"] for row in rows)
    assert rows[2]["before_provenance"][2][1]["computation_query"] == 0
    assert rows[2]["query_commit"]["slots"][2][1]["computation_query"] == 0
    rng, count = torch.get_rng_state(), model.num_forward
    replay = trace.decoder_capture.save_replays()
    assert torch.equal(rng, torch.get_rng_state()) and model.num_forward == count
    assert all(row["succeeded"] for row in replay)
    assert len(replay[0]["conditioning"]) == 1 and len(replay[1]["conditioning"]) == 2
    for row in replay:
        path = tmp_path / row["tensor_file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["tensor_sha256"]
        saved = torch.load(path, weights_only=True)
        assert all(isinstance(value, torch.Tensor) for value in saved.values())
        if row["query"]:
            actual = torch.load(tmp_path / rows[row["query"]]["tensor_file"], weights_only=True)
            assert torch.equal(saved["conditioned_hidden"], actual["boundary_output"])
    records = [json.loads(line) for line in (tmp_path / "decoder.jsonl").read_text().splitlines()]
    assert sum(row["kind"] == "query_commit" for row in records) == 3
    with pytest.raises(FileExistsError):
        trace.decoder_capture.save_replays()


@pytest.mark.parametrize("condition", ["failure", "mutation", "unassociated"])
def test_failed_mutated_unassociated_queries_not_valid_replay(model, tmp_path, condition):
    trace = setup(model, tmp_path)
    if condition == "failure":
        with pytest.raises(RuntimeError, match="partial original"):
            execute(model, trace, failure=True)
    else:
        execute(model, trace, **{condition: True})
    rows = trace.decoder_capture.records
    assert not rows[-1]["known"]
    assert not model._forward_pre_hooks and not model.layers[2]._forward_hooks
    with pytest.raises(ValueError, match="Unknown"):
        trace.decoder_capture.replay(rows[-1])
    saved = trace.decoder_capture.save_replays()
    assert not saved[-1]["succeeded"] and "Unknown" in saved[-1]["error"]


def test_flag_requires_slot_trace_before_model_inspection(tmp_path):
    with pytest.raises(ValueError, match="explicit slot"):
        install_cache_slot_trace(object(), object(), decoder_trace_path=tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def test_commit_required_and_duplicate_rejected(model, tmp_path):
    trace = setup(model, tmp_path)
    execute(model, trace)
    row = trace.decoder_capture.records[0]
    commit = row.pop("query_commit")
    with pytest.raises(ValueError, match="commit missing"):
        trace.decoder_capture.replay(row)
    row["query_commit"] = commit
    with pytest.raises(ValueError, match="open capture"):
        trace.decoder_capture.commit_query(
            0, 0, succeeded=True, association_known=True, input_images_unchanged=True, slots=[]
        )


def test_invalid_cuda_workspace_budget_rejected_before_clone(model):
    with pytest.raises(ValueError, match="reserve"):
        IsolatedDecoderReference(model, cuda_reserve_bytes=-1)


def test_cuda_headroom_guard_reads_selected_device_before_allocation(monkeypatch):
    from georeuse.experiments.isolated_decoder_reference import allocation_headroom

    selected, reads = torch.device("cuda:0"), []

    def memory(device):
        reads.append(device)
        return 200, 1000

    monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
    assert allocation_headroom(selected, 100, 100)["free_bytes"] == 200
    with pytest.raises(ValueError, match="headroom"):
        allocation_headroom(selected, 101, 100)
    assert reads == [selected, selected]
    assert "free_bytes" not in allocation_headroom(torch.device("cpu"), 100, 100)


def test_evaluator_default_and_invalid_flags_before_import_or_model():
    from baselines.vla_cache.run_libero_subset_eval import _validate_decoder_boundary_args

    _validate_decoder_boundary_args(SimpleNamespace(decoder_boundary_trace=None))
    base = dict(
        decoder_boundary_trace="decoder.jsonl",
        cache_slot_trace="slots.jsonl",
        use_vla_cache=True,
        temporal_frame_protocol="cache-epoch",
        georeuse_cache_mode="off",
    )
    _validate_decoder_boundary_args(SimpleNamespace(**base))
    for key, value in (
        ("cache_slot_trace", None),
        ("use_vla_cache", False),
        ("temporal_frame_protocol", "faithful-upstream"),
        ("georeuse_cache_mode", "kv-transport-inline-filter"),
    ):
        with pytest.raises(ValueError):
            _validate_decoder_boundary_args(SimpleNamespace(**{**base, key: value}))


def test_actual_installer_clones_before_hooks_and_restores_on_close(model, tmp_path):
    class Model:
        def _build_multimodal_attention(self, input_embeddings, projected_patch_embeddings):
            multimodal_embeddings = torch.cat(
                [
                    input_embeddings[:, :1, :],
                    projected_patch_embeddings,
                    input_embeddings[:, 1:, :],
                ],
                dim=1,
            )
            return multimodal_embeddings

    model.layers.extend(copy.deepcopy(model.layers[0]) for _ in range(28))
    outer = Model()
    outer.language_model = SimpleNamespace(get_decoder=lambda: model)
    outer.vision_backbone = SimpleNamespace(
        get_num_patches=lambda: 256, get_num_images_in_input=lambda: 2
    )

    def action(*args, **kwargs):
        raise AssertionError("installer must not call policy")

    upstream = SimpleNamespace(get_action=action)
    trace = install_cache_slot_trace(
        upstream,
        outer,
        trace_path=tmp_path / "slots.jsonl",
        protocol="cache-epoch",
        use_vla_cache=True,
        decoder_trace_path=tmp_path / "decoder.jsonl",
    )
    assert trace.decoder_capture.require_query_commit
    assert not any(
        module._forward_hooks for module in trace.decoder_capture.reference.layers.modules()
    )
    assert model._forward_pre_hooks
    trace.close()
    assert upstream.get_action is action and not model._forward_pre_hooks
    assert not model.layers[2]._forward_hooks
    header = json.loads((tmp_path / "decoder.jsonl").read_text().splitlines()[0])
    assert "private_reference_runtime" in header["loaded_sources"]
    assert "decoder_capture_runtime" in header["loaded_sources"]
