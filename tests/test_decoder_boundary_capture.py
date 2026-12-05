import copy
import json
from contextlib import nullcontext
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pytest
from test_isolated_decoder_reference import model as model

from georeuse.experiments.cache_slot_observer import CacheSlotObserver
from georeuse.experiments.decoder_boundary_capture import install_decoder_boundary_capture
from georeuse.experiments.isolated_decoder_reference import IsolatedDecoderReference

torch = pytest.importorskip("torch")


class CpuEvent:
    def __init__(self, **kwargs):
        pass

    def record(self):
        pass

    def elapsed_time(self, other):
        return 1.0


def invoke(model, hidden, old):
    with patch.object(torch.cuda, "Event", CpuEvent), patch.object(torch.cuda, "synchronize"):
        return model(
            inputs_embeds=hidden,
            attention_mask=torch.ones(1, hidden.shape[1]),
            past_key_values=old.to_legacy_cache() if old else None,
            use_cache=True,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )


def run(model, path=None, *, failure=False, budget=1024**3):
    reference = IsolatedDecoderReference(model) if path else None
    observer = CacheSlotObserver(reference.cache_class, model.layers) if path else None
    capture = install_decoder_boundary_capture(
        model,
        path=path,
        reference=reference,
        max_snapshot_bytes=budget,
        provenance_reader=(
            lambda: [
                [asdict(slot) for slot in layer] for layer in observer.ledger.pending_snapshot()
            ]
        )
        if observer
        else None,
    )
    original_forwards = [layer.forward for layer in model.layers]
    if observer:
        observer.install()
    cache, results, inputs = None, [], []
    torch.manual_seed(813)
    np.random.seed(813)
    try:
        for query in range(3):
            hidden = torch.randn(1, 8, 16)
            inputs.append(hidden.clone())
            model.config.proportion_attn_var = None if query == 0 else [0.5] * 12
            if observer:
                observer.begin_query(0, query, reset=query == 0)
            succeeded = False
            try:
                with (
                    capture.query(0, query, evidence={"query_input": query})
                    if capture
                    else nullcontext()
                ):
                    result = invoke(model, hidden, cache)
                    results.append(result)
                    cache = result.past_key_values
                    if failure and query == 1:
                        raise RuntimeError("after partial real query")
                succeeded = True
            finally:
                if observer:
                    observer.finish_query(succeeded=succeeded)
    finally:
        if capture:
            capture.close()
        if observer:
            observer.uninstall()
            assert all(a == b.forward for a, b in zip(original_forwards, model.layers, strict=True))
    return results, inputs, capture, torch.get_rng_state(), np.random.get_state()


def test_disabled_does_not_inspect_objects_or_change_anything():
    assert install_decoder_boundary_capture(object(), reference=object()) is None


def test_actual_pinned_original_outputs_cache_counters_rng_and_replay(model, tmp_path):
    baseline_model = copy.deepcopy(model)
    off = run(baseline_model)
    on = run(model, tmp_path / "decoder.jsonl")
    assert torch.equal(off[3], on[3])
    np.testing.assert_equal(off[4], on[4])
    assert (model.all_FLOPs, model.total_cuda_time, model.num_forward) == (
        baseline_model.all_FLOPs,
        baseline_model.total_cuda_time,
        baseline_model.num_forward,
    )
    for actual, expected in zip(on[0], off[0], strict=True):
        torch.testing.assert_close(
            actual.last_hidden_state, expected.last_hidden_state, rtol=0, atol=0
        )
        for a, e in zip(actual.past_key_values, expected.past_key_values, strict=True):
            assert torch.equal(a[0], e[0]) and torch.equal(a[1], e[1])
    capture = on[2]
    assert all(row["known"] and row["succeeded"] for row in capture.records)
    first, second = capture.records[:2]
    assert first["before_layers"] == 2 and first["after_layers"] == 3
    assert all(slot["computation_query"] == 0 for slot in second["before_provenance"][2])
    assert second["after_provenance"][2][1]["computation_query"] == 0
    assert all(
        slot["computation_query"] == 1
        for index, slot in enumerate(second["after_provenance"][2])
        if index != 1
    )
    assert capture.records[2]["before_provenance"][2][1]["computation_query"] == 0
    query = capture.replay(second)
    conditioned, actual = query["cache_conditioned_layer"], query["actual"]
    torch.testing.assert_close(
        conditioned["hidden_states"], actual["boundary_output"], rtol=0, atol=0
    )
    for a, name in zip(conditioned["cache"][2], ("after_key_2", "after_value_2"), strict=True):
        assert torch.equal(a, actual[name])
    assert query["full_fresh_prefix"]["layers"][-1]["positions"].numel() == 8
    assert conditioned["positions"].numel() == 7
    assert capture.replay(first)["cache_conditioned_layer"] is None
    for result, hidden in zip(on[0], on[1], strict=True):
        assert result.last_hidden_state.shape[0] == hidden.shape[0]
    for row in capture.records:
        path = tmp_path / row["tensor_file"]
        assert path.exists()
        values = torch.load(path, weights_only=True)
        assert torch.equal(values["dense_inputs"], on[1][row["query"]])


def test_snapshot_budget_unknown_does_not_interrupt_or_change_original(model, tmp_path):
    baseline = run(copy.deepcopy(model))
    observed = run(model, tmp_path / "limited.jsonl", budget=1)
    assert all(not row["known"] and row["succeeded"] for row in observed[2].records)
    for expected, actual in zip(baseline[0], observed[0], strict=True):
        assert torch.equal(expected.last_hidden_state, actual.last_hidden_state)
    with pytest.raises(ValueError, match="Unknown"):
        observed[2].replay(observed[2].records[0])


def test_partial_failed_query_preserves_error_tensors_and_restores_hooks(model, tmp_path):
    with pytest.raises(RuntimeError, match="partial real"):
        run(model, tmp_path / "failure.jsonl", failure=True)
    rows = [json.loads(line) for line in (tmp_path / "failure.jsonl").read_text().splitlines()][1:]
    assert rows[0]["known"] and rows[0]["succeeded"]
    assert not rows[1]["known"] and not rows[1]["succeeded"]
    assert "after_key_2" in rows[1]["tensor_layouts"]
    assert not model._forward_pre_hooks
    assert not model.layers[2]._forward_pre_hooks and not model.layers[2]._forward_hooks
    assert all("forward" not in vars(layer) for layer in model.layers)


def test_scope_nesting_duplicate_close_and_tamper_guards(model, tmp_path):
    reference = IsolatedDecoderReference(model)
    capture = install_decoder_boundary_capture(
        model, path=tmp_path / "scopes.jsonl", reference=reference
    )
    try:
        with capture.query(0, 0):
            with pytest.raises(ValueError, match="non-nested"):
                with capture.query(0, 1):
                    pass
            with pytest.raises(ValueError, match="active"):
                capture.close()
            result = invoke(model, torch.randn(1, 8, 16), None)
            assert result is not None
        with pytest.raises(ValueError, match="already recorded"):
            with capture.query(0, 0):
                pass
        with pytest.raises(ValueError, match="Close"):
            capture.replay(capture.records[0])
    finally:
        capture.close()
    path = tmp_path / capture.records[0]["tensor_file"]
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Unverified"):
        capture.replay(capture.records[0])


def test_incomplete_and_repeated_calls_are_unknown_original_still_runs(model, tmp_path):
    reference = IsolatedDecoderReference(model)
    capture = install_decoder_boundary_capture(
        model, path=tmp_path / "repeated.jsonl", reference=reference
    )
    try:
        with capture.query(0, 0):
            pass
        assert not capture.records[0]["known"]
        with capture.query(0, 1):
            invoke(model, torch.randn(1, 8, 16), None)
            invoke(model, torch.randn(1, 8, 16), None)
        assert not capture.records[1]["known"]
    finally:
        capture.close()


def test_wrong_reference_owner_rejected_before_file_or_hook(model, tmp_path):
    reference = IsolatedDecoderReference(copy.deepcopy(model))
    path = tmp_path / "wrong-owner.jsonl"
    with pytest.raises(ValueError, match="owner"):
        install_decoder_boundary_capture(model, path=path, reference=reference)
    assert not path.exists() and not model._forward_pre_hooks


def test_changed_source_weights_unknown_but_original_forward_continues(model, tmp_path):
    reference = IsolatedDecoderReference(model)
    capture = install_decoder_boundary_capture(
        model, path=tmp_path / "changed.jsonl", reference=reference
    )
    try:
        with torch.no_grad():
            model.layers[0].self_attn.q_proj.weight.add_(0.01)
        with capture.query(0, 0):
            assert invoke(model, torch.randn(1, 8, 16), None) is not None
        assert capture.records[0]["succeeded"] and not capture.records[0]["known"]
    finally:
        capture.close()


def test_episode_reset_and_owned_record_replay_guard(model, tmp_path):
    reference = IsolatedDecoderReference(model)
    capture = install_decoder_boundary_capture(
        model, path=tmp_path / "reset.jsonl", reference=reference
    )
    try:
        for episode in (0, 1):
            model.config.proportion_attn_var = None
            with capture.query(episode, 0):
                invoke(model, torch.randn(1, 8, 16), None)
    finally:
        capture.close()
    assert [row["episode"] for row in capture.records] == [0, 1]
    assert all(row["before_layers"] == 2 for row in capture.records)
    with pytest.raises(ValueError, match="Unowned"):
        capture.replay(copy.deepcopy(capture.records[0]))


def test_replay_rejects_cache_observer_until_actual_restoration(model, tmp_path):
    _, _, capture, _, _ = run(model, tmp_path / "restore.jsonl")
    observer = CacheSlotObserver(capture.reference.cache_class, model.layers)
    observer.install()
    try:
        with pytest.raises(ValueError, match="hook"):
            capture.replay(capture.records[1])
    finally:
        observer.uninstall()
    assert capture.replay(capture.records[1])["cache_conditioned_layer"] is not None
