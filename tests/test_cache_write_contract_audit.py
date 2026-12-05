import hashlib
import inspect
from pathlib import Path

import pytest

audit = pytest.importorskip(
    "analysis.stage1_cache_write_contract_audit",
    reason="cache contract integration tests require the model environment",
)
cache_write_probe = audit.cache_write_probe
pruning_function = audit.pruning_function
pruning_probe = audit.pruning_probe
installed_cache_source = Path(inspect.getfile(audit.DynamicCache))
pytestmark = pytest.mark.skipif(
    hashlib.sha256(installed_cache_source.read_bytes()).hexdigest()
    != "c0954c7675ca8d9e4f52a5a7f2bf81e28c52985d47490418cdf481b4a056e422",
    reason="integration audit targets the captured VLA-Cache patch, not stock transformers",
)


def test_actual_dynamic_cache_partial_writes_keep_older_slots():
    result = cache_write_probe()
    assert result["partial_update_tags"] == [[1] * 6, [1, 0, 1, 0, 1, 0]]


def test_actual_cache_reconstruction_aliases_storage_not_object():
    result = cache_write_probe()
    assert result["reconstructed_object_is_different"]
    assert result["reconstructed_key_storage_aliases"] == [True, True]
    assert result["alias_mutation_visible_in_original"]


def test_reconstruction_update_calls_do_not_indicate_fresh_decoder_computation():
    result = cache_write_probe()
    assert result["reconstruction_update_calls"] == [
        {"layer": 0, "incoming_slots": 6}, {"layer": 1, "incoming_slots": 6},
    ]
    assert result["partial_update_tags"][1] == [1, 0, 1, 0, 1, 0]


def test_actual_single_token_append_and_crop_are_not_partial_overwrite():
    result = cache_write_probe()
    assert result["single_token_branch_tags"] == [[1] * 6 + [2], [1, 0, 1, 0, 1, 0, 2]]
    assert result["after_crop_tags"] == result["partial_update_tags"]


def test_pinned_pruning_uses_forwarded_positions_not_requested_schedule():
    source_path = Path(__file__).resolve().parents[1] / (
        "artifacts/remote/cache_write_contract_sources_20261003/modeling_llama.py"
    )
    if not source_path.exists():
        source_path = installed_cache_source.parent / "models/llama/modeling_llama.py"
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == (
        "34b00dd58c9887780a7947329cb96468a7fe1427e8fa49dc773ce2c1afc627d4"
    )
    result = pruning_probe(source_path.read_text(), str(source_path))
    assert [row["forwarded_cache_positions"] for row in result["steps"]] == [
        [0, 2, 3, 4, 5], [0, 2, 4, 5], [0, 2, 4, 5], [0, 2, 5],
    ]
    assert result["steps"][2]["retained_selected_reusable"] == [1, 3]


@pytest.mark.parametrize("source", ["", "class LlamaModel:\n    def forward(self):\n        pass"])
def test_ast_contract_rejects_missing_pruning_branch(source):
    with pytest.raises(ValueError):
        pruning_function(source)
