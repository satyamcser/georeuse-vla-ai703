import hashlib
import inspect
from pathlib import Path

import pytest

audit = pytest.importorskip(
    "analysis.stage1_slot_ledger_cpu_audit", reason="actual cache audit needs model dependencies",
)
pytestmark = pytest.mark.skipif(
    hashlib.sha256(Path(inspect.getfile(audit.DynamicCache)).read_bytes()).hexdigest()
    != audit.CACHE_SHA,
    reason="requires captured patched cache implementation, not stock transformers",
)


@pytest.fixture(scope="module")
def result():
    return audit.run_audit()


def test_actual_cpu_tensors_match_known_slot_metadata_through_five_stages(result):
    assert [stage["known_tensor_matches"] for stage in result["stages"]] == [18] * 5 + [0]
    assert result["reconstructed_distinct_object"]
    assert result["reconstructed_key_value_object_aliases"]


def test_failed_actual_mutation_has_unknown_metadata_not_rolled_back_age(result):
    failed = result["stages"][-1]
    assert failed["actual_key_tags"][1][0] == 500
    assert all(state["computation_query"] is None and state["unknown_reason"]
               for layer in failed["slots"] for state in layer)
