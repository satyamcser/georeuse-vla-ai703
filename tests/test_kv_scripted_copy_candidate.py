import torch

from analysis.stage1_kv_scripted_copy_candidate import compile_copy, verify


def test_scripted_copy_exact_snapshot_equivalence_on_cpu():
    assert verify(compile_copy(), torch.device("cpu")) == 48
