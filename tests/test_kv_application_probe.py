from unittest.mock import patch

import torch

from analysis.stage1_kv_application_gpu_probe import foreign_compute_pids, verify_snapshot


def test_component_copy_scope_preserves_snapshots_on_cpu():
    assert verify_snapshot(torch, torch.device("cpu")) == 4


def test_foreign_occupancy_guard_excludes_only_own_pid_and_other_gpus():
    with patch("analysis.stage1_kv_application_gpu_probe.os.getpid", return_value=10), \
            patch("analysis.stage1_kv_application_gpu_probe.subprocess.check_output",
                  return_value="GPU-selected, 10\nGPU-selected, 11\nGPU-other, 12\n"):
        assert foreign_compute_pids("GPU-selected") == [11]
