import os
import subprocess
from pathlib import Path


def test_profile_capacity_ignores_library_thread_settings():
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts/run_stage1_paired_profile.sh").read_text()
    command = "env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc"
    assert f"cpu_cores=$({command})" in source
    assert 'awk -v cores="$cpu_cores"' in source
    environment = dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1")
    constrained = subprocess.check_output(command.split(), env=environment, text=True).strip()
    environment.pop("OMP_NUM_THREADS")
    environment.pop("OMP_THREAD_LIMIT")
    expected = subprocess.check_output(["nproc"], env=environment, text=True).strip()
    assert constrained == expected
    assert int(constrained) > 0
