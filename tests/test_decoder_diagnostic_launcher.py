import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scripts/run_stage1_cache_slot_diagnostic.sh"
WRAPPER = ROOT / "scripts/run_stage1_decoder_boundary_diagnostic.sh"
RUN = "/rhome/satyam/projects/georeuse-vla/runs/stage1-decoder-boundary-20261004-cpu-dryrun"


def invoke(path, **overrides):
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "1",
        "GEOREUSE_DIAGNOSTIC_RUN_ROOT": RUN,
        "GEOREUSE_VISION_BOUNDARY_TRACE": "false",
        "GEOREUSE_FRAME_COHERENCE_TRACE": "false",
        "GEOREUSE_SENSOR_ORIGIN_TRACE": "false",
        "GEOREUSE_DECODER_BOUNDARY_TRACE": "false",
        **overrides,
    }
    return subprocess.run(
        ["bash", str(path), "--dry-run"], env=env, capture_output=True, text=True, timeout=10
    )


def test_default_launcher_no_decoder_and_invalid_partial_decoder_rejected():
    result = invoke(BASE)
    assert result.returncode == 0 and "decoder=false" in result.stdout
    assert invoke(BASE, GEOREUSE_DECODER_BOUNDARY_TRACE="true").returncode == 2
    result = invoke(
        BASE,
        GEOREUSE_DECODER_BOUNDARY_TRACE="true",
        GEOREUSE_VISION_BOUNDARY_TRACE="true",
        GEOREUSE_FRAME_COHERENCE_TRACE="true",
        GEOREUSE_SENSOR_ORIGIN_TRACE="true",
    )
    assert result.returncode == 0 and "decoder=true" in result.stdout


@pytest.mark.parametrize("run", ["/tmp/forbidden", RUN + "/../escape", RUN + "//nested"])
def test_wrapper_path_guards_before_any_launch(run):
    assert invoke(WRAPPER, GEOREUSE_DIAGNOSTIC_RUN_ROOT=run).returncode == 2


def test_wrapper_inherits_all_existing_guards_without_gpu_launch():
    if not Path(
        "/rhome/satyam/projects/georeuse-vla/repo/scripts/run_stage1_cache_slot_diagnostic.sh"
    ).exists():
        pytest.skip("contained server launcher unavailable locally")
    result = invoke(WRAPPER)
    assert result.returncode == 0
    assert "boundaries=true coherence=true origins=true decoder=true" in result.stdout
    assert not Path(RUN).exists()
