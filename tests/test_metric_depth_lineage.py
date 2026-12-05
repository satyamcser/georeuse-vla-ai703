from types import SimpleNamespace

import numpy as np
import pytest

from georeuse.experiments.libero_correspondence import _metric_depth_from_normalized
from georeuse.experiments.metric_depth_lineage import MetricDepthLineage


def evidence():
    coefficients = {"extent": 2.0, "znear": 0.01, "zfar": 10.0}
    sim = SimpleNamespace(model=SimpleNamespace(
        stat=SimpleNamespace(extent=coefficients["extent"]),
        vis=SimpleNamespace(map=SimpleNamespace(znear=0.01, zfar=10.0)),
    ))
    raw = np.linspace(0, 1, 12, dtype=np.float32).reshape(3, 4, 1)
    metric = _metric_depth_from_normalized(sim, raw[:, :, 0])
    origin = {"known": True, "sample_sequence": 5,
              "state_before": {"environment": 1, "reset_epoch": 2},
              "state_after": {"environment": 1, "reset_epoch": 2}}
    return coefficients, raw, metric, origin


def record(lineage, coefficients, raw, metric, origin):
    lineage.record("camera", raw, metric, origin=origin, coefficients=coefficients,
                   source={"path": "test-conversion", "sha256": "test"})


def lookup(lineage, metric, **kwargs):
    return lineage.lookup("camera", metric, environment=kwargs.get("environment", 1),
                          reset_epoch=kwargs.get("reset_epoch", 2))


@pytest.mark.parametrize("layout", ["contiguous", "strided", "readonly"])
def test_conversion_witness_preserves_input_output_and_original_epoch(layout):
    coefficients, raw, metric, origin = evidence()
    if layout == "strided":
        raw = raw[:, ::-1]
        metric = metric[:, ::-1].copy()
    if layout == "readonly":
        raw.flags.writeable = False
    before = raw.copy(), metric.copy()
    lineage = MetricDepthLineage()
    record(lineage, coefficients, raw, metric, origin)
    result = lookup(lineage, metric)
    assert result["known"] and result["sample_sequence"] == 5
    assert result["conversion_lineage"]["kind"] == "normalized_to_metric_depth"
    assert not result["conversion_lineage"]["physical_registration_validated"]
    np.testing.assert_array_equal(raw, before[0])
    np.testing.assert_array_equal(metric, before[1])
    origin["state_before"]["reset_epoch"] = 999
    result["sample_sequence"] = 999
    assert lookup(lineage, metric)["sample_sequence"] == 5
    if layout != "readonly":
        raw[:] = 0
        assert lookup(lineage, metric)["known"]  # Private output retains original sample age.


@pytest.mark.parametrize("failure", [
    "unknown", "wrong_formula", "wrong_dtype", "wrong_shape", "shared_storage",
    "bad_near", "nan_coefficients", "nonfinite_input", "range", "nonfinite_output",
])
def test_unsupported_conversion_clears_previous_camera_witness(failure):
    coefficients, raw, metric, origin = evidence()
    lineage = MetricDepthLineage()
    record(lineage, coefficients, raw, metric, origin)
    if failure == "unknown":
        origin["known"] = False
    elif failure == "wrong_formula":
        metric[0, 0] += 0.01
    elif failure == "wrong_dtype":
        metric = metric.astype(np.float32)
    elif failure == "wrong_shape":
        raw = raw[:, :, 0]
    elif failure == "shared_storage":
        raw = raw.astype(np.float64)
        metric = raw[:, :, 0]
    elif failure == "bad_near":
        coefficients["znear"] = -1
    elif failure == "nan_coefficients":
        coefficients["extent"] = np.nan
    elif failure == "nonfinite_input":
        raw[0, 0, 0] = np.nan
    elif failure == "range":
        raw[0, 0, 0] = 2
    elif failure == "nonfinite_output":
        metric[0, 0] = np.inf
    record(lineage, coefficients, raw, metric, origin)
    assert not lookup(lineage, metric)["known"]


def test_copies_views_camera_epoch_mutation_and_clear_fail_closed():
    coefficients, raw, metric, origin = evidence()
    lineage = MetricDepthLineage()
    record(lineage, coefficients, raw, metric, origin)
    assert not lookup(lineage, metric.copy())["known"]
    assert not lookup(lineage, metric.view())["known"]
    assert not lookup(lineage, metric, environment=2)["known"]
    assert not lookup(lineage, metric, reset_epoch=3)["known"]
    assert not lineage.lookup("other", metric, environment=1, reset_epoch=2)["known"]
    metric[0, 0] += 1
    assert not lookup(lineage, metric)["known"]
    metric[0, 0] -= 1
    lineage.clear()
    assert not lookup(lineage, metric)["known"]
