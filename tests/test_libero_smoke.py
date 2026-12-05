import numpy as np
import pytest

from georeuse.experiments.libero_smoke import (
    LiberoRenderSmokeConfig,
    summarize_calibrated_observations,
    summarize_observation_mapping,
)


def test_libero_smoke_config_validates_dimensions() -> None:
    with pytest.raises(ValueError, match="camera dimensions"):
        LiberoRenderSmokeConfig(camera_height=0)


def test_libero_smoke_config_validates_camera_names() -> None:
    with pytest.raises(ValueError, match="camera_names"):
        LiberoRenderSmokeConfig(camera_names=())


def test_summarize_observation_mapping_records_shapes_and_numeric_ranges() -> None:
    summary = summarize_observation_mapping(
        {
            "agentview_image": np.zeros((2, 3, 3), dtype=np.uint8),
            "agentview_depth": np.ones((2, 3, 1), dtype=np.float32),
            "metadata": "value",
        }
    )

    assert summary["agentview_image"]["shape"] == [2, 3, 3]
    assert summary["agentview_image"]["dtype"] == "uint8"
    assert summary["agentview_depth"]["mean"] == 1.0
    assert summary["metadata"] == {"type": "str"}


def test_summarize_calibrated_observations_validates_camera_frames() -> None:
    summary = summarize_calibrated_observations(
        {
            "agentview_image": np.zeros((2, 3, 3), dtype=np.uint8),
            "agentview_depth": np.ones((2, 3, 1), dtype=np.float32),
        },
        {
            "agentview": {
                "intrinsics": [[4.0, 0.0, 1.0], [0.0, 5.0, 0.5], [0.0, 0.0, 1.0]],
                "world_from_camera": [
                    [1.0, 0.0, 0.0, 0.25],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }
        },
        timestamp_s=1.0,
    )

    assert summary["agentview"]["rgb_shape"] == [2, 3, 3]
    assert summary["agentview"]["depth_shape"] == [2, 3]
    assert summary["agentview"]["fx"] == 4.0
    assert summary["agentview"]["world_from_camera_translation"] == [0.25, 0.0, 1.0]
