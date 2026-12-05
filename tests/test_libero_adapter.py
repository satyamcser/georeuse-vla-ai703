import numpy as np
import pytest

from georeuse.adapters import (
    LiberoCameraSpec,
    SimulatorStep,
    libero_task_spec,
    observation_from_libero_mapping,
)
from georeuse.types import SE3Transform


def test_libero_task_spec_sets_benchmark_and_metadata() -> None:
    task = libero_task_spec(
        suite="libero_spatial",
        task_id=3,
        task_name="pick_up_the_black_bowl",
        language_instruction="pick up the black bowl",
        bddl_file="task.bddl",
    )

    assert task.benchmark == "LIBERO"
    assert task.suite == "libero_spatial"
    assert task.bddl_file == "task.bddl"


def test_observation_from_libero_mapping_converts_rgbd_and_pose() -> None:
    camera = LiberoCameraSpec(
        rgb_key="agentview_rgb",
        depth_key="agentview_depth",
        intrinsics_key="agentview_intrinsics",
        world_from_camera_key="agentview_world_from_camera",
    )
    pose = np.eye(4, dtype=np.float64)
    pose[0, 3] = 0.25
    observation = {
        "agentview_rgb": np.ones((2, 3, 3), dtype=np.float32),
        "agentview_depth": np.full((2, 3), 1.5, dtype=np.float64),
        "agentview_intrinsics": np.array(
            [[4.0, 0.0, 1.0], [0.0, 5.0, 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        "agentview_world_from_camera": pose,
    }

    frame = observation_from_libero_mapping(observation, camera, timestamp_s=2.0)

    assert frame.rgb.dtype == np.uint8
    assert frame.rgb.shape == (2, 3, 3)
    assert frame.rgb.max() == 255
    assert frame.depth_m is not None
    assert frame.depth_m.shape == (2, 3)
    assert frame.intrinsics.width == 3
    assert frame.intrinsics.fx == 4.0
    assert isinstance(frame.world_from_camera, SE3Transform)
    assert frame.world_from_camera.translation[0] == 0.25


def test_observation_from_libero_mapping_accepts_intrinsics_mapping() -> None:
    camera = LiberoCameraSpec(
        rgb_key="rgb",
        depth_key="depth",
        intrinsics_key="intrinsics",
        world_from_camera_key="pose",
    )
    frame = observation_from_libero_mapping(
        {
            "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
            "depth": np.ones((2, 2), dtype=np.float64),
            "intrinsics": {"fx": 2.0, "fy": 2.0, "cx": 0.5, "cy": 0.5},
            "pose": np.eye(4, dtype=np.float64),
        },
        camera,
        timestamp_s=0.0,
    )

    assert frame.intrinsics.height == 2
    assert frame.intrinsics.cy == 0.5


def test_observation_from_libero_mapping_accepts_singleton_depth_channel() -> None:
    frame = observation_from_libero_mapping(
        {
            "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
            "depth": np.ones((2, 2, 1), dtype=np.float32),
            "intrinsics": np.eye(3, dtype=np.float64),
            "pose": np.eye(4, dtype=np.float64),
        },
        LiberoCameraSpec("rgb", "depth", "intrinsics", "pose"),
        timestamp_s=0.0,
    )

    assert frame.depth_m is not None
    assert frame.depth_m.shape == (2, 2)


def test_observation_from_libero_mapping_rejects_bad_depth_shape() -> None:
    camera = LiberoCameraSpec(
        rgb_key="rgb",
        depth_key="depth",
        intrinsics_key="intrinsics",
        world_from_camera_key="pose",
    )

    with pytest.raises(ValueError, match="depth observation shape"):
        observation_from_libero_mapping(
            {
                "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
                "depth": np.ones((3, 2), dtype=np.float64),
                "intrinsics": np.eye(3, dtype=np.float64),
                "pose": np.eye(4, dtype=np.float64),
            },
            camera,
            timestamp_s=0.0,
        )


def test_simulator_step_validates_step_index() -> None:
    task = libero_task_spec(
        suite="libero_goal",
        task_id=0,
        task_name="task",
        language_instruction="do task",
    )
    frame = observation_from_libero_mapping(
        {
            "rgb": np.zeros((1, 1, 3), dtype=np.uint8),
            "depth": np.ones((1, 1), dtype=np.float64),
            "intrinsics": np.eye(3, dtype=np.float64),
            "pose": np.eye(4, dtype=np.float64),
        },
        LiberoCameraSpec("rgb", "depth", "intrinsics", "pose"),
        timestamp_s=0.0,
    )

    with pytest.raises(ValueError, match="step_index"):
        SimulatorStep(task=task, step_index=-1, observation=frame, done=False)
