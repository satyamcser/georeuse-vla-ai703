import pytest

from analysis.stage1_temporal_image_audit import audit_source

SOURCE = """
def run_episode(cfg, env, task_description, model, resize_size):
    env.reset()
    cache = None
    previous = None
    for index in range(3):
        observation, image = prepare_observation(env.get_observation(), resize_size)
        current = [image, observation["wrist_image"]]
        observation["prev_images"] = current
        actions, cache, images, metrics = get_action(
            cfg, model, observation, task_description, last_caches=cache,
        )
        previous = current
        for action in actions:
            env.step(action)
    return True, None, None, {"episode_step": 3}
"""


def test_audit_detects_current_frame_as_previous():
    result = audit_source(SOURCE)
    assert result["current_as_previous_stream_samples"] == 6
    assert result["cache_epoch_mismatch_stream_samples"] == 4
    assert result["cached_stream_samples"] == 4


def test_audit_distinguishes_previous_query_bookkeeping():
    corrected_fixture = SOURCE.replace(
        'observation["prev_images"] = current',
        'observation["prev_images"] = previous if previous is not None else current',
    )
    result = audit_source(corrected_fixture)
    assert result["current_as_previous_stream_samples"] == 2
    assert result["cache_epoch_mismatch_stream_samples"] == 0


def test_audit_rejects_absent_rollout_function():
    with pytest.raises(ValueError, match="exactly one"):
        audit_source("pass")
