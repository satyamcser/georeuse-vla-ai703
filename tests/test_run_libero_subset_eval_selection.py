import sys
from types import ModuleType

from baselines.vla_cache.run_libero_subset_eval import _install_vla_cache_selection_trace


def test_selection_trace_wrapper_avoids_duplicate_upstream_selection(monkeypatch):
    experiments = ModuleType("experiments")
    robot = ModuleType("experiments.robot")
    openvla_utils = ModuleType("experiments.robot.openvla_utils")
    vla_cache_utils = ModuleType("experiments.robot.vla_cache_utils")

    def duplicate_selection(*args, **kwargs):
        raise AssertionError("upstream task_relevant_selection should not be called")

    openvla_utils.task_relevant_selection = duplicate_selection
    vla_cache_utils.token_attention_merge = lambda *args, **kwargs: list(range(256))
    vla_cache_utils.get_top_attention_patches = lambda *args, **kwargs: [2, 4]

    monkeypatch.setitem(sys.modules, "experiments", experiments)
    monkeypatch.setitem(sys.modules, "experiments.robot", robot)
    monkeypatch.setitem(sys.modules, "experiments.robot.openvla_utils", openvla_utils)
    monkeypatch.setitem(sys.modules, "experiments.robot.vla_cache_utils", vla_cache_utils)

    summaries = []
    _install_vla_cache_selection_trace(
        None,
        on_selection=summaries.append,
        token_filter=None,
        write_trace=False,
    )

    image = object()
    result_image, remaining = openvla_utils.task_relevant_selection(
        object(),
        image,
        [1, 2, 3, 4],
        primary=True,
        top_k=2,
    )

    assert result_image is image
    assert remaining == [2, 4]
    assert len(summaries) == 1
    assert summaries[0].remaining_patch_ids == (1, 3)
    assert summaries[0].top_attention_patch_ids == (2, 4)
