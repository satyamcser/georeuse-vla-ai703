from dataclasses import asdict, dataclass

from analysis.stage1_risk_summary_cpu_benchmark import (
    flat_summary_mapping,
    make_summaries,
    verify,
)
from georeuse.experiments.vla_cache_geometry_join import PostAttentionGeometryJoinSummary


def test_risk_summary_decisions_match_reference():
    assert verify() == 256


def test_flat_summary_output_has_independent_mapping():
    geometry, correspondence = make_summaries("wrist", "mixed", 128)
    for summary in (geometry, correspondence):
        mapping = flat_summary_mapping(summary)
        assert mapping == asdict(summary)
        key = next(iter(mapping))
        mapping[key] = "changed"
        assert flat_summary_mapping(summary) == asdict(summary)


def test_mapping_inputs_are_not_copied():
    mapping = {"reuse_rate": 0.5}
    assert flat_summary_mapping(mapping) is mapping


def test_nested_summary_subclasses_retain_recursive_copy():
    @dataclass(frozen=True)
    class ExtendedSummary(PostAttentionGeometryJoinSummary):
        extra: list[int]

    geometry, _ = make_summaries("primary", "same", 32)
    extended = ExtendedSummary(**asdict(geometry), extra=[1, 2])
    mapping = flat_summary_mapping(extended)
    assert mapping == asdict(extended)
    mapping["extra"].append(3)
    assert extended.extra == [1, 2]
