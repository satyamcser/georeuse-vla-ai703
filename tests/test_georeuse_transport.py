import numpy as np
import pytest

from georeuse.geometry import TokenCorrespondence
from georeuse.transport import (
    TransportAction,
    build_georeuse_transport_plan,
    static_patch_georeuse_plan,
)


def make_correspondence() -> TokenCorrespondence:
    return TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2, 3], dtype=np.int64),
        target_token_indices=np.array([0, 2, -1, 3], dtype=np.int64),
        source_pixels=np.zeros((4, 2), dtype=np.float64),
        target_pixels=np.array(
            [[0.5, 0.5], [2.5, 0.5], [np.nan, np.nan], [3.5, 0.5]],
            dtype=np.float64,
        ),
        world_points_m=np.array(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [np.nan, np.nan, np.nan], [3.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        valid_mask=np.array([True, True, False, True], dtype=np.bool_),
    )


def test_georeuse_plan_reuses_transports_and_filters_tokens() -> None:
    plan = build_georeuse_transport_plan(make_correspondence())

    assert plan.source_token_count == 4
    assert plan.candidate_count == 4
    assert plan.same_token_reuse_count == 2
    assert plan.transported_token_count == 1
    assert plan.recompute_count == 1
    assert plan.reuse_rate == pytest.approx(3 / 4)

    actions = [decision.action for decision in plan.decisions]
    assert actions == [
        TransportAction.SAME_TOKEN_REUSE,
        TransportAction.TRANSPORT,
        TransportAction.RECOMPUTE,
        TransportAction.SAME_TOKEN_REUSE,
    ]
    assert plan.decisions[1].target_token_index == 2
    assert plan.decisions[1].world_point_m == (1.0, 0.0, 1.0)


def test_static_patch_plan_filters_selected_vla_cache_candidates() -> None:
    plan = static_patch_georeuse_plan(
        selected_static_patches=[0, 1, 2],
        correspondence=make_correspondence(),
    )

    assert plan.candidate_count == 3
    assert plan.same_token_reuse_count == 1
    assert plan.transported_token_count == 1
    assert plan.recompute_count == 1
    assert plan.reuse_rate == pytest.approx(2 / 3)


def test_georeuse_plan_can_disable_transport_for_ablation() -> None:
    plan = build_georeuse_transport_plan(
        make_correspondence(),
        allow_transport=False,
    )

    assert plan.same_token_reuse_count == 2
    assert plan.transported_token_count == 0
    assert plan.recompute_count == 2


def test_georeuse_plan_drops_target_collisions_conservatively() -> None:
    correspondence = TokenCorrespondence(
        source_token_indices=np.array([0, 1, 2], dtype=np.int64),
        target_token_indices=np.array([1, 1, 2], dtype=np.int64),
        source_pixels=np.zeros((3, 2), dtype=np.float64),
        target_pixels=np.zeros((3, 2), dtype=np.float64),
        world_points_m=np.zeros((3, 3), dtype=np.float64),
        valid_mask=np.array([True, True, True], dtype=np.bool_),
    )

    plan = build_georeuse_transport_plan(correspondence)

    assert [decision.action for decision in plan.decisions] == [
        TransportAction.COLLISION_RECOMPUTE,
        TransportAction.COLLISION_RECOMPUTE,
        TransportAction.SAME_TOKEN_REUSE,
    ]
    assert plan.collision_recompute_count == 2
    assert plan.reusable_count == 1


def test_georeuse_plan_rejects_out_of_range_candidates() -> None:
    with pytest.raises(ValueError, match="out-of-range"):
        build_georeuse_transport_plan(
            make_correspondence(),
            candidate_source_tokens=[4],
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["target_pixels", "world_points_m"])
def test_nonfinite_coordinates_omit_metadata_without_changing_decisions(dtype, invalid, field):
    correspondence = make_correspondence()
    coordinates = getattr(correspondence, field).astype(dtype)
    coordinates[1, 0] = invalid
    correspondence = TokenCorrespondence(
        source_token_indices=correspondence.source_token_indices,
        target_token_indices=correspondence.target_token_indices,
        source_pixels=correspondence.source_pixels,
        target_pixels=coordinates if field == "target_pixels" else correspondence.target_pixels,
        world_points_m=coordinates if field == "world_points_m" else correspondence.world_points_m,
        valid_mask=correspondence.valid_mask,
    )

    plan = build_georeuse_transport_plan(correspondence)

    assert plan.decisions[1].action is TransportAction.TRANSPORT
    assert plan.decisions[1].target_token_index == 2
    if field == "target_pixels":
        assert plan.decisions[1].target_pixel_xy is None
        assert plan.decisions[1].world_point_m == (1.0, 0.0, 1.0)
    else:
        assert plan.decisions[1].world_point_m is None
        assert plan.decisions[1].target_pixel_xy == (2.5, 0.5)


def test_scalar_finite_checks_preserve_numpy_reference_plan_equivalence():
    from analysis.stage1_geometry_finite_benchmark import verify_equivalence

    assert verify_equivalence() == 64
