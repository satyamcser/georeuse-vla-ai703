import pytest

from georeuse.policy import WristRiskConfig, WristRiskPolicy


def geometry_summary(
    *,
    reuse_rate: float = 0.5,
    transport_rate: float = 0.4,
    collision_recompute_count: int = 0,
    candidate_count: int = 100,
) -> dict[str, float]:
    return {
        "reuse_rate": reuse_rate,
        "transport_rate": transport_rate,
        "recompute_rate": 1.0 - reuse_rate,
        "collision_recompute_count": float(collision_recompute_count),
        "post_attention_candidate_count": float(candidate_count),
    }


def correspondence_summary(
    *,
    displacement_px: float = 40.0,
    valid_rate: float = 0.6,
) -> dict[str, float]:
    return {
        "mean_pixel_displacement_px": displacement_px,
        "valid_correspondence_rate": valid_rate,
    }


def test_primary_stream_always_uses_georeuse() -> None:
    policy = WristRiskPolicy(WristRiskConfig(max_reuse_rate=0.1))

    decision = policy.decide(
        stream="primary",
        geometry_summary=geometry_summary(reuse_rate=0.95),
        correspondence_summary=correspondence_summary(displacement_px=200.0),
    )

    assert decision.use_georeuse
    assert decision.reason == "primary stream always uses GeoReuse"


def test_wrist_stream_uses_georeuse_when_within_thresholds() -> None:
    policy = WristRiskPolicy()

    decision = policy.decide(
        stream="wrist",
        geometry_summary=geometry_summary(reuse_rate=0.5, transport_rate=0.45),
        correspondence_summary=correspondence_summary(displacement_px=48.0),
    )

    assert decision.use_georeuse
    assert decision.metrics["reuse_rate"] == pytest.approx(0.5)


def test_wrist_stream_falls_back_on_high_reuse_rate() -> None:
    policy = WristRiskPolicy(WristRiskConfig(max_reuse_rate=0.6))

    decision = policy.decide(
        stream="wrist",
        geometry_summary=geometry_summary(reuse_rate=0.64, transport_rate=0.49),
        correspondence_summary=correspondence_summary(displacement_px=32.0),
    )

    assert not decision.use_georeuse
    assert "reuse_rate=0.6400" in decision.reason


def test_wrist_stream_falls_back_on_low_valid_correspondence_rate() -> None:
    policy = WristRiskPolicy(WristRiskConfig(min_valid_correspondence_rate=0.7))

    decision = policy.decide(
        stream="wrist",
        geometry_summary=geometry_summary(reuse_rate=0.4),
        correspondence_summary=correspondence_summary(valid_rate=0.6),
    )

    assert not decision.use_georeuse
    assert "valid_correspondence_rate=0.6000" in decision.reason


def test_wrist_risk_config_rejects_bad_thresholds() -> None:
    with pytest.raises(ValueError, match="max_reuse_rate"):
        WristRiskConfig(max_reuse_rate=1.5)
