"""Interpretable wrist-stream risk gates for Stage 1 GeoReuse."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WristRiskConfig:
    """Thresholds for deciding when wrist GeoReuse should fall back.

    The first Stage 1 policy is intentionally deterministic. It is a safety
    gate over already-traced geometry summaries, not a learned scheduler.
    """

    max_reuse_rate: float = 0.60
    max_transport_rate: float = 0.60
    max_collision_rate: float = 0.20
    max_mean_pixel_displacement_px: float = 64.0
    min_valid_correspondence_rate: float = 0.50

    def __post_init__(self) -> None:
        for name in (
            "max_reuse_rate",
            "max_transport_rate",
            "max_collision_rate",
            "min_valid_correspondence_rate",
        ):
            value = float(getattr(self, name))
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.max_mean_pixel_displacement_px < 0.0:
            raise ValueError("max_mean_pixel_displacement_px must be non-negative")


@dataclass(frozen=True)
class WristRiskDecision:
    """Decision emitted by the wrist risk gate for one stream/query."""

    stream: str
    use_georeuse: bool
    reason: str
    risk_score: float
    metrics: dict[str, float]


@dataclass(frozen=True)
class WristRiskPolicy:
    """Deterministic per-query wrist fallback policy.

    Primary-camera selections are always allowed to use GeoReuse. Wrist-camera
    selections fall back to upstream VLA-Cache if any configured risk threshold
    is exceeded.
    """

    config: WristRiskConfig = WristRiskConfig()

    def decide(
        self,
        *,
        stream: str,
        geometry_summary: Mapping[str, Any],
        correspondence_summary: Mapping[str, Any] | None = None,
    ) -> WristRiskDecision:
        metrics = _metrics_from_summaries(geometry_summary, correspondence_summary)
        if stream != "wrist":
            return WristRiskDecision(
                stream=stream,
                use_georeuse=True,
                reason="primary stream always uses GeoReuse",
                risk_score=0.0,
                metrics=metrics,
            )

        checks = (
            (
                "reuse_rate",
                metrics["reuse_rate"],
                self.config.max_reuse_rate,
                "wrist reuse rate above threshold",
            ),
            (
                "transport_rate",
                metrics["transport_rate"],
                self.config.max_transport_rate,
                "wrist transport rate above threshold",
            ),
            (
                "collision_rate",
                metrics["collision_rate"],
                self.config.max_collision_rate,
                "wrist target-collision rate above threshold",
            ),
            (
                "mean_pixel_displacement_px",
                metrics["mean_pixel_displacement_px"],
                self.config.max_mean_pixel_displacement_px,
                "wrist pixel displacement above threshold",
            ),
        )
        risk_score = 0.0
        reasons = []
        for key, value, threshold, reason in checks:
            if threshold <= 0.0:
                overage = float("inf") if value > threshold else 0.0
            else:
                overage = value / threshold
            risk_score = max(risk_score, overage)
            if value > threshold:
                reasons.append(f"{reason}: {key}={value:.4f} > {threshold:.4f}")

        valid_rate = metrics["valid_correspondence_rate"]
        if valid_rate < self.config.min_valid_correspondence_rate:
            risk_score = max(
                risk_score,
                self.config.min_valid_correspondence_rate / max(valid_rate, 1e-9),
            )
            reasons.append(
                "wrist valid correspondence rate below threshold: "
                f"valid_correspondence_rate={valid_rate:.4f} < "
                f"{self.config.min_valid_correspondence_rate:.4f}"
            )

        if reasons:
            return WristRiskDecision(
                stream=stream,
                use_georeuse=False,
                reason="; ".join(reasons),
                risk_score=risk_score,
                metrics=metrics,
            )
        return WristRiskDecision(
            stream=stream,
            use_georeuse=True,
            reason="wrist geometry within risk thresholds",
            risk_score=risk_score,
            metrics=metrics,
        )


def _metrics_from_summaries(
    geometry_summary: Mapping[str, Any],
    correspondence_summary: Mapping[str, Any] | None,
) -> dict[str, float]:
    candidate_count = float(geometry_summary.get("post_attention_candidate_count", 0.0))
    collision_count = float(geometry_summary.get("collision_recompute_count", 0.0))
    correspondence_summary = correspondence_summary or {}
    return {
        "reuse_rate": float(geometry_summary.get("reuse_rate", 0.0)),
        "transport_rate": float(geometry_summary.get("transport_rate", 0.0)),
        "recompute_rate": float(geometry_summary.get("recompute_rate", 0.0)),
        "collision_rate": collision_count / candidate_count if candidate_count else 0.0,
        "mean_pixel_displacement_px": float(
            correspondence_summary.get("mean_pixel_displacement_px", 0.0)
        ),
        "valid_correspondence_rate": float(
            correspondence_summary.get("valid_correspondence_rate", 1.0)
        ),
    }
