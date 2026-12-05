"""Diagnostic sample-coordinate mapping for the pinned policy preprocessing.

This describes resize/crop coordinates, not JPEG/filter footprints or physical
frame coherence. Production geometry does not use this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt


@dataclass(frozen=True)
class CameraModelRegistration:
    """Integer pixel centers, half-pixel resize, endpoint-aligned TF crop.

    Rotation is an explicit input because calibration and image orientation
    must be verified for each stream. Cropped-out raw pixels remain mappable
    but must be excluded using model_patch_id().
    """

    raw_width: int
    raw_height: int
    rotate_180: bool
    crop_area: float = 0.9
    policy_width: int = 224
    policy_height: int = 224
    model_width: int = 224
    model_height: int = 224
    patch_cols: int = 16
    patch_rows: int = 16

    def __post_init__(self) -> None:
        dimensions = (
            self.raw_width, self.raw_height, self.policy_width, self.policy_height,
            self.model_width, self.model_height, self.patch_cols, self.patch_rows,
        )
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError("Dimensions must be positive integers")
        if min(self.policy_width, self.policy_height, self.model_width, self.model_height) < 2:
            raise ValueError("Endpoint-aligned crop requires at least two samples per axis")
        if type(self.rotate_180) is not bool:
            raise ValueError("Camera rotation must be explicit boolean evidence")
        if not isfinite(self.crop_area) or not 0 < self.crop_area <= 1:
            raise ValueError("Crop area must be finite and in (0,1]")
        if self.model_width % self.patch_cols or self.model_height % self.patch_rows:
            raise ValueError("Model dimensions must divide evenly into patches")

    def _axis(self, raw_size: int, policy_size: int, model_size: int) -> tuple[float, float]:
        span = sqrt(self.crop_area)
        crop_step = (policy_size - 1) * span / (model_size - 1)
        crop_start = (policy_size - 1) * (1 - span) / 2
        scale = policy_size / raw_size / crop_step
        offset = (0.5 * policy_size / raw_size - 0.5 - crop_start) / crop_step
        if self.rotate_180:
            return -scale, offset + scale * (raw_size - 1)
        return scale, offset

    @property
    def affine(self) -> tuple[tuple[float, float, float], ...]:
        """Model-from-raw matrix; rotated axes have negative scale."""
        sx, ox = self._axis(self.raw_width, self.policy_width, self.model_width)
        sy, oy = self._axis(self.raw_height, self.policy_height, self.model_height)
        return ((sx, 0.0, ox), (0.0, sy, oy), (0.0, 0.0, 1.0))

    def raw_to_model(self, x: float, y: float) -> tuple[float, float]:
        if not isfinite(x) or not isfinite(y):
            raise ValueError("Pixel coordinates must be finite")
        matrix = self.affine
        return matrix[0][0] * x + matrix[0][2], matrix[1][1] * y + matrix[1][2]

    def model_to_raw(self, x: float, y: float) -> tuple[float, float]:
        if not isfinite(x) or not isfinite(y):
            raise ValueError("Pixel coordinates must be finite")
        matrix = self.affine
        return (x - matrix[0][2]) / matrix[0][0], (y - matrix[1][2]) / matrix[1][1]

    def model_patch_id(self, x: float, y: float) -> int | None:
        """Patch membership uses half-open pixel-cell bounds, including edges."""
        if not isfinite(x) or not isfinite(y):
            raise ValueError("Pixel coordinates must be finite")
        if not (-0.5 <= x < self.model_width - 0.5 and -0.5 <= y < self.model_height - 0.5):
            return None
        col = int((x + 0.5) / (self.model_width / self.patch_cols))
        row = int((y + 0.5) / (self.model_height / self.patch_rows))
        return row * self.patch_cols + col

    def raw_patch_center(self, patch_id: int) -> tuple[float, float]:
        if type(patch_id) is not int or not 0 <= patch_id < self.patch_rows * self.patch_cols:
            raise ValueError("Patch id is outside the camera grid")
        row, col = divmod(patch_id, self.patch_cols)
        return self.model_to_raw(
            (col + 0.5) * self.model_width / self.patch_cols - 0.5,
            (row + 0.5) * self.model_height / self.patch_rows - 0.5,
        )

    def pinhole_matrix(
        self, fx: float, fy: float, cx: float, cy: float,
    ) -> tuple[tuple[float, float, float], ...]:
        """Return A*K in the raw optical frame, preserving signed axes.

        This is not a CameraIntrinsics object with positive focal lengths.
        Unprojection requires the same raw optical frame and raw calibration.
        """
        if not all(isfinite(value) for value in (fx, fy, cx, cy)) or fx <= 0 or fy <= 0:
            raise ValueError("Raw pinhole parameters must be finite with positive focal lengths")
        matrix = self.affine
        return (
            (matrix[0][0] * fx, 0.0, matrix[0][0] * cx + matrix[0][2]),
            (0.0, matrix[1][1] * fy, matrix[1][1] * cy + matrix[1][2]),
            (0.0, 0.0, 1.0),
        )
