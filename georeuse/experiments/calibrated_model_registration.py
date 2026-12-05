"""Diagnostic composition of sensor-array, model-sample and CV ray coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from georeuse.experiments.model_pixel_registration import CameraModelRegistration
from georeuse.geometry.projection import (
    ProjectionResult,
    backproject_pixels,
    project_world_points,
)
from georeuse.types import CameraIntrinsics, SE3Transform


def _pixels(value):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or not np.all(np.isfinite(array)):
        raise ValueError("Pixel samples must be finite with shape (N, 2)")
    return array


def _map_pixels(value, matrix):
    pixels = _pixels(value)
    return pixels @ matrix[:2, :2].T + matrix[:2, 2]


@dataclass(frozen=True)
class CalibratedModelRegistration:
    """Explicit array convention plus positive-focal corner-origin CV calibration.

    The OpenGL bridge was measured on the pinned toy renderer. OpenCV is the
    analytic composition of that bridge with the pinned sensor's row reversal.
    This class carries no frame, depth, occlusion or feature provenance claim.
    """

    samples: CameraModelRegistration
    cv_intrinsics: CameraIntrinsics
    image_convention: str

    def __post_init__(self):
        if not isinstance(self.samples, CameraModelRegistration):
            raise ValueError("Explicit model sample registration required")
        if not isinstance(self.cv_intrinsics, CameraIntrinsics):
            raise ValueError("Explicit CV calibration required")
        if self.image_convention not in ("opengl", "opencv"):
            raise ValueError("Unsupported sensor image convention")
        k = self.cv_intrinsics
        if (k.width, k.height) != (self.samples.raw_width, self.samples.raw_height):
            raise ValueError("Calibration and raw array dimensions differ")
        if not np.all(np.isfinite(k.matrix)):
            raise ValueError("Calibration must be finite")

    @property
    def cv_from_raw(self):
        height = self.samples.raw_height
        if self.image_convention == "opengl":
            return np.array([[1, 0, 0.5], [0, -1, height - 0.5], [0, 0, 1.0]])
        return np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])

    @property
    def model_from_cv(self):
        return np.asarray(self.samples.affine) @ np.linalg.inv(self.cv_from_raw)

    @property
    def model_intrinsic_matrix(self):
        """Signed matrix in the original CV optical frame, not CameraIntrinsics."""
        return self.model_from_cv @ self.cv_intrinsics.matrix

    def raw_to_cv(self, pixels):
        return _map_pixels(pixels, self.cv_from_raw)

    def cv_to_raw(self, pixels):
        return _map_pixels(pixels, np.linalg.inv(self.cv_from_raw))

    def model_to_cv(self, pixels):
        return _map_pixels(pixels, np.linalg.inv(self.model_from_cv))

    def cv_to_model(self, pixels):
        return _map_pixels(pixels, self.model_from_cv)

    def model_in_bounds(self, pixels):
        pixels = _pixels(pixels)
        return (
            (pixels[:, 0] >= -0.5)
            & (pixels[:, 0] < self.samples.model_width - 0.5)
            & (pixels[:, 1] >= -0.5)
            & (pixels[:, 1] < self.samples.model_height - 0.5)
        )

    def backproject_model(self, pixels, axial_depth_m, world_from_cv):
        if not isinstance(world_from_cv, SE3Transform):
            raise ValueError("Explicit rigid world-from-CV pose required")
        points = backproject_pixels(self.model_to_cv(pixels), axial_depth_m, self.cv_intrinsics)
        return world_from_cv.transform_points(points)

    def project_world(self, points, world_from_cv):
        if not isinstance(world_from_cv, SE3Transform):
            raise ValueError("Explicit rigid world-from-CV pose required")
        cv = project_world_points(points, world_from_cv, self.cv_intrinsics)
        pixels = np.full_like(cv.pixels, np.nan)
        in_front = cv.depth_m > 0
        pixels[in_front] = self.cv_to_model(cv.pixels[in_front])
        in_bounds = np.zeros(len(pixels), dtype=np.bool_)
        in_bounds[in_front] = self.model_in_bounds(pixels[in_front])
        return ProjectionResult(pixels, cv.depth_m, in_bounds)
