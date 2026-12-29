"""Pydantic models for per-position calibration files.

Spec: docs/specs/system-architecture/20260414-standardized-session-format.md
Section: Calibration Schema (calibration.json)

Conventions:
  - Resolution is always [width, height] in pixels.
  - Transform "{source}_to_{target}" transforms a point FROM source frame TO target frame.
  - Translation is in meters.
  - Rotation is a 3x3 row-major orthogonal matrix.
"""
from __future__ import annotations

import hashlib
import json
from enum import Enum

from pydantic import BaseModel, model_validator

from prep.contracts.manifest import CalibrationMethod


class DistortionModel(str, Enum):
    """Distortion models supported by the standardized format.

    Each value determines BOTH the projection model AND the OpenCV codepath.
    There is no separate "projection model" field — it's implied:

      none          → pinhole projection, no distortion → no correction needed
      brown_conrady → pinhole projection + radial/tangential distortion → cv2.undistort()
      fisheye4      → equidistant (Kannala-Brandt) projection → cv2.fisheye.undistortImage()

    The prep adapter normalizes device-native models to one of these during extraction.
    """
    none = "none"
    """Pinhole projection, no distortion. 0 coefficients."""

    brown_conrady = "brown_conrady"
    """Pinhole projection + radial/tangential distortion. Use cv2.undistort().
    Valid coefficient counts: 4 (k1,k2,p1,p2), 5 (+k3), 8 (+k4,k5,k6),
    12 (+s1,s2,s3,s4), or 14 (+τx,τy)."""

    fisheye4 = "fisheye4"
    """Equidistant/Kannala-Brandt fisheye model. Use cv2.fisheye.undistortImage().
    Exactly 4 coefficients: k1, k2, k3, k4."""


# Valid coefficient counts per distortion model
_VALID_COEFF_COUNTS = {
    DistortionModel.none: {0},
    DistortionModel.brown_conrady: {4, 5, 8, 12, 14},
    DistortionModel.fisheye4: {4},
}


def _check_flat_matrix(values: list[float] | None, expected_len: int, name: str) -> None:
    if values is not None and len(values) != expected_len:
        raise ValueError(f"{name} must have {expected_len} row-major values, got {len(values)}")


def _check_rotation_matrix(values: list[list[float]], name: str) -> None:
    if len(values) != 3 or any(len(row) != 3 for row in values):
        raise ValueError(f"{name} must be a 3x3 matrix")


class Intrinsics(BaseModel):
    """Camera intrinsics + distortion.

    The distortion_model enum tells downstream consumers which OpenCV function to call.
    The prep adapter is responsible for converting device-native models (GoPro polynomial,
    DJI opencv_fisheye, etc.) into one of the supported models during extraction.
    """
    fx: float                           # focal length in pixels
    fy: float
    cx: float                           # principal point in pixels
    cy: float
    distortion_model: DistortionModel
    distortion_coeffs: list[float]      # length depends on distortion_model
    camera_matrix: list[float] | None = None
    """Optional ROS/Foxglove K matrix, row-major 3x3.

    Adapters should preserve this when the device provides a calibrated K.
    Consumers may rebuild K from fx/fy/cx/cy when it is absent.
    """

    @model_validator(mode="after")
    def check_coefficients(self):
        n = len(self.distortion_coeffs)
        valid = _VALID_COEFF_COUNTS[self.distortion_model]
        if n not in valid:
            raise ValueError(
                f"{self.distortion_model.value} requires {sorted(valid)} coefficients, got {n}"
            )
        _check_flat_matrix(self.camera_matrix, 9, "camera_matrix")
        return self


class SensorCalibration(BaseModel):
    resolution: tuple[int, int]         # [width, height] in pixels
    intrinsics: Intrinsics
    rectification_matrix: list[float] | None = None
    """Optional ROS/Foxglove R matrix, row-major 3x3."""

    projection_matrix: list[float] | None = None
    """Optional ROS/Foxglove P matrix, row-major 3x4."""

    fov_deg: float | None = None
    lens_position: int | None = None

    @model_validator(mode="after")
    def check_camera_info_matrices(self):
        _check_flat_matrix(self.rectification_matrix, 9, "rectification_matrix")
        _check_flat_matrix(self.projection_matrix, 12, "projection_matrix")
        return self


class StereoRectification(BaseModel):
    """Position-level stereo rectification metadata, when a device provides it."""

    left_rotation: list[list[float]]
    right_rotation: list[list[float]]
    baseline_m: float
    rectified_camera_matrix: list[float] | None = None

    @model_validator(mode="after")
    def check_dimensions(self):
        _check_rotation_matrix(self.left_rotation, "left_rotation")
        _check_rotation_matrix(self.right_rotation, "right_rotation")
        _check_flat_matrix(self.rectified_camera_matrix, 9, "rectified_camera_matrix")
        return self


class Transform(BaseModel):
    """Rigid transform from source frame to target frame.

    Named as "{source}_to_{target}" in the transforms dict.
    Applying this transform to a point in source frame gives the point in target frame:
        p_target = R @ p_source + t
    """
    rotation: list[list[float]]         # 3x3 rotation matrix, row-major
    translation: list[float]            # 3-element translation vector in meters
    method: CalibrationMethod
    reprojection_error_px: float | None = None

    @model_validator(mode="after")
    def check_dimensions(self):
        if len(self.rotation) != 3 or any(len(row) != 3 for row in self.rotation):
            raise ValueError("rotation must be a 3x3 matrix")
        if len(self.translation) != 3:
            raise ValueError("translation must be a 3-element vector")
        return self


class CalibrationFile(BaseModel):
    """Per-position calibration: intrinsics for each sensor + intra-position transforms.

    The sensors dict is keyed by stream name (rgb, mono_left, etc.).
    The transforms dict is keyed as "{source}_to_{target}" — the transform
    takes a point FROM source frame TO target frame.
    """
    sensors: dict[str, SensorCalibration]
    transforms: dict[str, Transform] | None = None
    stereo_rectification: StereoRectification | None = None


class ExtrinsicsGroup(BaseModel):
    """A group of positions with known rigid relationships.

    Transform direction: transforms["{target}"] transforms a point FROM the
    reference position TO {target}. E.g., if reference="head" and the dict
    has key "chest", then transforms["chest"] is head_to_chest:
        p_chest = R @ p_head + t
    """
    reference: str                      # reference position name
    type: str                           # "rigid"
    transforms: dict[str, Transform]    # {target} → transform FROM reference TO target


class ExtrinsicsFile(BaseModel):
    """Inter-position (cross-device) transforms grouped by rigid body.

    Body-worn cameras form one group, room-fixed cameras form another.
    No cross-group transforms (body-to-room is a derive-stage problem).
    """
    groups: dict[str, ExtrinsicsGroup]


def geometry_id(calibration: CalibrationFile) -> str:
    """A sha256 naming the geometry ``calibration`` projects with, and nothing else.

    Each sensor's resolution, focal lengths, principal point and distortion,
    and each transform's rotation and translation: the numbers a consumer
    projects with. The method stamp, the reprojection error and the matrices
    derived from those numbers are left out, so one calibration republished
    under different stamps keeps one id.
    """
    geometry = {
        "sensors": {name: {"resolution": list(sensor.resolution),
                           "intrinsics": sensor.intrinsics.model_dump(
                               mode="json", include={"fx", "fy", "cx", "cy", "distortion_model", "distortion_coeffs"})}
                    for name, sensor in calibration.sensors.items()},
        "transforms": {name: {"rotation": transform.rotation, "translation": transform.translation}
                       for name, transform in (calibration.transforms or {}).items()},
    }
    return hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()


def registry_calibration_id(capture_kit: str, calibration: CalibrationFile) -> str:
    """The ``camera_calibrations.calibration_id`` of a calibration a rig publishes
    in-band, with no record of its own (GI Labs): named by its geometry."""
    return f"{capture_kit}-{geometry_id(calibration)}"
