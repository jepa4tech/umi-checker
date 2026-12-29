"""Load paired GoPro prep products, preserving recorded positions and the timecode clock."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from prep.contracts import CalibrationFile, DistortionModel, SessionManifest, TimeseriesStream, VideoStream
from prep.contracts.gopro_umi import Recording, recordings, verify_video
from shared.gopro_umi import STEREO_HEAD, check_calibration, gopro_wrists, head_cameras
from shared.umi import NS

from .reconstruction.calibration import DT

# Stanford UMI's 4:3 Max Lens calibration at 640x480, scaled to the benchmark keyframes.
# This lens must be explicitly selected on a local public-data replay. It is never a fallback.
_STANFORD = (
    188.60460651000002 * 1.5,
    188.60460651000002 * 1.5,
    480.0,
    360.0,
    -0.017458392874590136,
    -0.028082549474531236,
    0.01283269195493874,
    -0.004519804281212253,
)


# The one tall mode per camera whose lens and fingertip strip are known.
MODES = {"HERO13 Black": (3840, 3360), "HERO11 Black": (3840, 3360), "HERO9 Black": (2704, 2028)}


def check_mode(model: str, size: tuple[int, int], times: np.ndarray) -> None:
    """Refuse a recording the reconstruction cannot take. Times are in seconds from the first frame."""
    if model not in MODES:
        raise ValueError(f"No supported recording mode for {model}. Use one of {', '.join(MODES)} at 59.94 fps")
    if size != MODES[model] or not _steady(times):
        width, height = MODES[model]
        raise ValueError(f"Record the {model} at {width}x{height} and 59.94 fps")


def _steady(times: np.ndarray) -> bool:
    return np.allclose(times, np.arange(len(times)) * DT, rtol=0, atol=2e-6)


@dataclass(frozen=True)
class Wrist:
    position: str
    recording: Recording
    lens: tuple[float, ...]
    times: np.ndarray
    imu: np.ndarray


@dataclass(frozen=True)
class Eye:
    position: str
    video: Path
    size: tuple[int, int]
    frames: np.ndarray  # when each picture was taken, on the session's clock
    lens: tuple[float, ...]


@dataclass(frozen=True)
class StereoHead:
    left: Eye
    right: Eye
    right_from_left: np.ndarray
    imu: np.ndarray  # seconds from the first wrist frame, rad/s, m/s^2


def sources(model: SessionManifest) -> tuple[str, str]:
    if model.adapter.name != "GoProUMIAdapter":
        raise ValueError("Two-wrist reconstruction requires GoPro UMI prep")
    wrists = gopro_wrists(set(model.positions))
    if len(wrists) != 2:
        raise ValueError("Two wrist cameras required")
    seen = set()
    for f in model.all_files():
        path = PurePosixPath(f.path)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or str(path) != f.path
            or "\\" in f.path
            or f.path in seen
            or f.path == "manifest.json"
            or f.size_bytes <= 0
        ):
            raise ValueError("Invalid or repeated standardized file path")
        seen.add(f.path)
    return wrists[0], wrists[1]


def motion_samples(imu: pa.Table, origin_ns: int) -> np.ndarray:
    # Subtract epoch nanoseconds BEFORE conversion to floating point. The solver's
    # camera-to-IMU model takes the original GoPro ZXY order and gyro first.
    ticks = imu["ts_ns"].to_numpy() - origin_ns
    return np.column_stack(
        [ticks * 1e-9] + [imu[f"{sensor}_{axis}"].to_numpy() for sensor in ("gyro", "accel") for axis in "zxy"]
    )


def pair_offset(first_ns: int, second_ns: int) -> float:
    """At first-camera time t the second camera reads t + offset."""
    return (int(first_ns) - int(second_ns)) / NS


def _lens(root: Path, model: SessionManifest, name: str, view: Recording, stanford: bool) -> tuple[float, ...]:
    files = model.positions[name].files or {}
    size = view.stream.resolution
    if stanford:
        if size != (2704, 2028) or view.source["model"] != "HERO9 Black" or files:
            raise ValueError("Stanford Max Lens replay needs the unprofiled 4:3 HERO9 sources")
        return _STANFORD
    if size != MODES.get(view.source["model"]) or "calibration" not in files:
        raise ValueError("Need a native calibrated GoPro wrist at the supported resolution")
    camera = CalibrationFile.model_validate_json((root / files["calibration"].path).read_bytes()).sensors["rgb"]
    k = camera.intrinsics
    if (
        camera.resolution != size
        or k.distortion_model != DistortionModel.fisheye4
        or not 0 < k.cx < size[0]
        or not 0 < k.cy < size[1]
        or min(k.fx, k.fy) <= 0
    ):
        raise ValueError("Wrong fisheye calibration for wrist")
    # Preserve the native aspect ratio and pixel-center convention.
    factor = 960 / size[0]
    lens = (
        k.fx * factor,
        k.fy * factor,
        (k.cx + 0.5) * factor - 0.5,
        (k.cy + 0.5) * factor - 0.5,
        *k.distortion_coeffs,
    )
    if not np.isfinite(lens).all():
        raise ValueError("Nonfinite lens calibration")
    return lens


def read_pair(root: Path, model: SessionManifest, *, stanford: bool) -> tuple[Wrist, Wrist]:
    names = sources(model)
    views = recordings(root, model)
    result = []
    profiles, devices, lenses = {}, {}, {}
    for name in names:
        view = views[name]
        serial = view.source["serial"]
        if not serial or serial in devices.values() or model.positions[name].device_serial != serial:
            raise ValueError("Expected two distinct matching camera serials")
        devices[name] = serial
        if "calibration" in view.source:
            profiles[name] = view.source["calibration"]
            if profiles[name]["intrinsics_sha256"] != view.source.get("intrinsics_sha256"):
                raise ValueError("Calibration differs from the assigned source")
        lenses[name] = _lens(root, model, name, view, stanford)
        times = (view.frames - view.stream.start_ns) / NS
        if not _steady(times):
            raise ValueError("Expected 60000/1001 Hz presentation times")
        result.append(Wrist(name, view, lenses[name], times, motion_samples(view.imu, view.stream.start_ns)))
    if result[0].recording.stream.resolution != result[1].recording.stream.resolution:
        raise ValueError("Mismatched wrist camera profiles")
    if profiles:
        check_calibration(profiles, devices, lenses)
    if result[0].recording.stream.files["video"].sha256 == result[1].recording.stream.files["video"].sha256:
        raise ValueError("Cannot reconstruct two wrists from the same video")
    for wrist in result:
        verify_video(wrist.recording)
    return result[0], result[1]


# The Marble's IMU counts. The gyro's was measured against the head's turns in a real map (within 3%), and
# every take checks both again: the gyro against its pictures, the accelerometer against gravity.
_IMU_UNIT = 1e-6


def _eye(root: Path, model: SessionManifest, name: str, calibration: CalibrationFile) -> Eye:
    stream = model.positions[name].streams["rgb"]
    camera = calibration.sensors[name]
    if not isinstance(stream, VideoStream) or camera.intrinsics.distortion_model != DistortionModel.fisheye4:
        raise ValueError(f"{name}: expected video from a fisheye camera")
    x, y = (video / solved for video, solved in zip(stream.resolution, camera.resolution, strict=True))
    if abs(x / y - 1) > 1e-3:
        raise ValueError(f"{name}: calibrated at another shape of picture")
    k = camera.intrinsics
    lens = (k.fx * x, k.fy * y, (k.cx + 0.5) * x - 0.5, (k.cy + 0.5) * y - 0.5, *k.distortion_coeffs)
    if not np.isfinite(lens).all() or min(lens[:2]) <= 0:
        raise ValueError(f"{name}: invalid lens calibration")
    frames = pq.read_table(root / stream.files["timestamps"].path)["ts_ns"].to_numpy()
    return Eye(name, root / stream.files["video"].path, stream.resolution, frames, lens)


def _head_imu(root: Path, model: SessionManifest, origin_ns: int) -> np.ndarray:
    """A Marble records counts beside its left eye, a GI Labs headset SI units beside its right one."""
    for name, suffix, unit in (("raw_imu", "_raw", _IMU_UNIT), ("imu", "", 1.0)):
        for position in STEREO_HEAD[:2]:
            stream = model.positions[position].streams.get(name)
            if isinstance(stream, TimeseriesStream):
                table = pq.read_table(root / stream.files["data"].path)
                values = [table[f"{s}_{axis}{suffix}"].to_numpy() * unit for s in ("gyro", "accel") for axis in "xyz"]
                samples = np.column_stack([(table["ts_ns"].to_numpy() - origin_ns) / NS, *values])
                samples = samples[np.isfinite(samples).all(axis=1)]
                # The headset writes its samples in batches, which prep keeps as they came: they can repeat or
                # arrive out of order. Of a repeated time the first is kept, as slam_3d's imu_stream does. What
                # this leaves out shows as a gap, which the head's motion fit refuses when it is long.
                return samples[np.unique(samples[:, 0], return_index=True)[1]]
    raise ValueError("The head recorded no IMU")


def read_head(root: Path, model: SessionManifest, origin_ns: int) -> StereoHead | None:
    """The stereo head's front pair, or None when the recording carries no calibration that places both eyes.

    Call after ``read_pair``, which checks every file and the head's timeline.
    """
    left, right = STEREO_HEAD[:2]
    if not {left, right} <= set(head_cameras(set(model.positions))):
        return None
    file = (model.positions[left].files or {}).get("calibration")
    if file is None:
        return None
    calibration = CalibrationFile.model_validate_json((root / file.path).read_bytes())
    placed = (calibration.transforms or {}).get(f"{left}_to_{right}")
    if placed is None or not {left, right} <= calibration.sensors.keys():
        return None
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = placed.rotation, placed.translation
    if not 0.02 <= np.linalg.norm(pose[:3, 3]) <= 0.2:
        raise ValueError("The head's eyes are calibrated at an impossible distance")
    imu = _head_imu(root, model, origin_ns)
    return StereoHead(_eye(root, model, left, calibration), _eye(root, model, right, calibration), pose, imu)
