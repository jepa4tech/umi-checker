"""Checks shared by local original UMI QA and motion estimation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from prep.contracts.manifest import SessionManifest, SyncQuality, TimeseriesStream, VideoStream
from prep.contracts.validate import verify_manifest_integrity
from shared.gopro_umi import GOPRO_PROFILE, gopro_wrists, head_cameras
from shared.umi import IMU_COLUMNS, NS


@dataclass(frozen=True)
class Recording:
    video: Path
    stream: VideoStream
    frames: np.ndarray
    imu: pa.Table
    source: dict


def _times(table: pa.Table, stream: VideoStream | TimeseriesStream) -> np.ndarray:
    column = table["ts_ns"]
    times = column.to_numpy()
    count = stream.frame_count if isinstance(stream, VideoStream) else stream.sample_count
    if (
        count != len(times)
        or count < 2
        or column.null_count
        or times.dtype != np.int64
        or times[0] != stream.start_ns
        or times[-1] != stream.end_ns
        or np.any(times[1:] <= times[:-1])
    ):
        raise ValueError("Invalid GoPro sample count, bounds or timestamps")
    return times


def _read(root: Path, video: VideoStream, sensor: TimeseriesStream, source: dict) -> Recording:
    timing = pq.read_table(root / video.files["timestamps"].path)
    frames = _times(timing, video)
    if not all(np.array_equal(timing[k].to_numpy(), np.arange(len(frames))) for k in ("frame", "source_index")):
        raise ValueError("GoPro frame index mismatch")
    if not 24 <= video.fps_nominal <= 120 or not np.allclose(np.diff(frames), NS / video.fps_nominal, rtol=0.02):
        raise ValueError("GoPro camera rate or frame gap outside the supported constant-rate profile")
    imu = pq.read_table(root / sensor.files["data"].path)
    times = _times(imu, sensor)
    if (
        sensor.source_frame != "gopro_sensor_xyz"
        or sensor.units != {"accel": "m/s^2", "gyro": "rad/s"}
        or source.get("eis") != "N"
    ):
        raise ValueError("GoPro requires native XYZ in SI units and stabilization confirmed off")
    raw = imu["gpmf_ts_ns"].to_numpy()
    if (
        raw.dtype != np.int64
        or times[0] != frames[0]
        or not np.array_equal(raw - raw[0], times - times[0])
        or times[-1] <= frames[-1]
        or times[-1] - frames[-1] > NS // 5
        or np.any(np.diff(times) < NS / 220 - 1)
        or np.any(np.diff(times) > NS / 180 + 1)
    ):
        raise ValueError("GoPro IMU does not span the video at the expected cadence")
    for group in (IMU_COLUMNS[:3], IMU_COLUMNS[3:]):
        vectors = np.column_stack([imu[k].to_numpy() for k in group])
        if not np.isfinite(vectors).all() or not np.any(np.diff(vectors, axis=0)):
            raise ValueError(f"Invalid or frozen {group[0].split('_')[0]} samples")
    return Recording(root / video.files["video"].path, video, frames, imu, source)


def light_synced(views: Iterable[Recording]) -> bool:
    """Whether prep aligned these cameras by a light they all filmed, rather than by their timecodes."""
    allowed = {SyncQuality.reference, SyncQuality.estimated_visual}
    quality = [view.stream.sync.quality for view in views]
    return SyncQuality.estimated_visual in quality and allowed.issuperset(quality)


def _head(root: Path, name: str, video: object) -> VideoStream:
    if not isinstance(video, VideoStream) or video.sync.quality is not SyncQuality.estimated_visual:
        raise ValueError(f"{name}: a stereo head needs video aligned to the wrists by the flash")
    _times(pq.read_table(root / video.files["timestamps"].path), video)
    return video


def recordings(root: Path, model: SessionManifest) -> dict[str, Recording]:
    """The GoPro cameras, with every camera's timeline checked, a stereo head's included."""
    if model.adapter.name != "GoProUMIAdapter":
        raise ValueError("Expected a GoPro UMI manifest")
    gopro_wrists(set(model.positions))
    heads = head_cameras(set(model.positions))
    if any(not (root / f.path).resolve().is_relative_to(root.resolve()) for f in model.all_files()):
        raise ValueError("GoPro manifest path outside session")
    if errors := verify_manifest_integrity(model, root):
        raise ValueError(f"GoPro integrity errors: {errors}")
    if not model.files or "device" not in model.files:
        raise ValueError("Missing GoPro source metadata")
    device = json.loads((root / model.files["device"].path).read_text())
    if device["profile"] != GOPRO_PROFILE or set(device["sources"]) != set(model.positions) - set(heads):
        raise ValueError("Inconsistent GoPro profile or source set")
    result = {}
    streams = []
    for name, pos in model.positions.items():
        if name in heads:
            streams.append(_head(root, name, pos.streams.get("rgb")))
            continue
        video, sensor = pos.streams.get("rgb"), pos.streams.get("imu")
        if not isinstance(video, VideoStream) or not isinstance(sensor, TimeseriesStream):
            raise ValueError(f"{name} lacks RGB or IMU")
        result[name] = _read(root, video, sensor, device["sources"][name])
    streams += [view.stream for view in result.values()]
    window = model.session_window
    if (
        max(s.start_ns for s in streams) != window.start_ns
        or min(s.end_ns for s in streams) != window.end_ns
    ):
        raise ValueError("GoPro session window differs from the intersection")
    return result


def verify_video(recording: Recording) -> None:
    """Decode the whole remux, including reordered frames, against the actual source clock."""
    stream = recording.stream
    with av.open(str(recording.video)) as container:
        if len(container.streams) != 1 or len(container.streams.video) != 1:
            raise ValueError("Expected only one RGB track")
        video = container.streams.video[0]
        if video.codec_context.name != stream.codec.ffmpeg_name:
            raise ValueError("GoPro codec mismatch")
        video.codec_context.thread_type = "AUTO"
        for frame, stamp in zip(container.decode(video=0), recording.frames, strict=True):
            if (
                frame.is_corrupt
                or frame.pts is None
                or frame.time_base is None
                or (frame.width, frame.height) != stream.resolution
                or round(frame.pts * NS * frame.time_base.numerator / frame.time_base.denominator)
                != int(stamp) - stream.start_ns
            ):
                raise ValueError("GoPro decoded frame and recorded presentation timestamp disagree")
