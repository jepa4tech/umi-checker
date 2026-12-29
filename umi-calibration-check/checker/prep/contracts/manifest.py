"""Pydantic models for the Standardized Session Format manifest.

Spec: docs/specs/system-architecture/20260414-standardized-session-format.md

All file paths are relative to the standardized/ root directory.
All timestamps (ts_ns, start_ns, end_ns) are nanoseconds on the session master clock.

Target IMU column conventions for normalized sources:
  - accel_x/y/z: raw accelerometer INCLUDING gravity, in standard body frame, m/s².
  - gyro_x/y/z: angular velocity in standard body frame, rad/s.
  - quat_w/x/y/z: device-to-world rotation quaternion, scalar-first, Hamilton convention.
  - gravity_x/y/z: gravity direction in device frame, normalized (~1.0 magnitude).
  - mag_x/y/z: magnetometer, microtesla.

Adapters preserve unresolved native values rather than inventing conversions.
Consumers must inspect the IMU units and source-frame metadata before treating
acceleration/gyro columns as SI measurements in the standard body frame.

Standard body frame (right-hand rule):
  X = forward (direction of gaze for head-mounted cameras)
  Y = left
  Z = up

Resolution convention: always [width, height] in pixels.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

# ---------------------------------------------------------------------------
# Slug validation — shared pattern for open-vocabulary fields
# ---------------------------------------------------------------------------

_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _validate_slug(v: str, field_name: str) -> str:
    """Enforce lowercase_underscore naming. Prevents typos like 'Wrist-Left' or 'HEAD'."""
    if not _SLUG_RE.match(v):
        raise ValueError(
            f"{field_name} must be lowercase alphanumeric with underscores, "
            f"matching {_SLUG_RE.pattern}. Got: '{v}'"
        )
    return v


# ---------------------------------------------------------------------------
# Enums (closed sets — adding a new value requires a code change)
# ---------------------------------------------------------------------------

class Perspective(str, Enum):
    egocentric = "egocentric"
    exocentric = "exocentric"


class SyncQuality(str, Enum):
    reference = "reference"
    device_clock = "device_clock"
    good = "good"
    degraded = "degraded"
    estimated_audio_xcorr = "estimated_audio_xcorr"
    estimated_visual = "estimated_visual"
    unknown = "unknown"


class VideoCodec(str, Enum):
    """Known video codecs. Prevents normalization drift (h264 vs H.264 vs avc)."""
    h264 = "h264"
    h265 = "h265"
    av1 = "av1"

    @classmethod
    def from_probe(cls, name: object, *, source: object = None) -> VideoCodec:
        """The manifest value for a codec name a prober reported.

        libav (so ffprobe, so every adapter that probes a file) calls H.265
        ``hevc`` and H.264 sometimes ``avc``; the manifest spells them
        ``h265`` and ``h264``. Builders used to do ``VideoCodec(name)`` and
        fall back to ``h264`` on the ValueError, which recorded a codec the
        file does not have — silently, in the field delivery reads to decide
        how to handle the bitstream.

        An unknown name raises: prep cannot describe that stream, and saying
        "h264" is worse than saying nothing. ``name`` is ``None`` whenever
        ffprobe itself failed (``ffprobe_metadata`` returns ``{}``), which the
        fallback used to record as h264 on a file nothing could read — so
        ``source`` names the file, because "unsupported video codec None" with
        no path is not a diagnosis.
        """
        key = str(name or "").lower().strip()
        try:
            return _PROBED_CODEC_NAMES[key]
        except KeyError:
            where = f" for {source}" if source is not None else ""
            raise ValueError(
                f"unsupported video codec {name!r}{where} — expected one of "
                f"{sorted(_PROBED_CODEC_NAMES)}"
                + ("; ffprobe reported no codec, so the file may be unreadable"
                   if name is None else "")
            ) from None

    @property
    def ffmpeg_name(self) -> str:
        """What libav calls this codec — the spelling PrepReport and ffprobe use."""
        return "hevc" if self is VideoCodec.h265 else self.value


#: Probed name -> manifest value. Every VideoCodec member appears under its own
#: spelling, plus the aliases libav reports.
_PROBED_CODEC_NAMES: dict[str, VideoCodec] = {
    "h264": VideoCodec.h264,
    "avc": VideoCodec.h264,
    "hevc": VideoCodec.h265,
    "h265": VideoCodec.h265,
    "av1": VideoCodec.av1,
}


class AudioFormat(str, Enum):
    """Known audio formats."""
    wav = "wav"
    aac = "aac"
    flac = "flac"
    opus = "opus"


class CalibrationMethod(str, Enum):
    """Known calibration methods."""
    factory_calibration = "factory_calibration"
    stereo_calibration = "stereo_calibration"
    manual_measurement = "manual_measurement"
    estimated = "estimated"


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

class FileDescriptor(BaseModel):
    """Pointer to a file under standardized/."""
    path: str                           # relative to standardized/ root
    size_bytes: int
    sha256: str                         # hex digest
    description: str | None = None      # required for non-standard files


class SyncInfo(BaseModel):
    """Records the sync correction that the prep adapter applied.

    All ts_ns values in stream data files (parquet, audio) are ALREADY on the
    session master clock. These fields are provenance — they record what
    correction was applied, NOT a correction consumers need to re-apply.

    DO NOT re-apply offset_ns or drift_ppm to timestamps read from data files.
    """
    offset_ns: int = 0                  # correction that WAS applied to raw device timestamps
    drift_ppm: float = 0.0             # clock drift that WAS corrected, relative to master
    quality: SyncQuality = SyncQuality.unknown


class Gap(BaseModel):
    after_ns: int                       # master clock time after which the gap occurs
    duration_ns: int                    # gap length


class MasterClock(BaseModel):
    source: str                         # stream path e.g. "head/rgb"
    epoch: str                          # what ts_ns=0 means e.g. "first_frame_of_reference"
    epoch_utc: str                      # ISO 8601 UTC wall-clock of ts_ns=0
    utc_offset_ns: int | None = None    # UTC = native ts_ns + this offset; not yet applied
    utc_source: str | None = None       # provenance of that mapping, not a capture clock
    utc_precision_ns: int | None = None # resolution of the wall-time anchor


class SessionWindow(BaseModel):
    start_ns: int
    end_ns: int
    duration_ns: int
    note: str | None = None

    @model_validator(mode="after")
    def check_duration(self):
        if self.duration_ns != self.end_ns - self.start_ns:
            raise ValueError("duration_ns must equal end_ns - start_ns")
        # Arithmetic is not sanity. This check used to end above, so a window
        # of -1198 seconds satisfied the contract completely and travelled from
        # an adapter into `capture_sessions.duration_seconds` with nothing
        # objecting — surfacing three stages later as a CHECK-constraint
        # violation in the annotation worker, recorded as
        # `segment_annotation_failed`, which reads like bad footage and is not.
        # Sixteen prod sessions are in that state (measured 2026-09-24).
        #
        # A session that recorded nothing is a prep failure, not a zero-length
        # session, so zero is refused too: it is equally unusable downstream
        # and, unlike a negative, it trips no constraint — so nobody finds out.
        if self.duration_ns <= 0:
            raise ValueError(
                f"duration_ns must be positive, got {self.duration_ns} "
                f"({self.start_ns} → {self.end_ns}). A non-positive session "
                f"window means the streams did not overlap; resolve it where "
                f"the window is computed (see "
                f"prep/adapters/shared/session_window.py), never by writing it")
        return self


class AdapterInfo(BaseModel):
    name: str                           # e.g. "Rpi5FourCamAdapter"
    version: str                        # semver


# ---------------------------------------------------------------------------
# Stream types (discriminated union on "type" field)
# ---------------------------------------------------------------------------

class VideoStream(BaseModel):
    type: Literal["video"]
    start_ns: int
    end_ns: int
    frame_count: int
    fps_nominal: float
    fps_measured: float
    dropped_frames: int = 0
    gaps: list[Gap] = Field(default_factory=list)
    codec: VideoCodec                   # always known at prep time
    source_codec: VideoCodec | None = None  # what the camera recorded; None when the adapter does not record it
    resolution: tuple[int, int]         # [width, height] in pixels — always known at prep time
    sync: SyncInfo
    derived_from: list[str] | None = None  # source streams e.g. ["mono_left", "mono_right"]
    files: dict[str, FileDescriptor]    # keys: "video", "timestamps"

    @model_serializer(mode="wrap")
    def _omit_unrecorded_source_codec(self, handler):
        # Most adapters dump without exclude_none; their manifests stay byte-identical.
        data = handler(self)
        if data.get("source_codec") is None:
            data.pop("source_codec", None)
        return data


class AudioStream(BaseModel):
    type: Literal["audio"]
    start_ns: int
    end_ns: int
    format: AudioFormat
    sample_rate: int                    # Hz
    channels: int                       # 1=mono, 2=stereo
    bit_depth: int | None = None        # omit for lossy compressed
    sync: SyncInfo
    files: dict[str, FileDescriptor]    # key: "audio"


class TimeseriesStream(BaseModel):
    type: Literal["timeseries"]
    start_ns: int
    end_ns: int
    sample_count: int
    rate_hz_nominal: float | None = None  # null for mixed-rate (e.g. GoPro dual-rate IMU)
    columns: list[str]                  # parquet column names including ts_ns
    note: str | None = None             # human-readable description of mixed rates
    units: dict[str, str] | None = None # e.g. accel=m/s^2, gyro=rad/s or raw_counts
    source_frame: str | None = None     # native sensor identity, not the camera frame
    sync: SyncInfo
    files: dict[str, FileDescriptor]    # key: "data"


Stream = Annotated[
    VideoStream | AudioStream | TimeseriesStream,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------

class Position(BaseModel):
    perspective: Perspective
    location: str                       # slug: "head", "ceiling", "default"
    device_type: str                    # slug matching device_types.slug in DB
    device_serial: str | None = None
    files: dict[str, FileDescriptor] | None = None  # calibration, thumbnail, device-specific
    streams: dict[str, Stream]          # stream name → stream descriptor

    @field_validator("location")
    @classmethod
    def validate_location(cls, v: str) -> str:
        return _validate_slug(v, "location")


# ---------------------------------------------------------------------------
# Root manifest
# ---------------------------------------------------------------------------

#: Adapters that wrote trees before ``VideoStream.source_codec`` existed, on
#: rigs that only ever record one codec: GI Labs records H.265 (its reader
#: parses nothing else), and both of its older writers transcoded it to H.264.
_RECORDED_BY_RIG: dict[str, VideoCodec] = {
    "GilabsEgoV2Adapter": VideoCodec.h265,
    "GilabsEgoV2StandardizedInject": VideoCodec.h265,
}


class SessionManifest(BaseModel):
    schema_version: Literal["1.0"]
    session_id: str
    created_at: str                     # ISO 8601
    adapter: AdapterInfo
    master_clock: MasterClock
    session_window: SessionWindow
    files: dict[str, FileDescriptor] | None = None  # session-level files
    positions: dict[str, Position]      # position name → position descriptor

    @model_validator(mode="after")
    def validate_slugs(self):
        """Ensure all position and stream names are valid slugs."""
        for pos_name, pos in self.positions.items():
            _validate_slug(pos_name, "position name")
            for stream_name in pos.streams:
                _validate_slug(stream_name, "stream name")
        return self

    def recorded_codec(self, position: str, stream: str) -> VideoCodec | None:
        """What the camera recorded: the stream's ``source_codec`` when stated,
        else the one codec its rig records, else None (unknown)."""
        stated = self.positions[position].streams[stream].source_codec
        return stated or _RECORDED_BY_RIG.get(self.adapter.name)

    def all_files(self) -> list[FileDescriptor]:
        """Iterate every file descriptor in the manifest (all levels)."""
        result: list[FileDescriptor] = []
        # Session-level files
        if self.files:
            result.extend(self.files.values())
        # Position-level
        for pos in self.positions.values():
            if pos.files:
                result.extend(pos.files.values())
            # Stream-level
            for stream in pos.streams.values():
                result.extend(stream.files.values())
        return result

    def all_gcs_paths(self) -> list[str]:
        """All file paths relative to standardized/ root."""
        return [f.path for f in self.all_files()]

    def primary_video(self) -> tuple[str, str, VideoStream]:
        """Return (position_name, stream_name, stream) for the primary RGB feed.

        The master_clock.source stream is the primary visual feed.
        Falls back to the first video stream in the first position.
        """
        # master_clock.source is e.g. "head/rgb"
        parts = self.master_clock.source.split("/", 1)
        if len(parts) == 2:
            pos_name, stream_name = parts
            pos = self.positions.get(pos_name)
            if pos and stream_name in pos.streams:
                stream = pos.streams[stream_name]
                if isinstance(stream, VideoStream):
                    return pos_name, stream_name, stream

        # Fallback: first video stream in first position
        for pos_name, pos in self.positions.items():
            for stream_name, stream in pos.streams.items():
                if isinstance(stream, VideoStream):
                    return pos_name, stream_name, stream

        raise ValueError("No video stream found in manifest")
