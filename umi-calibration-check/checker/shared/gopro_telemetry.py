"""GoPro non-drop timecode and the synchronized GPMF accelerometer/gyro profile."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow as pa

from shared.umi import IMU_COLUMNS, NS

# Both sensors share one 200 Hz clock, yet a HERO9 stamped the last packet of a clip 22 us apart.
# A fiftieth of a sample cannot pair the wrong readings.
MAX_STAMP_DIFFERENCE_US = 100


def start_ns(metadata: dict, rate: Fraction, utc_offset_minutes: int) -> int:
    """Resolve timecode on the camera's local calendar, including midnight rollover."""
    if not -720 <= utc_offset_minutes <= 840:
        raise ValueError("Camera UTC offset must be in minutes from -720 to 840")
    try:
        created = datetime.fromisoformat(metadata["creation_time"])
        h, m, s, f = (int(i) for i in metadata["timecode"].split(":"))
    except (KeyError, ValueError) as exc:
        raise ValueError("Need original GoPro creation_time and non-drop timecode") from exc
    nominal = round(rate)
    if created.utcoffset() != timedelta(0) or not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60 and 0 <= f < nominal):
        raise ValueError("Invalid GoPro date or timecode")
    frames = (h * 3600 + m * 60 + s) * nominal + f
    elapsed = round(frames * NS / rate)
    zone = timezone(timedelta(minutes=utc_offset_minutes))
    # HERO9 files can store local wall time marked Z. HERO13 can store real UTC.
    # Whichever interpretation we use must agree with non-drop timecode.
    for local in (created.astimezone(zone), created.replace(tzinfo=zone)):
        midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        for day in (0, -1, 1):
            candidate = int((midnight + timedelta(days=day)).timestamp()) * NS + elapsed
            if abs(candidate - round(local.timestamp() * NS)) <= 2 * NS:
                return candidate
    raise ValueError("GoPro timecode disagrees with creation time. Check the camera UTC offset")


def _vectors(group: dict, unit: str) -> np.ndarray:
    if group.get("Unit") != unit or group.get("OrientationIn") != "ZXY":
        raise ValueError(f"Expected original UMI ZXY samples in {unit}")
    scale = group["Scale"]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid GPMF scale")
    # telemetry() labels the three raw slots x/y/z. ORIN=ZXY identifies
    # their physical order. Store the sensor's X,Y,Z in the unified table.
    return np.array([[v["y"], v["z"], v["x"]] for v in group["Data"]], dtype=np.float64) / scale


def samples(packets: list[dict], origin_ns: int) -> pa.Table:
    """Preserve each STMP clock anchor and reject missing packets before interpolation."""
    anchors, blocks = [], []
    count = 0
    for packet in packets:
        if "Accelerometer" not in packet and "Gyroscope" not in packet:
            continue
        if not {"Accelerometer", "Gyroscope"} <= packet.keys():
            raise ValueError("Missing paired GPMF measurement")
        acc, gyro = packet["Accelerometer"], packet["Gyroscope"]
        n = len(acc["Data"])
        count += n
        if (
            not n
            or len(gyro["Data"]) != n
            or acc["Count"] != count
            or gyro["Count"] != count
            or abs(acc["TimestampUs"] - gyro["TimestampUs"]) > MAX_STAMP_DIFFERENCE_US
        ):
            raise ValueError("Missing or unpaired GPMF samples")
        anchors.append(acc["TimestampUs"] * 1000)
        blocks.append(np.column_stack((_vectors(acc, "m/s²"), _vectors(gyro, "rad/s"))))
    if len(blocks) < 2:
        raise ValueError("Need at least two GPMF packets of paired accelerometer and gyroscope data")
    # Like the UMI tracker, set t=0 at the first IMU sample. The last
    # packet has no successor, so use the measured cadence of earlier packets.
    offsets = np.asarray(anchors, dtype=np.int64) - anchors[0]
    lengths = np.array([len(b) for b in blocks])
    periods = np.diff(offsets) / lengths[:-1]
    if np.any((periods < NS / 220) | (periods > NS / 180)):
        raise ValueError("Discontinuous or unsupported GoPro IMU clock")
    ticks = np.concatenate(
        [
            start + np.rint(np.arange(n) * period).astype(np.int64)
            for start, n, period in zip(offsets, lengths, [*periods, offsets[-1] / (count - lengths[-1])], strict=True)
        ]
    )
    vectors = np.concatenate(blocks)
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Nonfinite GoPro IMU measurement")
    return pa.table(
        {"ts_ns": origin_ns + ticks, "gpmf_ts_ns": anchors[0] + ticks, **dict(zip(IMU_COLUMNS, vectors.T, strict=True))}
    )


def row_readout_s(path: Path) -> float | None:
    """Seconds the camera takes from the first line of a picture to the last, when the file says so."""
    from telemetry_parser import Parser  # pyright: ignore[reportAttributeAccessIssue]

    packets = Parser(str(path)).telemetry()
    # GPMF SROT, in milliseconds.
    told = packets[0].get("Default", {}).get("0x53524f54", "") if packets else ""
    try:
        readout = float(told) / 1000
    except ValueError:
        return None
    return readout if 0 < readout < 1 / 20 else None


def read_imu(path: Path, origin_ns: int) -> tuple[pa.Table, dict]:
    # Use the existing prep dependency. normalized_imu() would smooth over
    # packet gaps and return angular velocity in degrees per second.
    # The native extension re-exports Parser without type stubs.
    from telemetry_parser import Parser  # pyright: ignore[reportAttributeAccessIssue]

    refusal = "Missing GoPro GPMF track. Use the original camera MP4"
    try:
        parser = Parser(str(path))
    except OSError as exc:
        # What the reader raises for a video with no telemetry at all. Any
        # other is the disk's, and says nothing about the clip.
        if "Unsupported file format" not in str(exc):
            raise
        raise ValueError(refusal) from exc
    packets = parser.telemetry()
    if parser.camera != "GoPro" or not packets:
        raise ValueError(refusal)
    # GoPro EISE is in the clip-level metadata (not a timed sensor).
    meta = packets[0].get("Default", {})
    return samples(packets, origin_ns), {
        "model": parser.model,
        "serial": meta.get("0x4341534e"),
        "eis": meta.get("0x45495345"),
    }
