"""Measure one GoPro from an original clip: its lens from a board, a jaw curve from holds or blocks."""

from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np

from shared.gopro_telemetry import read_imu
from shared.hashing import sha256_file
from shared.umi_calibration import FINGER_PAIRS

from ..io import check_mode
from ..reconstruction.jaws import half_pictures, sampled_spacings, spacings
from . import blocks, jaws, lens

LOOK_EVERY = 60  # frames, about one a second, to find which gripper it is
READ_EVERY = 20  # three a second, to read the blocks. The key pictures of a HERO13 are a second apart

# The board we print: 14 x 9 squares of 20 mm. Only its proportions enter the lens.
STATION_BOARD = lens.Board((14, 9), 20.0, 15.0, "DICT_5X5_100")


def camera(video: Path) -> dict:
    """The camera that filmed this clip. A stabilized picture has no fixed lens."""
    _, meta = read_imu(video, 0)
    if not meta["serial"]:
        raise ValueError("Missing camera serial. Use the original camera MP4")
    if meta["eis"] != "N":
        raise ValueError("Turn stabilization off and film again")
    return {"serial": meta["serial"], "model": meta["model"]}


def _times(video: Path) -> tuple[np.ndarray, tuple[int, int], float]:
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        ticks = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
        if len(ticks) < 2 or stream.average_rate is None or stream.time_base is None:
            raise ValueError("Expected a video with a frame rate")
        times = (np.array(ticks) - ticks[0]) * float(stream.time_base)
        return times, (stream.codec_context.width, stream.codec_context.height), float(stream.average_rate)


def _keyframes(video: Path, start: float = 0.0, end: float = float("inf")) -> Iterator[tuple[float, np.ndarray]]:
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"
        first = None
        for frame in container.decode(stream):
            first = frame.time if first is None else first
            if frame.time - first > end:
                return
            if frame.time - first >= start:
                yield frame.time - first, frame.to_ndarray(format="gray")


def _open(video: Path) -> tuple[dict, np.ndarray, tuple[int, int], float]:
    identity = camera(video)
    times, size, fps = _times(video)
    check_mode(identity["model"], size, times)
    return identity, times, size, fps


def measure_lens(
    video: Path, board: lens.Board = STATION_BOARD, start_s: float = 0.0, end_s: float = float("inf")
) -> dict:
    identity, _, size, fps = _open(video)
    result = lens.fit(list(lens.detect(_keyframes(video, start_s, end_s), board)), board, size)
    fx, fy, cx, cy, *distortion = result.lens.tolist()
    return {
        "model": "opencv_fisheye",
        "image_size_px": list(size),
        "fps": fps,
        "image_orientation": "native encoded pixels; disable decoder autorotation",
        "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
        "distortion_coefficients": distortion,
        "distortion_order": ["k1", "k2", "k3", "k4"],
        "camera_serial": identity["serial"],
        "camera_model": identity["model"],
        "board": {
            "squares": list(board.squares),
            "square_mm": board.square_mm,
            "marker_mm": board.marker_mm,
            "dictionary": board.dictionary,
            "legacy_pattern": board.legacy,
        },
        "source_video_sha256": sha256_file(video),
        "fit_views": result.views,
        "held_out": result.held_out,
    }


def measure_jaws(video: Path, key: str, tags: list[int], holds: Path, reserve_mm: float | None = None) -> dict:
    """The jaw curve from holds somebody wrote down."""
    identity, times, size, _ = _open(video)
    spacing = spacings(video, size, len(times), key, tags)
    return _jaw_record(video, identity, key, tags, jaws.fit(times, spacing, jaws.read_holds(holds), reserve_mm))


def measure_blocks(video: Path) -> dict:
    """The jaw curve from a clip of the standard blocks, with the gripper, the holds and the widths read off it."""
    identity, times, size, _ = _open(video)
    looks = sampled_spacings(video, size, len(times), LOOK_EVERY, [(key, list(tags)) for _, key, tags in FINGER_PAIRS])
    seen = np.isfinite(looks).sum(axis=1).tolist()
    hand, key, tags = blocks.gripper(dict(zip(FINGER_PAIRS, seen, strict=True)), looks.shape[1])
    spacing = spacings(video, size, len(times), key, tags)
    pictures = zip(times[::READ_EVERY], half_pictures(video, size, len(times), READ_EVERY), strict=True)
    held = blocks.held(pictures, times, spacing, jaws.still(times, spacing))
    return {**_jaw_record(video, identity, key, tags, jaws.fit_found(held, blocks.BLOCKS_MM)), "hand": hand}


def _jaw_record(video: Path, identity: dict, key: str, tags: list[int], result: dict) -> dict:
    return {
        "camera_serial": identity["serial"],
        "camera_model": identity["model"],
        "pad_state": "taped",
        key: tags,
        **result,
        "source_video_sha256": sha256_file(video),
    }
