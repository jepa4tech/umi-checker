"""Fingertip pad spacing from direct observations of a gripper's own two tags."""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from shared.gopro_umi import finger_tags

from .frames import gray_frames
from .scene import WIDTH

_DICTIONARIES = {
    "tag_ids_36h11": (cv2.aruco.DICT_APRILTAG_36h11, cv2.aruco.CORNER_REFINE_APRILTAG),
    "tag_ids_4x4_50": (cv2.aruco.DICT_4X4_50, cv2.aruco.CORNER_REFINE_SUBPIX),
}


@dataclass(frozen=True)
class Strip:
    """Where one camera sees the fingertips. The origin and size are native pixels, the rest half resolution."""

    x: int
    y: int
    width: int
    height: int
    shrink: int  # from half resolution to the image searched for tags
    top: int  # tags centered above this row are on the table or a reflection
    reach: tuple[float, float] = (0, np.inf)  # tag distances the jaws can produce

    @property
    def half(self) -> tuple[int, int]:
        return self.width // 2, self.height // 2

    @property
    def filter(self) -> str:
        width, height = self.half
        return f"crop={self.width}:{self.height}:{self.x}:{self.y},scale={width}:{height}:flags=fast_bilinear"


_STRIPS = {
    (3840, 3360): Strip(x=256, y=2496, width=3328, height=768, shrink=2, top=100, reach=(300, 1200)),
    (2704, 2028): Strip(x=200, y=1336, width=2304, height=448, shrink=1, top=60),
}


SQUEEZE_MM = 2.0  # a firmer grip on nothing reads as this much less than closed, and is closed


def _apart(corners: np.ndarray) -> np.ndarray:
    """Horizontal distance between the centers of the two tags in (..., tag, corner, xy)."""
    x = corners[..., 0].mean(axis=-1)
    return x[..., 1] - x[..., 0]


def _finder(strip: Strip, key: str, ids: list[int]) -> Callable[[np.ndarray], np.ndarray | None]:
    """Reads the corners of both tags, (tag, corner, xy) in half-resolution pixels of the strip."""
    family, refinement = _DICTIONARIES[key]
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.12
    params.cornerRefinementMethod = refinement
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(family), params)
    gamma = np.rint(255 * np.sqrt(np.arange(256) / 255)).astype(np.uint8)
    contrast = cv2.createCLAHE(3, (12, 4))
    width, height = strip.half
    a, b = ids
    # A corner is counted from the middle of the first pixel, by AprilTag's own refinement from its edge.
    edge = strip.shrink / 2 if refinement == cv2.aruco.CORNER_REFINE_APRILTAG else 0
    first = np.float32((strip.shrink - 1) / 2 - edge)

    def variants(frame):
        gray = cv2.resize(frame, (width // strip.shrink, height // strip.shrink), interpolation=cv2.INTER_AREA)
        yield gray
        yield cv2.LUT(gray, gamma)
        yield contrast.apply(gray)
        yield cv2.GaussianBlur(gray, (5, 5), 1.1)

    def find(frame):
        for image in variants(frame):
            boxes, found, _ = detector.detectMarkers(image)
            if found is None:
                continue
            tags = found.ravel().tolist()
            if tags.count(a) != 1 or tags.count(b) != 1:
                continue
            corners = np.stack([boxes[tags.index(tag)][0] for tag in (a, b)]) * strip.shrink
            (x, y), (u, v) = corners.mean(axis=1)
            near, far = strip.reach
            if near < u - x < far and min(y, v) > strip.top and abs(y - v) < 50 and abs((x + u) / 2 - width / 2) < 100:
                return corners + first
        return None

    return find


def _spacing(strip: Strip, key: str, ids: list[int]) -> Callable[[np.ndarray], float]:
    find = _finder(strip, key, ids)

    def spacing(frame):
        corners = find(frame)
        return np.nan if corners is None else float(_apart(corners))

    return spacing


def tag_corners(video: Path, resolution: tuple[int, int], count: int, key: str, ids: list[int]) -> np.ndarray:
    """Both tags' corners per frame, (frame, tag, corner, xy) in half-resolution pixels of the strip."""
    strip = _STRIPS[resolution]
    find = _finder(strip, key, ids)
    result = np.full((count, 2, 4, 2), np.nan, np.float32)
    for i, frame in enumerate(gray_frames(video, strip.filter, *strip.half, count)):
        if (corners := find(frame)) is not None:
            result[i] = corners
    return result


def spacings(video: Path, resolution: tuple[int, int], count: int, key: str, ids: list[int]) -> np.ndarray:
    """Tag-center distance per frame in half-resolution pixels, the unit of a measured jaw curve."""
    return _apart(tag_corners(video, resolution, count, key, ids)).astype(float)


def sampled_spacings(
    video: Path, resolution: tuple[int, int], count: int, every: int, pairs: list[tuple[str, list[int]]]
) -> np.ndarray:
    """:func:`spacings` of each pair, on every ``every``-th frame only."""
    strip = _STRIPS[resolution]
    measures = [_spacing(strip, key, ids) for key, ids in pairs]
    chosen = rf"select=not(mod(n\,{every})),{strip.filter}"
    frames = gray_frames(video, chosen, *strip.half, math.ceil(count / every))
    return np.asarray([[measure(frame) for measure in measures] for frame in frames]).T


def half_pictures(video: Path, resolution: tuple[int, int], count: int, every: int) -> Iterator[np.ndarray]:
    """Every ``every``-th whole frame, in the half-resolution pixels a spacing is measured in."""
    width, height = (side // 2 for side in resolution)
    chosen = rf"select=not(mod(n\,{every})),scale={width}:{height}:flags=area"
    return gray_frames(video, chosen, width, height, math.ceil(count / every))


def on_curve(spacing: np.ndarray, curve: dict) -> np.ndarray:
    """The jaw gap in millimetres, NaN outside the measured curve, but up to 2 mm tighter than closed is closed."""
    knots, gap = np.array(curve["spacing_px_half"], float), np.array(curve["gap_mm"], float)
    result = np.interp(spacing, knots, gap, left=np.nan, right=np.nan)
    below = (knots[0] - spacing) * (gap[1] - gap[0]) / (knots[1] - knots[0])
    result[(below > 0) & (below <= SQUEEZE_MM)] = gap[0]
    return result


@dataclass(frozen=True)
class Fingers:
    """What a wrist's pictures say about its own two fingers, one entry per picture."""

    gaps_mm: np.ndarray  # NaN outside the measured curve
    past_curve: np.ndarray  # both tags are there, further apart than the widest gap of the curve
    widest_mm: float  # where the curve ends
    corners: np.ndarray  # (frame, tag, corner, xy) in the pixels of the wrist's lens


def fingers(wrist) -> Fingers:
    view = wrist.recording
    profile = view.source.get("calibration", {})
    count = len(wrist.times)
    if view.stream.resolution not in _STRIPS or profile.get("pad_state") != "taped" or "jaw_curve" not in profile:
        return Fingers(np.full(count, np.nan), np.zeros(count, bool), np.nan, np.full((count, 2, 4, 2), np.nan))
    corners = tag_corners(view.video, view.stream.resolution, count, *finger_tags(profile))
    curve = profile["jaw_curve"]
    spacing = _apart(corners).astype(float)
    strip = _STRIPS[view.stream.resolution]
    native = (corners + 0.5) * 2 + (strip.x, strip.y)
    return Fingers(
        on_curve(spacing, curve),
        spacing > curve["spacing_px_half"][-1],
        float(curve["gap_mm"][-1]),
        native * WIDTH / view.stream.resolution[0] - 0.5,
    )


def gaps(wrist) -> np.ndarray:
    return fingers(wrist).gaps_mm
