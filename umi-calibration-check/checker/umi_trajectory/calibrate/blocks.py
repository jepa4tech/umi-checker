"""Read off a clip of a gripper closing on its blocks what was held when, so nobody writes it down.

Each block carries a printed tag that names its width
(UMI-A4-Calibration-Cubes, AprilTag 36h11, 20 mm). Blocks without tags are told by their
order of size alone (``jaws.fit_found``).
"""

from collections import Counter
from collections.abc import Iterable

import cv2
import numpy as np

BLOCKS_MM = (10.0, 20.0, 40.0, 60.0, 80.0)
BLOCK_TAGS = dict(zip((3, 4, 5, 8, 9), BLOCKS_MM, strict=True))
MIN_SIDE = 0.015  # of the picture's width. A block in the jaws is near, one on the table is not
MIN_READS = 2
SHARE = 0.6  # of the pictures of one hold that read any block, how many must agree
MIN_PAIR = 0.3  # of the pictures looked at, how many must show both finger tags


def gripper(found: dict[tuple, int], pictures: int) -> tuple[str, str, list[int]]:
    """The hand, tag family and tags of the gripper that carries this camera, by how many pictures
    show each of ``shared.umi_calibration.FINGER_PAIRS``."""
    (best, count), (_, second) = Counter(found).most_common(2)
    if count < max(3, MIN_PAIR * pictures) or 2 * second > count:
        raise ValueError(
            "The finger tags of the gripper are not in view. Film with the camera mounted on its gripper, "
            "both tags clean and flat"
        )
    hand, family, tags = best
    return hand, family, list(tags)


class Reader:
    """Finds the block between the fingertips in a half-resolution picture."""

    def __init__(self) -> None:
        family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self._detector = cv2.aruco.ArucoDetector(family, cv2.aruco.DetectorParameters())

    def __call__(self, picture: np.ndarray, spacing: float) -> float | None:
        """Its width in mm. ``spacing`` is between the finger tags, in the same pixels."""
        boxes, found, _ = self._detector.detectMarkers(picture)
        width = picture.shape[1]
        seen = []
        for box, tag in zip(boxes, [] if found is None else found.ravel().tolist()):
            corners = box[0]
            side = float(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).mean())
            inside = abs(float(corners[:, 0].mean()) - width / 2) < spacing / 2
            if tag in BLOCK_TAGS and inside and side >= MIN_SIDE * width:
                seen.append((side, BLOCK_TAGS[tag]))
        return max(seen)[1] if seen else None


def held(
    pictures: Iterable[tuple[float, np.ndarray]],
    times: np.ndarray,
    spacing: np.ndarray,
    holds: list[tuple[float, float]],
) -> list[dict]:
    """What each hold was on, None where no tag settles it."""
    read, reads = Reader(), [Counter() for _ in holds]
    for time, picture in pictures:
        for (start, end), votes in zip(holds, reads, strict=True):
            if start <= time <= end and (width := read(picture, _middle(times, spacing, start, end))) is not None:
                votes[width] += 1
    result = []
    for (start, end), votes in zip(holds, reads, strict=True):
        width, count = votes.most_common(1)[0] if votes else (None, 0)
        inside = spacing[(times >= start) & (times <= end)]
        low, middle, high = (float(v) for v in np.nanpercentile(inside, [5, 50, 95]))
        result.append(
            {
                "start_s": start,
                "end_s": end,
                "block_mm": width if count >= MIN_READS and count >= SHARE * votes.total() else None,
                "visible": float(np.isfinite(inside).mean()),
                "spacing_px_half": {"p5": low, "p50": middle, "p95": high},
            }
        )
    return result


def _middle(times: np.ndarray, spacing: np.ndarray, start: float, end: float) -> float:
    return float(np.nanmedian(spacing[(times >= start) & (times <= end)]))
