"""The stereo head camera: keyframes of both eyes, and whether the map holds them as far apart as the lens calibration."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

STRIDE = 12  # head frames between keyframes, 0.4 s at 30 fps
EYES = ("head_left", "head_right")
MAX_EYE_DELAY_NS = 5_000_000
MIN_PAIRS = 15
# Spread of the free map's eye distance around its median, 10th to 90th percentile.
MAX_SPREAD = 0.25
MAX_TURN_DEG = 2.0


@dataclass(frozen=True)
class Keyframes:
    left: np.ndarray
    right: np.ndarray

    @property
    def names(self) -> dict[str, list[str]]:
        """A pair shares its file name, which is how the mapper knows the two pictures are one moment."""
        return {eye: [f"{eye}/{i:07d}.jpg" for i in self.left] for eye in EYES}


def nearest(times: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    after = np.searchsorted(times, wanted).clip(1, len(times) - 1)
    return np.where(wanted - times[after - 1] <= times[after] - wanted, after - 1, after)


def keyframes(left: np.ndarray, right: np.ndarray, window: tuple[int, int]) -> Keyframes:
    """Every ``STRIDE``-th left picture inside the window whose right picture was taken with it."""
    index = np.arange(STRIDE // 2, len(left), STRIDE)
    index = index[(left[index] >= window[0]) & (left[index] < window[1])]
    other = nearest(right, left[index])
    together = np.abs(right[other] - left[index]) <= MAX_EYE_DELAY_NS
    if together.sum() < MIN_PAIRS:
        raise ValueError(f"Only {int(together.sum())} head pictures have both eyes")
    return Keyframes(index[together], other[together])


def check(left: np.ndarray, right: np.ndarray, right_from_left: np.ndarray) -> dict:
    """Compare the eyes of a map that was free to place each one with the calibrated pair.

    A map that holds the pair fixed cannot fail this, so it must run on one that does not. The map
    has no unit of its own: only the distance's constancy, its direction and the turn are tested.
    """
    _, a, b = np.intersect1d(left[:, 0], right[:, 0], return_indices=True)
    if len(a) < max(MIN_PAIRS, 0.8 * max(len(left), len(right))):
        raise ValueError(f"Only {len(a)} head pictures placed both eyes")
    left, right = left[a], right[b]
    turn = Rotation.from_quat(right[:, 4:8]).inv() * Rotation.from_quat(left[:, 4:8])
    apart = Rotation.from_quat(right[:, 4:8]).inv().apply(left[:, 1:4] - right[:, 1:4])
    distance = np.linalg.norm(apart, axis=1)
    low, middle, high = np.percentile(distance, [10, 50, 90])
    expected = right_from_left[:3, 3]
    off = np.degrees((turn * Rotation.from_matrix(right_from_left[:3, :3]).inv()).magnitude())
    aim = apart @ expected / (np.maximum(distance, 1e-12) * np.linalg.norm(expected))
    report = {
        "pairs": len(a),
        "distance_p10_p90_over_median": [float(low / middle), float(high / middle)],
        "turn_error_deg_p90": float(np.percentile(off, 90)),
        "direction_error_deg_median": float(np.degrees(np.arccos(np.clip(np.median(aim), -1, 1)))),
    }
    if not low / middle >= 1 - MAX_SPREAD or not high / middle <= 1 + MAX_SPREAD:
        raise ValueError(f"The map does not hold the head's eyes at one distance: {report}")
    if not report["turn_error_deg_p90"] <= MAX_TURN_DEG or not report["direction_error_deg_median"] <= 10:
        raise ValueError(f"The map disagrees with the head's calibration: {report}")
    return report
