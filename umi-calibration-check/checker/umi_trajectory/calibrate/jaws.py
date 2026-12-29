"""Fit the jaw curve from holds at measured gaps, with the detector the trajectory worker uses."""

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shared.gopro_umi import check_jaw_curve

MIN_HOLD_S = 1.0
ROUNDING_S = 1e-6  # 2.3 - 1.3 is less than 1 in floating point
MIN_FOUND = 5
MIN_VISIBLE = 0.8
MAX_SPREAD = 4.0  # half-resolution pixels between the 5th and 95th percentile
# Finding the holds in a clip nobody timed.
STEP_S = 0.1
EDGE_S = 0.1
SAME_LEVEL = 8.0  # half-resolution pixels between two holds of one width. 10 mm of opening is some 80
MIN_WIDTHS = 4  # closed and three blocks
MAX_BESIDE_MM = 3.0  # a fisheye bends the line between two blocks 40 mm apart by about 1 mm

_COLUMNS = ["start_s", "end_s", "gap_mm"]


@dataclass(frozen=True)
class Hold:
    """The jaws kept still at one gap, in seconds from the first frame of the clip."""

    start_s: float
    end_s: float
    gap_mm: float


def read_holds(path: Path) -> list[Hold]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header, *rows = [row for row in csv.reader(stream) if row] or [[]]
    try:
        holds = [Hold(*map(float, row)) for row in rows]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: the holds need three numbers per row") from exc
    if header != _COLUMNS or not all(math.isfinite(v) for h in holds for v in (h.start_s, h.end_s, h.gap_mm)):
        raise ValueError(f"{path}: the holds need the columns {','.join(_COLUMNS)} and finite numbers")
    return holds


def _measure(times: np.ndarray, spacing: np.ndarray, hold: Hold) -> dict:
    name = f"Hold at {hold.start_s:g} s"
    frame = float(np.median(np.diff(times)))
    if hold.start_s < times[0] or hold.end_s > times[-1] + frame + ROUNDING_S:
        raise ValueError(f"{name} is outside the clip")
    if hold.end_s - hold.start_s < MIN_HOLD_S - ROUNDING_S:
        raise ValueError(f"{name} is too short. Keep still for at least {MIN_HOLD_S:g} s")
    samples = spacing[(times >= hold.start_s) & (times < hold.end_s)]
    found = samples[np.isfinite(samples)]
    if len(found) < MIN_VISIBLE * len(samples):
        raise ValueError(f"{name}: both tags are visible in {len(found)} of {len(samples)} frames")
    if len(found) < MIN_FOUND:
        raise ValueError(f"{name}: the clip measures the tags {len(found)} times. It needs at least {MIN_FOUND}")
    low, middle, high = (float(v) for v in np.percentile(found, [5, 50, 95]))
    if high - low > MAX_SPREAD:
        raise ValueError(f"{name} is not steady. The tag spacing varies by {high - low:.1f} half-resolution pixels")
    return {
        "start_s": hold.start_s,
        "end_s": hold.end_s,
        "gap_mm": hold.gap_mm,
        "visible": len(found) / len(samples),
        "spacing_px_half": {"p5": low, "p50": middle, "p95": high},
    }


def fit(times: np.ndarray, spacing: np.ndarray, holds: list[Hold], reserve_mm: float | None = None) -> dict:
    """The curve, the holds it came from, and how well it predicts the reserved one."""
    filmed = sorted(holds, key=lambda hold: hold.start_s)
    if any(b.start_s < a.end_s for a, b in zip(filmed, filmed[1:])):
        raise ValueError("The holds overlap")
    holds = sorted(holds, key=lambda hold: hold.gap_mm)
    if len(holds) < 3:
        raise ValueError("Measure at least three gaps, one of them with the jaws closed")
    return _curve([_measure(times, spacing, hold) for hold in holds], reserve_mm)


def _curve(measured: list[dict], reserve_mm: float | None = None) -> dict:
    knots = [m["spacing_px_half"]["p50"] for m in measured]
    gaps = [m["gap_mm"] for m in measured]
    if np.any(np.diff(gaps) <= 0) or np.any(np.diff(knots) <= 0):
        raise ValueError("Expected increasing gaps and an increasing tag spacing")
    for a, b in zip(measured, measured[1:]):
        if b["spacing_px_half"]["p5"] <= a["spacing_px_half"]["p95"]:
            raise ValueError(f"The tag spacing cannot tell {a['gap_mm']:g} mm and {b['gap_mm']:g} mm apart")
    # Outside the curve a gap is blank or less certain. End it at the outer edge of the two end
    # holds, or the detector's own noise blanks half of the frames of a closed grip.
    knots[0], knots[-1] = measured[0]["spacing_px_half"]["p5"], measured[-1]["spacing_px_half"]["p95"]
    result = {"holds": measured}
    if reserve_mm is not None:
        if reserve_mm not in gaps[1:-1]:
            raise ValueError("Can only reserve a measured gap between the closed and the widest hold")
        k = gaps.index(reserve_mm)
        x = knots.pop(k)
        gaps.pop(k)
        result["reserved"] = {"gap_mm": reserve_mm, "predicted_mm": float(np.interp(x, knots, gaps))}
    curve = {"spacing_px_half": knots, "gap_mm": gaps}
    check_jaw_curve(curve)
    return {"jaw_curve": curve, **result}


def still(times: np.ndarray, spacing: np.ndarray) -> list[tuple[float, float]]:
    """The stretches in which the jaws kept still, found from the tag spacing alone."""
    frame = float(np.median(np.diff(times)))
    need, step = math.ceil(MIN_HOLD_S / frame), max(1, round(STEP_S / frame))
    edge = round(EDGE_S / frame)

    def steady(a: int, b: int) -> bool:
        found = spacing[a:b][np.isfinite(spacing[a:b])]
        if len(found) < max(MIN_FOUND, MIN_VISIBLE * (b - a)):
            return False
        low, high = np.percentile(found, [5, 95])
        return high - low <= MAX_SPREAD

    holds, start = [], 0
    while start + need + 2 * edge <= len(spacing):
        end = start + need + 2 * edge
        if not steady(start, end):
            start += step
            continue
        while end + step <= len(spacing) and steady(start, end + step):
            end += step
        # The jaws were still settling at one end and already leaving at the other.
        holds.append((float(times[start + edge]), float(times[end - 1 - edge])))
        start = end
    return holds


def _widths(held: list[dict], blocks_mm: Sequence[float]) -> list[dict]:
    """One hold for each width, the closed jaws first.

    ``block_mm`` is what the tag on the held block says, None when none could be read.
    """
    level = [h["spacing_px_half"]["p50"] for h in held]
    if not level:
        raise ValueError("The jaws never kept still with both finger tags in view")
    closed = min(level)
    chosen = {0.0: held[level.index(closed)]}
    if any(h["block_mm"] is not None for h in held):
        for h, x in zip(held, level, strict=True):
            width = h["block_mm"]
            # The jaws also wait, open, around a block about to be gripped. They cannot close past it.
            if width is None or x - closed <= SAME_LEVEL:
                continue
            if width not in chosen or x < chosen[width]["spacing_px_half"]["p50"]:
                chosen[width] = h
        return [{**chosen[w], "gap_mm": w} for w in sorted(chosen)]
    # Blocks without a tag. All of them, and the wide open jaws or not, give this many levels.
    steps: list[dict] = []
    for h in sorted(held, key=lambda h: h["spacing_px_half"]["p50"]):
        if not steps or h["spacing_px_half"]["p50"] - steps[-1]["spacing_px_half"]["p50"] > SAME_LEVEL:
            steps.append(h)
    if len(steps) not in (len(blocks_mm) + 1, len(blocks_mm) + 2):
        raise ValueError(
            f"No tag was read on any block, and the jaws were still at {len(steps)} different openings. "
            f"Expected closed and then each of {', '.join(f'{b:g}' for b in blocks_mm)} mm"
        )
    return [{**h, "gap_mm": w} for h, w in zip(steps, (0.0, *blocks_mm))]


def fit_found(held: list[dict], blocks_mm: Sequence[float]) -> dict:
    """The curve from holds nobody wrote down. Each inner one is checked against its neighbours,
    because a width read or counted wrongly still gives an increasing curve."""
    measured = _widths(held, blocks_mm)
    if len(measured) < MIN_WIDTHS:
        read = ", ".join(f"{m['gap_mm']:g}" for m in measured[1:]) or "none"
        raise ValueError(f"Only these blocks were held still long enough: {read}. Hold each one for 3 seconds")
    x, gaps = [m["spacing_px_half"]["p50"] for m in measured], [m["gap_mm"] for m in measured]
    result = _curve(measured)
    for k in range(1, len(gaps) - 1):
        predicted = float(np.interp(x[k], [x[k - 1], x[k + 1]], [gaps[k - 1], gaps[k + 1]]))
        if abs(predicted - gaps[k]) > MAX_BESIDE_MM:
            raise ValueError(
                f"The {gaps[k]:g} mm block reads as {predicted:.0f} mm between its neighbours. "
                "Check that the right block was held, straight, at each step"
            )
        measured[k]["predicted_mm"] = predicted
    return result
