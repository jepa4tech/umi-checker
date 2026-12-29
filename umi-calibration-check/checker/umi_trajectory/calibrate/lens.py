"""Fit one camera's fisheye lens from a ChArUco board clip and score it on views left out of the fit."""

from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from itertools import batched

import cv2
import numpy as np
from scipy.optimize import OptimizeResult, least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

MIN_CORNERS = 20
MIN_VIEWS = 30
MAX_VIEWS = 80
FAR_VIEWS = 5  # kept for each part of the picture
MIN_HELD_OUT = 8
MAX_HELD_OUT_PX = 0.5
GUARD_S = 1.0
_CYCLE, _HELD = 20, 4  # the last 4 of every 20 consecutive views are held out
MIN_SIDE_DEG = 20
MIN_REACH_DEG = 55
MIN_VIEW_DEG = 80  # the HERO9 lens sees 155 degrees across
# Pixels the picture radius may move per pixel of corner error. Carrying a board around gives 0.3 to 0.5, the
# 23 December clips of a board on a desk 0.7 to 2, and a board that only trembles by 2 degrees 8.
MAX_DOUBT = 2.0


@dataclass(frozen=True)
class Board:
    """A printed ChArUco board. The lens needs its proportions. The sizes are kept as the record of the print."""

    squares: tuple[int, int]
    square_mm: float
    marker_mm: float
    dictionary: str
    legacy: bool = False

    def __post_init__(self) -> None:
        columns, rows = self.squares
        if min(columns, rows) < 3 or (columns - 1) * (rows - 1) < MIN_CORNERS:
            raise ValueError(f"The board needs at least 3 squares each way and {MIN_CORNERS} inner corners")
        if not 0 < self.marker_mm < self.square_mm < np.inf:
            raise ValueError("The marker must be larger than zero and smaller than its square")

    @cached_property
    def pattern(self) -> cv2.aruco.CharucoBoard:
        family = getattr(cv2.aruco, self.dictionary, None)
        if not self.dictionary.startswith("DICT_") or family is None:
            raise ValueError(f"Unknown ArUco dictionary {self.dictionary}")
        family = cv2.aruco.getPredefinedDictionary(family)
        needed = self.squares[0] * self.squares[1] // 2
        if needed > len(family.bytesList):
            raise ValueError(f"{self.dictionary} is too small for a board with {needed} markers")
        board = cv2.aruco.CharucoBoard(self.squares, 1.0, self.marker_mm / self.square_mm, family)
        board.setLegacyPattern(self.legacy)
        return board

    @cached_property
    def corners(self) -> np.ndarray:
        """Inner corners on the board plane, in squares."""
        return np.array(self.pattern.getChessboardCorners(), dtype=float).reshape(-1, 3)


@dataclass(frozen=True, eq=False)
class View:
    time: float
    pixels: np.ndarray
    ids: np.ndarray


@dataclass(frozen=True, eq=False)
class Fit:
    lens: np.ndarray  # fx, fy, cx, cy, k1..k4
    views: int
    held_out: dict


def detect(images: Iterable[tuple[float, np.ndarray]], board: Board) -> Iterator[View]:
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMax = 53
    options = cv2.aruco.CharucoParameters()
    options.minMarkers = 2
    pattern = board.pattern

    def view(item):
        time, image = item
        pixels, ids, _, _ = cv2.aruco.CharucoDetector(pattern, options, params).detectBoard(image)
        if ids is not None and len(ids) >= MIN_CORNERS:
            return View(time, pixels.reshape(-1, 2).astype(float), ids.ravel())

    with ThreadPoolExecutor(4) as pool:
        for batch in batched(images, 8):
            yield from filter(None, pool.map(view, batch))


def radius(lens: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Image radius in horizontal pixels of a ray at this angle from the optical axis."""
    return lens[0] * angle * (1 + sum(k * angle ** (2 * i) for i, k in enumerate(lens[4:], start=1)))


def _reach(lens: np.ndarray) -> float:
    """Angle at which the radius stops growing. Past it, one radius stands for two directions."""
    slope = [(2 * i + 1) * k for i, k in enumerate(np.r_[1, lens[4:]])]  # in powers of the squared angle
    turns = np.roots(slope[::-1])
    turns = turns.real[(np.abs(turns.imag) < 1e-9) & (turns.real > 0)]
    return min(np.pi, np.sqrt(turns.min())) if len(turns) else np.pi


def _image(lens: np.ndarray, points: np.ndarray) -> np.ndarray:
    side = np.hypot(points[:, 0], points[:, 1]) + 1e-12
    scale = radius(lens, np.arctan2(side, points[:, 2])) / lens[0] / side
    return lens[2:4] + lens[:2] * points[:, :2] * scale[:, None]


def project(lens: np.ndarray, pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    return _image(lens, Rotation.from_rotvec(pose[:3]).apply(points) + pose[3:])


def rays(lens: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Unit directions seen at these pixels."""
    direction = (pixels - lens[2:4]) / lens[:2]
    distance = np.hypot(*direction.T) + 1e-12
    low, high = np.zeros(len(distance)), np.full(len(distance), _reach(lens))
    for _ in range(45):
        angle = (low + high) / 2
        short = radius(lens, angle) < lens[0] * distance
        low, high = np.where(short, angle, low), np.where(short, high, angle)
    angle = (low + high) / 2
    return np.c_[direction / distance[:, None] * np.sin(angle)[:, None], np.cos(angle)]


def _plane(points: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Linear equations of the homography from the board plane to these directions."""
    x, y, z = directions.T
    flat = np.c_[points[:, :2], np.ones(len(points))]
    none = np.zeros_like(flat)
    return np.r_[np.c_[none, -z[:, None] * flat, y[:, None] * flat], np.c_[z[:, None] * flat, none, -x[:, None] * flat]]


def _pose(lens: np.ndarray, pixels: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Board pose for a known lens: a plane-to-ray homography, then the reprojection error."""
    directions = rays(lens, pixels)
    flat = np.c_[points[:, :2], np.ones(len(points))]
    h = np.linalg.svd(_plane(points, directions))[2][-1].reshape(3, 3)
    h /= np.linalg.norm(h[:, :2], axis=0).mean()
    if np.sum((flat @ h.T) * directions) < 0:
        h = -h
    u, _, v = np.linalg.svd(np.c_[h[:, :2], np.cross(h[:, 0], h[:, 1])])
    start = np.r_[Rotation.from_matrix(u @ v).as_rotvec(), h[:, 2]]
    return least_squares(lambda p: (project(lens, p, points) - pixels).ravel(), start, loss="soft_l1").x


def split(views: list[View]) -> tuple[list[View], list[View]]:
    """Hold out whole stretches of time. A view next to one is in neither set, as it shows nearly the same picture."""
    held = [v for i, v in enumerate(views) if i % _CYCLE >= _CYCLE - _HELD]
    times = np.array([v.time for v in held])
    fitted = [v for v in views if not len(times) or np.abs(times - v.time).min() >= GUARD_S]
    if len(fitted) < MIN_VIEWS or len(held) < MIN_HELD_OUT:
        raise ValueError(f"Too few views of the board: {len(fitted)} to fit and {len(held)} to check")
    return fitted, held


def _coverage(views: list[View], lens: np.ndarray) -> dict[str, np.ndarray]:
    """Corners each view shows far out on every side and near the edge.

    A fisheye picture is a circle, so ask for angles from the axis rather than for regions of the frame.
    """
    index = np.repeat(np.arange(len(views)), [len(v.ids) for v in views])
    seen = rays(lens, np.concatenate([v.pixels for v in views]))
    angle = np.degrees(np.arccos(seen[:, 2]))
    side = np.where(
        np.abs(seen[:, 0]) > np.abs(seen[:, 1]),
        np.where(seen[:, 0] < 0, "left", "right"),
        np.where(seen[:, 1] < 0, "top", "bottom"),
    )
    parts = {s: (side == s) & (angle >= MIN_SIDE_DEG) for s in ("left", "right", "top", "bottom")}
    parts["edge"] = angle >= MIN_REACH_DEG
    return {part: np.bincount(index[inside], minlength=len(views)) for part, inside in parts.items()}


def _missing(views: list[View], lens: np.ndarray) -> list[str]:
    return [part for part, corners in _coverage(views, lens).items() if corners.sum() < MIN_CORNERS]


def _check_coverage(views: list[View], lens: np.ndarray) -> None:
    missing = _missing(views, lens)
    if sides := [part for part in missing if part != "edge"]:
        raise ValueError(f"The board does not cover the picture. Show it further to the {' and '.join(sides)}")
    if missing:
        raise ValueError("The board does not cover the edge of the picture. Bring it closer to the edge")


def _sample(views: list[View], lens: np.ndarray) -> list[View]:
    """The views reaching furthest into each part of the picture, as many as it takes, then an even spread.

    That is MAX_VIEWS, or a few more when nearly every view reaches its part with a single corner.
    """
    if len(views) <= MAX_VIEWS:
        return views
    chosen = set()
    for corners in _coverage(views, lens).values():
        order = np.argsort(-corners, kind="stable")
        enough = int(np.searchsorted(np.cumsum(corners[order]), MIN_CORNERS)) + 1
        chosen.update(i for i in order[: max(FAR_VIEWS, enough)].tolist() if corners[i])
    chosen.update(np.linspace(0, len(views) - 1, max(0, MAX_VIEWS - len(chosen))).astype(int).tolist())
    return [views[i] for i in sorted(chosen)]


def _guess(views: list[View], corners: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The undistorted equidistant lens that best explains a few views."""
    sample = views[:: max(1, len(views) // 6)]
    best = np.inf, np.empty(0)
    for focal in size[0] * np.geomspace(0.18, 0.7, 16):
        lens = np.array([focal, focal, size[0] / 2, size[1] / 2, 0, 0, 0, 0])
        error = np.median(np.concatenate([_errors(lens, v, corners) for v in sample]))
        best = min(best, (error, lens), key=lambda item: item[0])
    return best[1]


def _placing(points: np.ndarray) -> np.ndarray:
    """Every second corner as on a checkerboard, so that both halves spread over the board whatever its shape."""
    return np.rint(points[:, 0] + points[:, 1]).astype(int) % 2 == 0


def _usable(view: View, corners: np.ndarray) -> bool:
    """Either half of the corners fixes where the board is, so one can place it and the other can check it."""
    points = corners[view.ids]
    half = _placing(points)
    return all(
        len(p) and np.linalg.matrix_rank(_plane(p, np.c_[p[:, :2], np.ones(len(p))])) == 8
        for p in (points[half], points[~half])
    )


def _errors(lens: np.ndarray, view: View, corners: np.ndarray) -> np.ndarray:
    """Place the board with half of the corners and predict the other half."""
    points = corners[view.ids]
    half = _placing(points)
    pose = _pose(lens, view.pixels[half], points[half])
    return np.hypot(*(project(lens, pose, points[~half]) - view.pixels[~half]).T)


def _check_tilt(lens: np.ndarray, jacobian: np.ndarray) -> None:
    """Refuse views that several lenses explain equally well, whatever the error they leave.

    Face on, a longer lens and a nearer board give the same picture. The same views then agree on a
    wrong lens, and so do the held-out ones. The fit's own derivatives show how far it could move.
    """
    angle = np.radians(np.arange(5, MIN_REACH_DEG + 1, 5))
    moved = np.zeros((len(angle), jacobian.shape[1]))
    moved[:, 0] = radius(lens, angle) / lens[0]
    moved[:, 4:8] = lens[0] * angle[:, None] ** (2 * np.arange(1, 5) + 1)
    size = np.linalg.norm(jacobian, axis=0)
    if size.all():
        factor = np.linalg.qr(jacobian / size, mode="r")
        doubt = np.linalg.norm(np.linalg.lstsq(factor.T, (moved / size).T, rcond=0)[0], axis=0).max()
        if doubt <= MAX_DOUBT:
            return
    raise ValueError("The views do not fix the lens. Tilt the board further in every direction")


def _bundle(views: list[View], corners: np.ndarray, lens: np.ndarray) -> tuple[OptimizeResult, list[View]]:
    """The fit, whose first 8 values are the lens, and the views it rests on."""
    poses = [_pose(lens, v.pixels, corners[v.ids]) for v in views]
    while True:
        index = np.repeat(np.arange(len(views)), [len(v.ids) for v in views])
        points, pixels = corners[np.concatenate([v.ids for v in views])], np.concatenate([v.pixels for v in views])
        pattern = lil_matrix((2 * len(index), 8 + 6 * len(views)), dtype=int)
        pattern[:, :8] = 1
        for i in range(6):
            pattern[np.arange(2 * len(index)), 8 + 6 * np.repeat(index, 2) + i] = 1

        def residual(x, index=index, points=points, pixels=pixels):
            pose = x[8:].reshape(-1, 6)[index]
            return _image(x[:8], Rotation.from_rotvec(pose[:, :3]).apply(points) + pose[:, 3:]) - pixels

        found = least_squares(
            lambda x, residual=residual: residual(x).ravel(),
            np.r_[lens, np.concatenate(poses)],
            jac_sparsity=pattern,
            loss="soft_l1",
            x_scale="jac",
            # The default inner tolerance is too loose to ever report convergence on a wide lens.
            tr_solver="lsmr",
            tr_options={"atol": 1e-12, "btol": 1e-12, "maxiter": 3000},
            max_nfev=60,
        )
        lens, poses = found.x[:8], list(found.x[8:].reshape(-1, 6))
        square = np.bincount(index, (residual(found.x) ** 2).sum(axis=1)) / np.bincount(index)
        # A blurred or misread view pulls on the whole lens. Drop it and fit again.
        keep = np.sqrt(square) < max(1.5, 3 * np.median(np.sqrt(square)))
        if keep.all():
            return found, views
        views, poses = ([x for x, k in zip(items, keep, strict=True) if k] for items in (views, poses))
        if len(views) < MIN_VIEWS:
            raise ValueError("Too few consistent views of the board")


def _solve(views: list[View], corners: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, list[View]]:
    """The fitted lens and the views it rests on, or a refusal if they do not fix it."""
    guess = _guess(views, corners, size)
    found, used = _bundle(_sample(views, guess), corners, guess)
    if len(views) > MAX_VIEWS and _missing(used, found.x[:8]):
        # The guess is degrees off near the edge, so it can pass over the views that reach it. The fit knows them.
        found, used = _bundle(_sample(views, found.x[:8]), corners, found.x[:8])
    lens = found.x[:8]
    # Only the views that shaped the lens count, as some were left out by the sample or as misread.
    _check_coverage(used, lens)
    _check_tilt(lens, found.jac.toarray())
    if not found.success:
        raise ValueError("The lens fit did not converge")
    if _reach(lens) <= np.radians(MIN_VIEW_DEG):
        raise ValueError("The fitted lens turns back on itself inside the view. Show the board nearer to the edge")
    return lens, used


def fit(views: list[View], board: Board, size: tuple[int, int], *, max_error_px: float = MAX_HELD_OUT_PX) -> Fit:
    fitted, held = split([v for v in views if _usable(v, board.corners)])
    lens, used = _solve(fitted, board.corners, size)
    errors = np.concatenate([_errors(lens, v, board.corners) for v in held])
    predicted = np.concatenate([v.pixels[~_placing(board.corners[v.ids])] for v in held])
    angles = np.degrees(np.arccos(rays(lens, predicted)[:, 2]))
    median, high = np.percentile(errors, [50, 95])
    if median > max_error_px:
        raise ValueError(f"The held-out error is {median:.2f} px. Check the board's size, dictionary and flatness")
    bands = {
        f"{a}-{a + 10}": round(float(np.median(errors[inside])), 3)
        for a in range(0, 100, 10)
        if (inside := (angles >= a) & (angles < a + 10)).sum() >= MIN_CORNERS
    }
    report = {
        "views": len(held),
        "median_px": float(median),
        "p95_px": float(high),
        "median_px_by_angle_deg": bands,
    }
    return Fit(lens, len(used), report)
