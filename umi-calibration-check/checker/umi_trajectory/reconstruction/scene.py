"""Build sparse cross-wrist tracks and export a single camera-to-world solution."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import DT as PERIOD
from .stereo import EYES, check

WIDTH, HEIGHT, STRIDE = 960, 840, 12

SIDES = ("left", "right")


def region(height: int) -> np.ndarray:
    y, x = np.indices((HEIGHT, WIDTH))
    keep = (y < 500) & (np.hypot(x - 479.5, y - 419.5) < 425) & (x > 25) & (x < 935) & (y > 25)
    if height not in (720, 840):
        raise ValueError("Unsupported wrist aspect ratio")
    top = (HEIGHT - height) // 2
    return keep[top : top + height].astype(np.uint8) * 255


def head_region(picture: Path) -> np.ndarray:
    """All of a head picture but the lower middle, where the wearer's hands and grippers move on their own."""
    image = cv2.imread(str(picture), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Cannot read keyframe {picture.name}")
    height, width = image.shape
    keep = np.full((height, width), 255, np.uint8)
    keep[int(0.38 * height) :, int(0.17 * width) : int(0.83 * width)] = 0
    return keep


def candidates(left: list[str], right: list[str], offset: float) -> list[tuple[str, str]]:
    """Use prep timing for candidate selection only. Both cameras move independently."""
    shift = round(offset / (STRIDE * PERIOD))
    if not -len(left) < shift < len(right):
        raise ValueError("No overlapping keyframes at this offset")
    links = set()
    for names in (left, right):
        for step in (1, 2, 3, 5, 8, 14, 25, 45, 90, 150):
            links.update(zip(names, names[step:], strict=False))
    stride = max(10, len(left) // 45)
    for i, x in enumerate(left):
        for step in (0, 1, -1, 3, -3, 8, -8, 15, -15, 30, -30, 60, -60):
            j = i + shift + step
            if 0 <= j < len(right):
                links.add((x, right[j]))
        if i % stride == 0:
            links.update((x, y) for y in right[::stride])
    return sorted(links)


def map_anchors(model, names: tuple[str, ...] = SIDES):
    """Each camera's poses. The last column counts the points it shares: a wrist with the other, an eye with a wrist."""
    images = {i: im for i, im in model.images.items() if im.has_pose}
    side = {i: im.name.split("/")[0] for i, im in images.items()}
    seen_by = {i: {side[e.image_id] for e in pt.track.elements} for i, pt in model.points3D.items()}
    shared = {i for i, cameras in seen_by.items() if set(SIDES) <= cameras}
    if not shared:
        raise ValueError("No triangulated points shared between wrists")
    joined = {i for i, cameras in seen_by.items() if cameras & set(SIDES) and cameras & set(EYES)}
    if set(EYES) & set(names) and not joined:
        raise ValueError("No triangulated points shared between the head and the wrists")
    error = float(model.compute_mean_reprojection_error())
    if not np.isfinite(error) or error < 0:
        raise ValueError("Invalid map reprojection error")
    cameras = {}
    anchors = []
    for name in names:
        common = shared if name in SIDES else joined
        rows = []
        for i, im in images.items():
            if side[i] != name:
                continue
            pose = im.cam_from_world().inverse()
            hits = sum(pt.point3D_id in common for pt in im.points2D if pt.has_point3D())
            rows.append(
                [
                    int(Path(im.name).stem),
                    *pose.translation,
                    *pose.rotation.quat,
                    im.num_points3D,
                    hits,
                ]
            )
        if not rows:
            raise ValueError(f"The map placed no picture of {name}")
        z = np.asarray(sorted(rows))
        if not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z[:, 4:8], axis=1), 1):
            raise ValueError(f"Invalid poses for {name}")
        cameras[name] = [len(z), int(sum(z[:, 9] >= 10)), int(z[0, 0]), int(z[-1, 0])]
        anchors.append(z)
    info = {
        "points": len(model.points3D),
        "common": len(shared),
        "mean_error": error,
        "cams": cameras,
    }
    return anchors, info


@dataclass(frozen=True)
class Head:
    """The stereo head's keyframes, and the left wrist's keyframe taken nearest to each."""

    names: dict[str, list[str]]
    lenses: dict[str, tuple[float, ...]]
    right_from_left: np.ndarray
    beside: np.ndarray


def head_candidates(names: dict, head: Head, offset: float) -> list[tuple[str, str]]:
    shift = round(offset / (STRIDE * PERIOD))
    left, right = (head.names[eye] for eye in EYES)
    links = set()
    for eye in (left, right):
        for step in (1, 2, 3, 5, 8, 14, 25, 45, 75):
            links.update(zip(eye, eye[step:], strict=False))
    for step in (0, 1, 3, 8):
        links.update(zip(left, right[step:], strict=False))
        links.update(zip(left[step:], right, strict=False))
    stride = max(5, len(left) // 45)
    for side, ahead in zip(SIDES, (0, shift), strict=True):
        wrist = names[side]
        for i, near in enumerate((head.beside + ahead).tolist()):
            for step in (0, 1, -1, 3, -3, 8, -8, 15, -15, 30, -30, 60, -60):
                if 0 <= near + step < len(wrist):
                    links.update((wrist[near + step], eye[i]) for eye in (left, right))
            if i % stride == 0:
                links.update((name, left[i]) for name in wrist[:: 2 * stride])
    return sorted(links)


def _features(db: Path, images: Path, names: list[str], lens: tuple[float, ...], mask: Path) -> None:
    import pycolmap as pc

    reader = pc.ImageReaderOptions(camera_model="OPENCV_FISHEYE", camera_params=",".join(map(str, lens)))
    reader.camera_mask_path = str(mask)
    ext = pc.FeatureExtractionOptions(num_threads=2)
    ext.sift.max_num_features = 4096
    pc.extract_features(
        db,
        images,
        image_names=names,
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=ext,
        device=pc.Device.cpu,
    )


def _map(db: Path, images: Path, models: Path, *, fixed_eyes: bool = False):
    import pycolmap as pc

    options = pc.GlobalPipelineOptions(num_threads=4, random_seed=8, min_model_size=15)
    options.mapper.global_positioning.use_gpu = False
    ba = options.mapper.bundle_adjustment
    ba.refine_focal_length = False
    ba.refine_extra_params = False
    ba.refine_principal_point = False
    options.mapper.track_required_tracks_per_view = 180
    if fixed_eyes:
        for part in (options.mapper, options.mapper.rotation_averaging, options.mapper.global_positioning, ba):
            part.refine_sensor_from_rig = False
    models.mkdir()
    solutions = pc.global_mapping(db, images, models, options)
    if len(solutions) != 1:
        raise ValueError(f"Expected one connected reconstruction, got {len(solutions)}")
    return next(iter(solutions.values()))


def _fix_eyes(db: Path, right_from_left: np.ndarray) -> None:
    import pycolmap as pc

    left, right = (f"{eye}/" for eye in EYES)
    pose = pc.Rigid3d(pc.Rotation3d(right_from_left[:3, :3]), right_from_left[:3, 3])
    cameras = [
        pc.RigConfigCamera(ref_sensor=True, image_prefix=left),
        pc.RigConfigCamera(ref_sensor=False, image_prefix=right, cam_from_rig=pose),
    ]
    with pc.Database.open(db) as data:
        pc.apply_rig_config([pc.RigConfig(cameras=cameras)], data)


def solve(root: Path, names: dict, lenses: dict, offset: float, height: int, head: Head | None = None):
    """Anchors of both wrists, then of the head's left eye when there is one, in one map.

    With a head the map is solved twice from the same matches: once free to place each eye, to test the
    pair against its calibration, and then with the pair held at the calibrated distance.
    """
    import pycolmap as pc

    links = candidates(names["left"], names["right"], offset)
    if head is not None:
        links += head_candidates(names, head, offset)
        names, lenses = {**names, **head.names}, {**lenses, **head.lenses}
    pairs = root / "pairs.txt"
    pairs.write_text("".join(f"{a} {b}\n" for a, b in links))
    db = root / "features.db"
    images = root / "images"
    for side in names:
        mask = root / f"mask-{side}.png"
        if not cv2.imwrite(str(mask), region(height) if side in SIDES else head_region(images / names[side][0])):
            raise OSError("Cannot save feature mask")
        _features(db, images, names[side], lenses[side], mask)
    with pc.Database.open(db) as data:
        for side in names:
            ids = set()
            for name in names[side]:
                image = data.read_image_with_name(name)
                if image is None:
                    raise ValueError(f"Feature extraction skipped {name}")
                ids.add(image.camera_id)
            if len(ids) != 1 or not np.allclose(data.read_camera(ids.pop()).params, lenses[side]):
                raise ValueError(f"Lens mismatch for {side}")
    verification = pc.TwoViewGeometryOptions()
    verification.ransac.random_seed = 8
    pc.match_image_pairs(
        db,
        matching_options=pc.FeatureMatchingOptions(num_threads=4),
        pairing_options=pc.ImportedPairingOptions(match_list_path=pairs),
        verification_options=verification,
        device=pc.Device.cpu,
    )
    if head is None:
        return map_anchors(_map(db, images, root / "models"))
    (_, _, left, right), _ = map_anchors(_map(db, images, root / "free"), SIDES + EYES)
    eyes = check(left, right, head.right_from_left)
    _fix_eyes(db, head.right_from_left)
    anchors, info = map_anchors(_map(db, images, root / "models", fixed_eyes=True), SIDES + EYES)
    return anchors[:3], {**info, "eyes": eyes}
