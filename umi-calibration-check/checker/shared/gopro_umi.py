"""Original UMI camera roles, independent of GenRobot hardware."""

import json
import math
import re
from collections.abc import Iterable, Mapping
from fnmatch import fnmatchcase

from shared.umi import GRIPPERS

GOPRO_PROFILE = "gopro_umi_v1"
GOPRO_POSITIONS = {
    "head": "head",
    "left": "gripper_left",
    "right": "gripper_right",
    "wrist": "gripper",
    "1": "gripper_1",
    "2": "gripper_2",
}
# Each profile key names a printed tag family. The value is how many IDs the family has.
TAG_FAMILIES = {"tag_ids_36h11": 587, "tag_ids_4x4_50": 50}

# Some jaws meet a stop with a few millimetres left between the pads. A curve whose first gap is
# wider than that was measured without the closed jaws.
CLOSED_BELOW_MM = 10

# The cameras of a stereo head worn in place of a GoPro. The front pair is its view of the work, and only a
# Marble has the down pair.
STEREO_HEAD = ("front_left", "front_right", "down_left", "down_right")
# The recorders of a stereo head, as takes.csv and the assignment name them, each with the file that its
# folder cannot lack. A GI Labs headset can leave its session.json out or torn.
HEAD_KITS = {"marble": "session.json", "gilabs": "ego_*.mcap"}


def head_cameras(positions: set[str]) -> tuple[str, ...]:
    """The stereo head's cameras present. It has both front cameras and excludes a GoPro head."""
    cameras = tuple(name for name in STEREO_HEAD if name in positions)
    if cameras and ("head" in positions or not {"front_left", "front_right"} <= positions):
        raise ValueError("Choose one head: a GoPro, or a stereo head with both front cameras")
    return cameras


def head_kit(take: Mapping[str, object]) -> str | None:
    """The recorder of the take's stereo head, or None when it has none."""
    kits = [kit for kit in HEAD_KITS if kit in take]
    if len(kits) > 1:
        raise ValueError(f"Choose one head: {' or '.join(kits)}")
    return kits[0] if kits else None


def head_files(kit: str, head: object, names: Iterable[str]) -> set[str]:
    """The uploaded files of a take's stereo head recording, which is one folder."""
    if (
        not isinstance(head, dict)
        or set(head) != {"path", "device"}
        or not all(isinstance(value, str) and value.strip() for value in head.values())
    ):
        raise ValueError(f"Expected the {kit} recording's folder and its device")
    folder = head["path"] + "/"
    files = {name for name in names if name.startswith(folder)}
    inside = [name.removeprefix(folder) for name in files]
    if not any("/" not in name and fnmatchcase(name, HEAD_KITS[kit]) for name in inside):
        raise ValueError(f"The {kit} recording has no {HEAD_KITS[kit]}")
    return files


def gopro_wrists(positions: set[str]) -> tuple[str, ...]:
    """A folder or camera number never implies handedness."""
    head = set(head_cameras(positions))
    for wrists in (("gripper",), GRIPPERS, ("gripper_1", "gripper_2")):
        if positions - {"head"} - head == set(wrists):
            return wrists
    raise ValueError("Choose one wrist, left and right, or 1 and 2, optionally with head")


def calibration_json(payload: bytes) -> dict:
    """Keep the dispatcher and prep from silently accepting a second definition."""

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate GoPro calibration key")
            result[key] = value
        return result

    try:
        data = json.loads(payload, object_pairs_hook=unique)
    except RecursionError as exc:
        raise ValueError("GoPro calibration JSON nested too deeply") from exc
    if not isinstance(data, dict):
        raise ValueError("Expected a GoPro calibration object")
    return data


def _increasing(values) -> bool:
    return (
        isinstance(values, list)
        and 2 <= len(values) <= 64
        and all(type(v) in (int, float) and 0 <= v < math.inf for v in values)
        and all(a < b for a, b in zip(values, values[1:]))
    )


def finger_tags(profile: dict) -> tuple[str, list[int]]:
    """The one tag family on this gripper and its two IDs, ordered from image left to right."""
    keys = TAG_FAMILIES.keys() & profile.keys()
    if len(keys) != 1:
        raise ValueError("Expected one finger tag family")
    key = keys.pop()
    tags = profile[key]
    if not (
        isinstance(tags, list)
        and len(tags) == 2
        and tags[0] != tags[1]
        and all(type(tag) is int and 0 <= tag < TAG_FAMILIES[key] for tag in tags)
    ):
        raise ValueError(f"Expected two distinct {key} in image order")
    return key, tags


def check_jaw_curve(curve) -> None:
    if (
        not isinstance(curve, dict)
        or set(curve) != {"spacing_px_half", "gap_mm"}
        or not _increasing(curve["spacing_px_half"])
        or not _increasing(curve["gap_mm"])
        or len(curve["spacing_px_half"]) != len(curve["gap_mm"])
        or curve["gap_mm"][0] >= CLOSED_BELOW_MM
    ):
        raise ValueError("Expected 2 to 64 knots of increasing spacing and measured gap. The first is the closed jaws")


def check_tcp(tcp) -> None:
    """Where the tool centre sits in the wrist camera's optical frame: metres, then a scalar-first quaternion."""
    pose = tcp.get("eef_in_main_xyz_wxyz") if isinstance(tcp, dict) else None
    if (
        not isinstance(pose, list)
        or set(tcp) != {"model", "eef_in_main_xyz_wxyz"}
        or not isinstance(tcp["model"], str)
        or not tcp["model"].strip()
        or len(pose) != 7
        or not all(type(v) in (int, float) and abs(v) <= 1 for v in pose)
        or abs(math.hypot(*pose[3:]) - 1) > 0.001
    ):
        raise ValueError("Expected a gripper model and its tool centre in the camera's optical frame")


def _check_jaws(profile: dict) -> None:
    tagged = bool(TAG_FAMILIES.keys() & profile.keys())
    if tagged:
        finger_tags(profile)
    if "tcp" in profile:
        check_tcp(profile["tcp"])
        if "jaw_curve" not in profile:
            raise ValueError("A tool centre needs the jaw calibration of the same gripper")
    if "jaw_curve" not in profile:
        return
    if profile["pad_state"] != "taped" or not tagged:
        raise ValueError("A jaw calibration needs taped pads and a finger tag family")
    check_jaw_curve(profile["jaw_curve"])


def check_calibration(profiles: dict, devices: dict, lenses: dict) -> None:
    """Validate just the selected wrists at both registration and extraction."""
    wrists = set(devices) - {"head"}
    if not isinstance(profiles, dict) or set(profiles) != wrists or not wrists <= lenses.keys():
        raise ValueError("GoPro calibration requires a profile and lens per wrist")
    required = {"version", "camera_serial", "gripper_id", "pad_state", "intrinsics_sha256"}
    grippers = set()
    fits = set()
    for role, profile in profiles.items():
        if (
            not isinstance(profile, dict)
            or set(profile) - required - TAG_FAMILIES.keys() - {"jaw_curve", "tcp"}
            or not all(isinstance(profile.get(key), str) and profile[key].strip() for key in required)
            or profile["camera_serial"] != devices[role]
            or profile["gripper_id"].strip() in grippers
            or profile["intrinsics_sha256"] in fits
            or profile["pad_state"] not in ("taped", "bare", "unknown")
            or not re.fullmatch("[a-f0-9]{64}", profile["intrinsics_sha256"])
        ):
            raise ValueError("Invalid GoPro calibration identity, pad state or lens digest")
        grippers.add(profile["gripper_id"].strip())
        fits.add(profile["intrinsics_sha256"])
        _check_jaws(profile)
