"""The calibration clips a station uploads, and where what was measured from them is kept.

A clip is ``gopro/<batch>/calibration-<kind>-<time>-<camera>/<file>.MP4`` in the landing
bucket, as Media Station names it (``idOf`` in apps/media-station/engine/umi-takes.ts):
the time it began on the camera's own clock and a mark of the camera's serial. A take is
named by the same clock, so the two compare as text.

The measurement is a JSON file named for the clip in the playback bucket: a lens for a
``board``, a jaw curve for ``blocks``. A clip that measures nothing leaves its reason,
under the worker version that refused it, so that a better worker tries it again.
"""

import hashlib
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import datetime

CLIPS = "gopro/"
CLIP_GLOB = "gopro/*/calibration-*/*"
RESULTS = "_umi/gopro-calibrations/v1/"
KINDS = ("board", "blocks")
# The finger tags of each gripper, image left to right, by the family they are printed in.
# The AprilTags are the first rig's.
FINGER_PAIRS = (
    ("left", "tag_ids_4x4_50", (0, 1)),
    ("right", "tag_ids_4x4_50", (6, 7)),
    ("left", "tag_ids_36h11", (1, 2)),
    ("right", "tag_ids_36h11", (6, 7)),
)
_STAMP = "%Y%m%dT%H%M%S"
_NAME = re.compile(r"calibration-(board|blocks)-(\d{8}T\d{6})-([0-9a-f]{6})")
_REFUSED = re.compile(r"(?P<clip>[^/.]+)\.refused-[0-9a-f]{8}\.json")


@dataclass(frozen=True, order=True)
class Clip:
    at: str  # the camera's wall clock, YYYYMMDDTHHMMSS
    kind: str
    camera: str

    @property
    def name(self) -> str:
        return f"calibration-{self.kind}-{self.at}-{self.camera}"


def parse(name: str) -> Clip | None:
    match = _NAME.fullmatch(name)
    if not match:
        return None
    try:
        datetime.strptime(match[2], _STAMP)
    except ValueError:
        return None
    return Clip(match[2], match[1], match[3])


def camera_mark(serial: str) -> str:
    return hashlib.sha256(serial.encode()).hexdigest()[:6]


def measured_path(clip: Clip) -> str:
    return f"{RESULTS}{clip.name}.json"


def refused_path(clip: Clip, version: str) -> str:
    return f"{RESULTS}{clip.name}.refused-{version}.json"


def refusals(results: Iterable[str]) -> dict[Clip, str]:
    """The clips some worker refused, with the object that says why."""
    found = {}
    for path in sorted(results):
        match = _REFUSED.fullmatch(path.removeprefix(RESULTS))
        if match and (clip := parse(match["clip"])):
            found[clip] = path
    return found


@dataclass(frozen=True)
class Choice:
    """The clip to use, the one still to be measured, or why there is neither."""

    clip: Clip | None = None
    waiting: Clip | None = None
    refused: Clip | None = None


def choose(kind: str, serial: str, take: str, clips: Iterable[Clip], results: Collection[str]) -> Choice:
    """The clip of this camera that holds for a take that began at ``take``.

    The last one that began by the start of the take, as for the periods an operator writes
    (``_in_force`` in infra/dispatcher/umi_intake/gopro.py). A lens stays what it is, so any
    other board clip will do as well. Blocks are filmed again each time the camera goes back
    on its gripper, so an older clip never stands in. When that last one failed or there is
    none, the first good one filmed after the take does, however much later: a camera stays
    on its gripper until somebody takes it off.
    """
    mine = sorted(c for c in clips if c.kind == kind and c.camera == camera_mark(serial))
    before, after = [c for c in mine if c.at <= take], [c for c in mine if c.at > take]
    order = [*reversed(before[-1:] if kind == "blocks" else before), *after]
    refused = refusals(results)
    failed = None
    waiting = None
    for clip in order:
        if measured_path(clip) in results:
            # An older lens is as good as one still being measured. Older blocks are not.
            return Choice(waiting=waiting) if waiting and kind == "blocks" else Choice(clip=clip)
        if clip in refused:
            failed = failed or clip
        else:
            waiting = waiting or clip
    return Choice(waiting=waiting, refused=failed)
