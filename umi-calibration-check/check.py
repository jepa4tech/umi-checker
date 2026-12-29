# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "av==19.1.0",
#   "imageio-ffmpeg>=0.6",
#   "numpy==2.5.5",
#   "opencv-python-headless==4.14.0.94",
#   "pyarrow==26.0.1",
#   "pydantic==2.14.4",
#   "scipy==1.18.1",
#   "telemetry-parser==0.4.0",
# ]
# ///
"""Check UMI calibration clips with the code our pipeline uses.

    uv run check.py FOLDER_WITH_THE_ORIGINAL_MP4_FILES

Reads the videos and never changes them. Writes report.md, report.json and one picture per clip into
results/<time>/ beside this script.
"""

import argparse
import json
import os
import shlex
import shutil
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "checker"))
sys.dont_write_bytecode = True

# ruff: noqa: E402, E731
import cv2
import numpy as np
from telemetry_parser import Parser
from umi_trajectory.calibrate import blocks, clip, lens
from umi_trajectory.io import MODES, check_mode

PARTS = ("left", "right", "top", "bottom", "edge")
GOOD_HOLD_S = 3.0  # what the filming guide asks for. The pipeline itself takes 1 s
LOOK_EVERY = 10  # key pictures, to tell a board clip from a blocks clip
SHEET = (4, 3)


def use_bundled_ffmpeg(folder: Path) -> None:
    """The checker calls `ffmpeg` by name. Give it one known build, whatever this computer has."""
    import imageio_ffmpeg

    target = folder / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if sys.platform == "darwin":
        # The Mac's own decoder gives the same pictures bit for bit, more than twice as fast.
        # Without one, ffmpeg goes on with its own.
        program = shlex.quote(imageio_ffmpeg.get_ffmpeg_exe())
        target.write_text(f'#!/bin/sh\nexec {program} -hwaccel videotoolbox "$@"\n')
    else:
        shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), target)
    target.chmod(0o755)
    os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]


def settings(video: Path) -> dict:
    try:
        parser = Parser(str(video))
    except OSError as exc:
        raise ValueError(f"Not an original GoPro video, or a damaged copy. Copy it from the SD card again ({exc})") from exc
    meta = parser.telemetry()[0].get("Default", {})
    # GoPro's four-letter names, which the reader leaves in hexadecimal.
    get = lambda name: meta.get("0x" + name.encode().hex())
    times, size, fps = clip._times(video)
    return {
        "camera": parser.model,
        "serial": get("CASN"),
        "firmware": get("FMWR"),
        "size": list(size),
        "fps": round(fps, 2),
        "seconds": round(float(times[-1]), 1),
        "stabilization": get("EISE"),
        "lens": get("VFOV"),
        "field_of_view_deg": get("ZFOV"),
    }


def settings_problems(video: Path, told: dict) -> tuple[list[str], list[str]]:
    problems, notes = [], []
    if told["stabilization"] != "N":
        problems.append("HyperSmooth stabilization is ON. Turn it OFF and film again")
    try:
        times, size, _ = clip._times(video)
        check_mode(told["camera"], size, times)
    except ValueError as exc:
        problems.append(str(exc))
    if told["camera"] in ("HERO11 Black", "HERO13 Black"):
        if told["lens"] != "W":
            problems.append(f"The lens setting reads {told['lens']}, expected W (Wide)")
        angle = told["field_of_view_deg"]
        # 156.7 on every clip filmed at Wide, zoom 1.0x, stabilization off.
        if told["stabilization"] == "N" and isinstance(angle, float) and abs(angle - 156.7) > 1:
            notes.append(f"The field of view reads {angle:.1f} degrees, expected 156.7. Check zoom 1.0x and lens Wide")
    return problems, notes


def attempt(measure):
    """The result, or the pipeline's own words for refusing."""
    try:
        return measure(), None
    except ValueError as exc:
        return None, str(exc)


def without_stabilization_check(measure):
    """Measure the content of a clip that is already refused for stabilization, to list every problem at once."""
    real = clip.camera

    def camera(video):
        _, meta = clip.read_imu(video, 0)
        return {"serial": meta["serial"], "model": meta["model"]}

    clip.camera = camera
    try:
        return measure()
    finally:
        clip.camera = real


def look(video: Path) -> tuple[str, list[tuple[float, np.ndarray]]]:
    """`board` when pictures through the clip show the board, else `blocks`, and small copies of its key pictures."""
    sampled, small = [], []
    for i, (time, image) in enumerate(clip._keyframes(video)):
        if i % LOOK_EVERY == 0:
            sampled.append((time, image))
        small.append((time, cv2.resize(image, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)))
    seen = len(list(lens.detect(sampled, clip.STATION_BOARD)))
    return ("board" if seen >= max(2, 0.25 * len(sampled)) else "blocks"), small


def check_board(video: Path, stabilized: bool) -> dict:
    # The pipeline stops at its first reason. Keep what it worked out on the way, so one reshoot fixes everything.
    views, kept = [], {}
    real = {name: getattr(lens, name) for name in ("detect", "split", "_bundle")}

    def detect(images, board):
        for view in real["detect"](images, board):
            views.append(view)
            yield view

    def split(usable):
        kept["held"] = real["split"](usable)[1]
        return real["split"](usable)

    def bundle(*args):
        kept["fit"] = real["_bundle"](*args)
        return kept["fit"]

    lens.detect, lens.split, lens._bundle = detect, split, bundle
    try:
        run = lambda: clip.measure_lens(video)
        result, refusal = attempt((lambda: without_stabilization_check(run)) if stabilized else run)
    finally:
        for name, function in real.items():
            setattr(lens, name, function)
    found = {
        "refusal": refusal,
        "pictures_with_board": len(views),
        "result": result,
        "corners_drawn": np.concatenate([v.pixels for v in views]) if views else np.empty((0, 2)),
    }
    if "fit" in kept:
        fit, used = kept["fit"]
        shape, corners = fit.x[:8], clip.STATION_BOARD.corners
        found["corners_by_part"] = {k: int(v.sum()) for k, v in lens._coverage(used, shape).items()}
        found["parts_missing"] = lens._missing(used, shape)
        found["tilt_problem"] = attempt(lambda: lens._check_tilt(shape, fit.jac.toarray()))[1]
        median = result["held_out"]["median_px"] if result else np.median(
            np.concatenate([lens._errors(shape, v, corners) for v in kept["held"]])
        )
        found["held_out_error_px"] = round(float(median), 3)
    return found


def check_blocks(video: Path, stabilized: bool) -> dict:
    run = lambda: clip.measure_blocks(video)
    result, refusal = attempt((lambda: without_stabilization_check(run)) if stabilized else run)
    found = {"refusal": refusal, "result": result}
    if result:
        found["hand"] = result["hand"]
        found["holds"] = [
            {"gap_mm": h["gap_mm"], "seconds": round(h["end_s"] - h["start_s"], 1)} for h in result["holds"]
        ]
        found["blocks_missing"] = sorted(set(blocks.BLOCKS_MM) - {h["gap_mm"] for h in result["holds"]})
    return found


def content_problems(kind: str, found: dict) -> tuple[list[str], list[str]]:
    problems, notes = [found["refusal"]] if found["refusal"] else [], []
    if kind == "board" and found["refusal"]:
        missing = found.get("parts_missing") or []
        if missing:
            problems.append(f"Parts of the picture with too few board corners: {', '.join(missing)}")
        if found.get("tilt_problem") and found["tilt_problem"] != found["refusal"]:
            problems.append(found["tilt_problem"])
        error = found.get("held_out_error_px")
        if error is not None and error > lens.MAX_HELD_OUT_PX:
            problems.append(f"The held-out error is {error} px, the limit is {lens.MAX_HELD_OUT_PX}")
    if kind == "blocks" and found["result"]:
        if found["blocks_missing"]:
            names = ", ".join(f"{b:g} mm" for b in found["blocks_missing"])
            notes.append(f"These blocks were not read: {names}. Filming all five is better")
        for hold in found["holds"]:
            if hold["seconds"] < GOOD_HOLD_S:
                name = "Closed jaws" if hold["gap_mm"] == 0 else f"{hold['gap_mm']:g} mm block"
                notes.append(f"{name}: held still for {hold['seconds']} s, which is enough. Aim for {GOOD_HOLD_S:g} s")
    return list(dict.fromkeys(problems)), notes


def picture(small: list, seconds: float, corners: np.ndarray | None, size: list[int], path: Path) -> None:
    """Twelve moments of the clip and, for a board, where in the picture its corners were seen."""
    columns, rows = SHEET
    wanted = [seconds * (i + 0.5) / (columns * rows) for i in range(columns * rows)]
    tiles, width = [], 480
    height = round(width * size[1] / size[0])
    for time, image in small:
        if len(tiles) < len(wanted) and time >= wanted[len(tiles)]:
            tile = cv2.cvtColor(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
            cv2.putText(tile, f"{time:.0f} s", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            tiles.append(tile)
    tiles += [np.zeros((height, width, 3), np.uint8)] * (len(wanted) - len(tiles))
    sheet = np.vstack([np.hstack(tiles[r * columns : (r + 1) * columns]) for r in range(rows)])
    if corners is not None:
        scale = sheet.shape[0] / size[1]
        chart = np.full((sheet.shape[0], round(size[0] * scale), 3), 255, np.uint8)
        for x, y in corners * scale:
            cv2.circle(chart, (round(x), round(y)), 3, (200, 90, 0), -1)
        cv2.rectangle(chart, (0, 0), (chart.shape[1] - 1, chart.shape[0] - 1), (0, 0, 0), 2)
        cv2.putText(chart, "Every board corner seen", (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 220), 2)
        sheet = np.hstack([sheet, chart])
    # imwrite cannot open a path with non-English letters on Windows.
    path.write_bytes(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())


def check(video: Path, output: Path) -> dict:
    cv2.setNumThreads(1)
    row = {"file": video.name, "kind": None, "problems": [], "notes": []}
    try:
        told = row["settings"] = settings(video)
        row["problems"], row["notes"] = settings_problems(video, told)
        kind, small = look(video)
        row["kind"] = kind
        measure = check_board if kind == "board" else check_blocks
        found = measure(video, stabilized=told["stabilization"] != "N")
        corners = found.pop("corners_drawn", None)
        problems, notes = content_problems(kind, found)
        row["problems"] = list(dict.fromkeys(row["problems"] + problems))
        row["notes"] += notes
        found["pictures"] = len(small)
        row["measured"] = found
        row["picture"] = f"{video.stem}.jpg"
        picture(small, told["seconds"], corners, told["size"], output / row["picture"])
        row["verdict"] = "FAIL" if row["problems"] or not found["result"] else "PASS"
    except Exception as exc:  # one broken file must not hide the verdict on the others
        row["verdict"] = "COULD NOT CHECK"
        row["problems"].append(f"{type(exc).__name__}: {exc}")
        row["trace"] = traceback.format_exc()
    return row


def set_problems(rows: list[dict]) -> list[str]:
    """One camera is calibrated by a passing board clip and a passing blocks clip together."""
    cameras: dict[str, set[str]] = {}
    for row in rows:
        serial = row.get("settings", {}).get("serial")
        if serial:
            cameras.setdefault(serial, set()).update({row["kind"]} if row["verdict"] == "PASS" else set())
    return [
        f"Camera {serial}: no passing {kind} clip"
        for serial, passed in sorted(cameras.items())
        for kind in ("board", "blocks")
        if kind not in passed
    ]


def report(rows: list[dict], missing: list[str]) -> str:
    complete = bool(rows) and not missing and all(row["verdict"] == "PASS" for row in rows)
    lines = [f"# UMI calibration check: {'PASS' if complete else 'NOT COMPLETE'}", ""]
    lines += [f"- {item}" for item in missing] + ([""] if missing else [])
    for row in rows:
        lines += [f"## {row['file']} ({row['kind'] or 'unknown'}): {row['verdict']}", ""]
        lines += [f"- PROBLEM: {p}" for p in row["problems"]] + [f"- NOTE: {n}" for n in row["notes"]]
        if told := row.get("settings"):
            lines.append(
                f"- Settings: {told['camera']} {told['serial']}, {told['size'][0]}x{told['size'][1]}, "
                f"{told['fps']} fps, lens {told['lens']}, stabilization {told['stabilization']} (N = off), "
                f"{told['seconds']} s"
            )
        found = row.get("measured", {})
        if row["kind"] == "board" and found:
            lines.append(f"- Board seen in {found['pictures_with_board']} of {found['pictures']} pictures checked")
            if parts := found.get("corners_by_part"):
                told = ", ".join(f"{part} {parts[part]}" for part in PARTS)
                lines.append(f"- Board corners per part (each needs {lens.MIN_CORNERS}): {told}")
            if "held_out_error_px" in found:
                lines.append(f"- Held-out error: {found['held_out_error_px']} px (limit {lens.MAX_HELD_OUT_PX})")
        if row["kind"] == "blocks" and found.get("holds"):
            holds = ", ".join(f"{h['gap_mm']:g} mm {h['seconds']} s" for h in found["holds"])
            lines.append(f"- Gripper: {found['hand']}. Holds: {holds}")
        if "picture" in row:
            lines.append(f"- Picture: {row['picture']}")
        lines.append("")
    lines.append(f"Checker: {(HERE / 'checker' / 'VERSION').read_text().strip()}")
    return "\n".join(lines) + "\n"


def videos(paths: list[Path]) -> list[Path]:
    found = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"Not found: {path}")
        found += sorted(path.rglob("*")) if path.is_dir() else [path]
    # A name starting with a dot is what macOS leaves beside a file on a memory card.
    return [p for p in dict.fromkeys(found) if p.suffix.lower() == ".mp4" and not p.name.startswith(".")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="A folder, or the original MP4 files")
    clips = videos(parser.parse_args().paths)
    if not clips:
        raise SystemExit("No MP4 files there. The .LRV and .THM files are previews and cannot be checked")
    output = HERE / "results" / datetime.now().strftime("%Y-%m-%d-%H%M%S")
    output.mkdir(parents=True)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        use_bundled_ffmpeg(Path(folder))
        print(f"Checking {', '.join(c.name for c in clips)}. This takes a few minutes", flush=True)
        # Two at a time: each clip already decodes on several cores.
        with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
            for row in pool.map(check, clips, [output] * len(clips)):
                print(f"{row['file']}: {row['verdict']}", flush=True)
                rows.append(row)
    missing = set_problems(rows)
    text = report(rows, missing)
    (output / "report.md").write_text(text, encoding="utf-8")
    (output / "report.json").write_text(json.dumps({"set": missing, "clips": rows}, indent=2), encoding="utf-8")
    print("\n" + text + f"\nSaved in {output}")
    sys.exit(0 if not missing and all(row["verdict"] == "PASS" for row in rows) else 1)


if __name__ == "__main__":
    main()
