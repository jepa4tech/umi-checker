"""Select keyframes in presentation order without changing the source frame indices."""

import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .scene import STRIDE, WIDTH


def gray_frames(video: Path, vf: str, width: int, height: int, count: int) -> Iterator[np.ndarray]:
    """Fail on any extra, truncated or missing decoded sample."""
    cmd = [
        "ffmpeg",
        "-threads",
        "4",
        "-filter_threads",
        "1",
        "-nostdin",
        "-xerror",
        "-v",
        "error",
        "-noautorotate",
        "-i",
        str(video.resolve()),
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        if proc.stdout is None:
            raise RuntimeError("Decoder missing output pipe")
        with proc.stdout as pipe:
            for i in range(count):
                data = pipe.read(width * height)
                if len(data) != width * height:
                    raise ValueError(f"Decoder ended before sample {i}")
                yield np.frombuffer(data, np.uint8).reshape(height, width)
            if pipe.read(1):
                raise ValueError("Decoder yielded extra samples")
        if proc.wait() != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def extract(video: Path, count: int, folder: Path, height: int) -> list[str]:
    folder.mkdir(parents=True)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    names = []
    vf = rf"select=eq(mod(n\,{STRIDE})\,{STRIDE // 2}),scale={WIDTH}:{height}:flags=area"
    selected = range(STRIDE // 2, count, STRIDE)
    for i, pixels in zip(selected, gray_frames(video, vf, WIDTH, height, len(selected)), strict=True):
        path = folder / f"{i:07d}.jpg"
        if not cv2.imwrite(str(path), clahe.apply(pixels), [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Cannot save frame {i}")
        names.append(f"{folder.name}/{path.name}")
    return names


def extract_at(
    video: Path, count: int, chosen: np.ndarray, names: list[str], images: Path, size: tuple[int, int]
) -> None:
    """Save the ``chosen`` frames of a video whose rate is not constant, at its own size."""
    clahe = cv2.createCLAHE(2.0, (8, 8))
    targets = dict(zip(chosen.tolist(), names, strict=True))
    (images / names[0]).parent.mkdir(parents=True)
    for i, pixels in enumerate(gray_frames(video, "null", *size, count)):
        if i in targets and not cv2.imwrite(
            str(images / targets[i]), clahe.apply(pixels), [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise OSError(f"Cannot save frame {i}")
