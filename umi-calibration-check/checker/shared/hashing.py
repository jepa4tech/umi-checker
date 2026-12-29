"""File hashing utilities for integrity verification."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crc32c_file(path: Path) -> str:
    """Compute CRC32C of a file, returned in the base64 format GCS uses."""
    import base64
    import struct

    try:
        import google_crc32c
        crc = google_crc32c.value(b"")
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                crc = google_crc32c.extend(crc, chunk)
    except ImportError:
        import crcmod
        crc_fn = crcmod.predefined.mkCrcFun("crc-32c")
        with open(path, "rb") as f:
            crc = 0
            for chunk in iter(lambda: f.read(1 << 20), b""):
                crc = crc_fn(chunk, crc)
    return base64.b64encode(struct.pack(">I", crc)).decode("ascii")
