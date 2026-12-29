"""Validation utilities for standardized session format.

- Parquet schema validation (metadata-only, no data loading)
- Manifest integrity verification (file existence + size + sha256)
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prep.contracts.manifest import SessionManifest

log = logging.getLogger("prep.validate")


# ---------------------------------------------------------------------------
# Known parquet schemas
# ---------------------------------------------------------------------------

# Required columns per parquet type. Extra columns are allowed.
REQUIRED_SCHEMAS: dict[str, dict[str, pa.DataType]] = {
    "timestamps": {
        "frame": pa.int64(),
        "ts_ns": pa.int64(),
    },
    "imu": {
        "ts_ns": pa.int64(),
        # All other columns are optional — device-dependent.
        # The manifest's "columns" field declares what's present.
    },
}


def validate_parquet_schema(
    path: Path,
    schema_type: str,
    expected_columns: list[str] | None = None,
) -> list[str]:
    """Validate a parquet file's schema against expected columns.

    Reads metadata only (no data).
    Returns a list of error strings (empty = valid).
    """
    errors: list[str] = []

    try:
        schema = pq.read_schema(str(path))
    except Exception as e:
        return [f"Cannot read parquet schema: {e}"]

    # Check required columns for known types
    required = REQUIRED_SCHEMAS.get(schema_type, {})
    for col_name, expected_type in required.items():
        try:
            field = schema.field(col_name)
            if field.type != expected_type:
                errors.append(
                    f"{col_name}: expected {expected_type}, got {field.type}"
                )
        except KeyError:
            errors.append(f"missing required column: {col_name}")

    # Check manifest-declared columns exist
    if expected_columns:
        schema_names = set(schema.names)
        for col in expected_columns:
            if col not in schema_names:
                errors.append(f"manifest declares column '{col}' but parquet is missing it")

    return errors


# ---------------------------------------------------------------------------
# Manifest integrity
# ---------------------------------------------------------------------------

def verify_manifest_integrity(
    manifest: SessionManifest,
    standardized_dir: Path,
) -> list[str]:
    """Verify every file listed in the manifest exists with correct size and hash.

    Returns a list of error strings (empty = all files intact).
    """
    errors: list[str] = []

    for fd in manifest.all_files():
        file_path = standardized_dir / fd.path

        if not file_path.exists():
            errors.append(f"missing: {fd.path}")
            continue

        actual_size = file_path.stat().st_size
        if actual_size != fd.size_bytes:
            errors.append(
                f"size mismatch: {fd.path} (manifest={fd.size_bytes}, actual={actual_size})"
            )

        actual_hash = _sha256(file_path)
        if actual_hash != fd.sha256:
            errors.append(
                f"checksum mismatch: {fd.path} (manifest={fd.sha256[:12]}..., actual={actual_hash[:12]}...)"
            )

    return errors


def _sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):  # 1 MB chunks
            h.update(chunk)
    return h.hexdigest()
