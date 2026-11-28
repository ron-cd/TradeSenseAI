"""Integrity-checked storage for a versioned, training-only feature dataset.

This module deliberately has no dependency on the indicator implementation.
The runner supplies the frozen contract, source paths and the feature builder.
"""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable
import hashlib
import json

import numpy as np
import pandas as pd

DATA_FILE = "train_features.parquet"
MANIFEST_FILE = "feature_manifest.json"
COMPRESSION = "zstd"
MANIFEST_VERSION = 1
TIME_DTYPE = "datetime64[us, UTC]"


@dataclass(frozen=True)
class FeatureSpec:
    version: str
    columns: tuple[str, ...]
    first_source: str
    last_source: str
    source_rows: int
    warmup: int
    metadata: dict

    @property
    def rows(self):
        return self.source_rows - self.warmup + 1

    @property
    def first_ready(self):
        return pd.Timestamp(self.first_source) + pd.Timedelta(minutes=self.warmup - 1)

    @property
    def output_columns(self):
        return ("open_time", *self.columns)

    def contract(self):
        first, last = pd.Timestamp(self.first_source), pd.Timestamp(self.last_source)
        if (str(first.tz) != "UTC" or str(last.tz) != "UTC"
                or first != first.floor("min") or last != last.floor("min")
                or self.warmup < 1 or self.rows < 1
                or last - first != pd.Timedelta(minutes=self.source_rows - 1)
                or not self.columns or len(set(self.columns)) != len(self.columns)
                or "open_time" in self.columns):
            raise ValueError("Invalid feature storage contract.")
        return {
            "manifest_version": MANIFEST_VERSION,
            "feature_version": self.version,
            "partition": "train",
            "source_rows": self.source_rows,
            "source_first_open_time": first.isoformat(),
            "source_last_open_time": last.isoformat(),
            "warmup_candles": self.warmup,
            "warmup_excluded": self.warmup - 1,
            "rows": self.rows,
            "feature_count": len(self.columns),
            "first_open_time": self.first_ready.isoformat(),
            "last_open_time": last.isoformat(),
            "columns": list(self.output_columns),
            "dtypes": {"open_time": TIME_DTYPE, **dict.fromkeys(self.columns, "float64")},
            "compression": COMPRESSION,
            "configuration": self.metadata,
        }


def fingerprint(path):
    """Hash bytes without loading a full file into memory."""
    path = Path(path)
    before = path.stat()
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f"File changed while hashing: {path}")
    return {"bytes": after.st_size, "sha256": digest.hexdigest()}


def fingerprint_files(files):
    """Stable logical names, not machine-specific absolute paths."""
    return {name: fingerprint(path) for name, path in sorted(files.items())}


def validate_frame(frame, spec):
    """Enforce the frozen artifact schema; do not silently coerce stored data."""
    spec.contract()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Features must be a DataFrame.")
    if tuple(frame.columns) != spec.output_columns:
        raise ValueError("Unexpected feature schema or column order.")
    if len(frame) != spec.rows:
        raise ValueError("Unexpected feature row count.")
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Expected a clean RangeIndex.")
    times = frame["open_time"]
    if str(times.dtype) != TIME_DTYPE:
        raise ValueError("Expected microsecond UTC timestamps.")
    if (times.isna().any() or not times.eq(times.dt.floor("min")).all()
            or times.iloc[0] != spec.first_ready
            or times.iloc[-1] != pd.Timestamp(spec.last_source)
            or not times.diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all()):
        raise ValueError("Feature timestamp boundaries or continuity failed.")
    values = frame[list(spec.columns)]
    if not all(dtype == np.dtype("float64") for dtype in values.dtypes):
        raise ValueError("All feature values must use float64.")
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Non-finite feature values.")


def write_parquet(frame, path, spec):
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([pa.field("open_time", pa.timestamp("us", tz="UTC"))]
                       + [pa.field(name, pa.float64()) for name in spec.columns])
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False, safe=True)
    pq.write_table(table, path, compression=COMPRESSION, row_group_size=65536,
                   use_dictionary=False, write_statistics=True)


def read_parquet(path, spec):
    import pyarrow as pa
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as parquet:
        schema = parquet.schema_arrow
        expected = pa.schema([pa.field("open_time", pa.timestamp("us", tz="UTC"))]
                             + [pa.field(name, pa.float64()) for name in spec.columns])
        if not schema.equals(expected, check_metadata=False):
            raise ValueError("Parquet physical schema mismatch.")
        if parquet.metadata.num_rows != spec.rows:
            raise ValueError("Parquet metadata row count mismatch.")
        for group in range(parquet.metadata.num_row_groups):
            rg = parquet.metadata.row_group(group)
            if any(rg.column(i).compression.upper() != COMPRESSION.upper()
                   for i in range(rg.num_columns)):
                raise ValueError("Unexpected Parquet compression.")
        frame = parquet.read().to_pandas()
    validate_frame(frame, spec)
    return frame


def read_manifest(path):
    with Path(path).open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError("Feature manifest must be a JSON object.")
    return result


def _expected_manifest(spec, provenance):
    return {**spec.contract(), "provenance": provenance}


def load_verified_features(directory, spec, provenance, *, validator=None):
    """Verify manifest, file bytes and schema; return the stored features.

    provenance must be computed from current, trusted source/implementation files.
    This is not a cryptographic signature against intentional coordinated edits.
    """
    directory = Path(directory)
    manifest = read_manifest(directory / MANIFEST_FILE)
    path = directory / DATA_FILE
    expected = _expected_manifest(spec, provenance)
    if set(manifest) != set(expected) | {"artifact"}:
        raise ValueError("Unexpected manifest keys.")
    for key, value in expected.items():
        if manifest[key] != value:
            raise ValueError(f"Feature manifest mismatch: {key}")
    artifact = {"filename": DATA_FILE, **fingerprint(path)}
    if manifest["artifact"] != artifact:
        raise ValueError("Feature artifact checksum or size mismatch.")
    frame = read_parquet(path, spec)
    if validator is not None:
        validator(frame)
    if fingerprint(path) != {k: artifact[k] for k in ("bytes", "sha256")}:
        raise ValueError("Feature file changed during verification.")
    return frame, manifest


def store_or_verify(directory, spec, provenance_factory: Callable, *,
                    builder=None, validator=None, verify_only=False):
    """Build once, or verify existing artifacts without replacing them.

    Publish a verified pair by renaming a temporary directory on the same volume.
    A partial/corrupt/stale destination is an error, never an overwrite request.
    """
    directory = Path(directory)
    provenance = provenance_factory()
    if directory.exists() or directory.is_symlink():
        frame, manifest = load_verified_features(directory, spec, provenance,
                                                validator=validator)
        if provenance_factory() != provenance:
            raise ValueError("Provenance changed during verification.")
        return ("verified" if verify_only else "reused"), frame, manifest
    if verify_only:
        raise FileNotFoundError(f"No stored feature dataset: {directory}")
    if builder is None:
        raise ValueError("A builder is required for initial export.")
    frame = builder()
    validate_frame(frame, spec)
    if validator is not None:
        validator(frame)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".feature-stage-", dir=directory.parent) as temp:
        # Use a nested directory so TemporaryDirectory can clean up after rename.
        stage = Path(temp) / "artifact"
        stage.mkdir()
        path = stage / DATA_FILE
        write_parquet(frame, path, spec)
        manifest = {**_expected_manifest(spec, provenance),
                    "artifact": {"filename": DATA_FILE, **fingerprint(path)}}
        with (stage / MANIFEST_FILE).open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False, sort_keys=True)
            stream.write("\n")
        restored, checked_manifest = load_verified_features(stage, spec, provenance,
                                                          validator=validator)
        pd.testing.assert_frame_equal(frame, restored, check_exact=True,
                                      check_dtype=True, check_like=False)
        if provenance_factory() != provenance:
            raise ValueError("Provenance changed during generation.")
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(f"Destination appeared during export: {directory}")
        stage.rename(directory)
    return "created", restored, checked_manifest
