"""Storage contract, safe publication and real Parquet integration tests.

Lifecycle unit tests replace only the codec with an in-memory stand-in on disk.
Parquet tests exercise PyArrow directly and require the real dependency.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.preprocessing import feature_storage as storage
from ml.preprocessing import export_features as runner


@pytest.fixture
def spec():
    return storage.FeatureSpec(
        "feature-test", ("a", "b"), "2024-11-01T00:00:00+00:00",
        "2024-11-01T00:05:00+00:00", 6, 3, {"labels_included": False})


@pytest.fixture
def frame(spec):
    return pd.DataFrame({"open_time": pd.date_range(spec.first_ready,
                            periods=spec.rows, freq="min").astype(storage.TIME_DTYPE),
                         "a": np.array([0.0, 0.1, -0.2, 0.3]),
                         "b": np.array([1.5, 2.0, 3.0, 4.0])})


@pytest.fixture
def fake_codec(monkeypatch):
    # Pickle here is only a test double on trusted pytest temporary files.
    def write(frame, path, spec):
        frame.to_pickle(path)

    def read(path, spec):
        frame = pd.read_pickle(path)
        storage.validate_frame(frame, spec)
        return frame

    monkeypatch.setattr(storage, "write_parquet", write)
    monkeypatch.setattr(storage, "read_parquet", read)


def provenance():
    return {"source_files": {"train.parquet": {"sha256": "source", "bytes": 1}},
            "implementation_files": {"engine.py": {"sha256": "engine", "bytes": 2}},
            "runtime": {"python": "test"}}


def unexpected_builder():
    pytest.fail("Builder must not be called when verifying or reusing")


def test_fingerprint(tmp_path):
    file = tmp_path / "source"
    file.write_bytes(b"abc")
    assert storage.fingerprint(file) == {"bytes": 3,
                                          "sha256": hashlib.sha256(b"abc").hexdigest()}
    original = storage.fingerprint_files({"source": file})
    file.write_bytes(b"xyz")
    assert storage.fingerprint_files({"source": file}) != original


def test_contract(spec, frame):
    storage.validate_frame(frame, spec)
    contract = spec.contract()
    assert contract["rows"] == 4
    assert contract["warmup_excluded"] == 2
    assert contract["columns"] == ["open_time", "a", "b"]
    assert contract["dtypes"] == {"open_time": storage.TIME_DTYPE, "a": "float64", "b": "float64"}


@pytest.mark.parametrize("problem", ["column_order", "extra_column", "row_count", "index",
                                    "wrong_dtype", "missing_value", "infinite_value", "naive_time",
                                    "wrong_precision", "duplicate_time", "shifted_time", "off_minute"])
def test_invalid_frame(spec, frame, problem):
    if problem == "column_order":
        frame = frame[["open_time", "b", "a"]]
    elif problem == "extra_column":
        frame["label_id"] = 1
    elif problem == "row_count":
        frame = frame.iloc[:-1]
    elif problem == "index":
        frame.index += 1
    elif problem == "wrong_dtype":
        frame["a"] = frame["a"].astype("float32")
    elif problem == "missing_value":
        frame.loc[0, "a"] = np.nan
    elif problem == "infinite_value":
        frame.loc[0, "a"] = np.inf
    elif problem == "naive_time":
        frame["open_time"] = frame["open_time"].dt.tz_localize(None)
    elif problem == "wrong_precision":
        frame["open_time"] = frame["open_time"].astype("datetime64[ns, UTC]")
    elif problem == "duplicate_time":
        frame.loc[1, "open_time"] = frame.loc[0, "open_time"]
    elif problem == "shifted_time":
        frame["open_time"] += pd.Timedelta(minutes=1)
    else:
        frame.loc[1, "open_time"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError):
        storage.validate_frame(frame, spec)


def test_create_reuse_verify(tmp_path, spec, frame, fake_codec):
    target = tmp_path / "train"
    status, actual, manifest = storage.store_or_verify(target, spec, provenance,
                                                        builder=lambda: frame)
    assert status == "created"
    pd.testing.assert_frame_equal(actual, frame, check_exact=True)
    assert manifest["artifact"]["sha256"] == storage.fingerprint(target / storage.DATA_FILE)["sha256"]
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in target.iterdir()}
    for verify_only, expected in [(False, "reused"), (True, "verified")]:
        status, actual, _ = storage.store_or_verify(target, spec, provenance,
                                                   builder=unexpected_builder, verify_only=verify_only)
        assert status == expected
        pd.testing.assert_frame_equal(actual, frame, check_exact=True)
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in target.iterdir()}


def test_verify_missing_is_read_only(tmp_path, spec):
    target = tmp_path / "missing" / "train"
    with pytest.raises(FileNotFoundError):
        storage.store_or_verify(target, spec, provenance, builder=unexpected_builder, verify_only=True)
    assert not target.parent.exists()


def test_corruption_rejected(tmp_path, spec, frame, fake_codec):
    target = tmp_path / "train"
    storage.store_or_verify(target, spec, provenance, builder=lambda: frame)
    data = target / storage.DATA_FILE
    data.write_bytes(data.read_bytes() + b"bad")
    bad = data.read_bytes()
    with pytest.raises(ValueError, match="checksum"):
        storage.store_or_verify(target, spec, provenance, builder=unexpected_builder)
    assert data.read_bytes() == bad


@pytest.mark.parametrize("key", ["source_files", "implementation_files", "runtime"])
def test_changed_provenance_rejected(tmp_path, spec, frame, fake_codec, key):
    target = tmp_path / "train"
    storage.store_or_verify(target, spec, provenance, builder=lambda: frame)
    changed = provenance()
    changed[key] = {"changed": True}
    with pytest.raises(ValueError, match="provenance"):
        storage.store_or_verify(target, spec, lambda: changed, builder=unexpected_builder)


def test_manifest_mismatch_rejected(tmp_path, spec, frame, fake_codec):
    target = tmp_path / "train"
    storage.store_or_verify(target, spec, provenance, builder=lambda: frame)
    path = target / storage.MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["rows"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="rows"):
        storage.store_or_verify(target, spec, provenance, builder=unexpected_builder)


def test_partial_destination_rejected(tmp_path, spec):
    target = tmp_path / "train"
    target.mkdir()
    with pytest.raises(FileNotFoundError):
        storage.store_or_verify(target, spec, provenance, builder=unexpected_builder)
    assert list(target.iterdir()) == []


def test_roundtrip_failure_never_publishes(tmp_path, spec, frame, fake_codec, monkeypatch):
    target = tmp_path / "train"
    original_read = storage.read_parquet

    def altered_read(path, spec):
        result = original_read(path, spec)
        result.loc[0, "a"] += 0.001
        return result

    monkeypatch.setattr(storage, "read_parquet", altered_read)
    with pytest.raises(AssertionError):
        storage.store_or_verify(target, spec, provenance, builder=lambda: frame)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_provenance_race_never_publishes(tmp_path, spec, frame, fake_codec):
    target = tmp_path / "train"
    snapshots = iter([provenance(), {"changed": True}])
    with pytest.raises(ValueError, match="changed during generation"):
        storage.store_or_verify(target, spec, lambda: next(snapshots), builder=lambda: frame)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_training_source_whitelist(tmp_path):
    paths = runner.training_paths(tmp_path)
    assert len(paths) == 17
    assert next(iter(paths)) == "candles_2024-11.parquet"
    assert list(paths)[-1] == "candles_2026-03.parquet"
    assert "candles_2026-04.parquet" not in paths
    assert sum(pd.Period(m, freq="M").days_in_month * 1440 for m in runner.MONTHS) == runner.SOURCE_ROWS
    assert len(runner.FROZEN_COLUMNS) == len(set(runner.FROZEN_COLUMNS)) == 28


def test_monthly_source_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "MONTHS", ("2024-11",))
    monkeypatch.setattr(runner, "SOURCE_ROWS", 30 * 1440)
    count = runner.SOURCE_ROWS
    source = pd.DataFrame({"open_time": pd.date_range("2024-11-01", periods=count,
                         freq="min", tz="UTC").astype(storage.TIME_DTYPE),
                         **{name: np.ones(count) for name in runner.SOURCE_COLUMNS[1:]}})
    calls = []

    def read(path, engine, columns):
        calls.append(Path(path).name)
        assert tuple(columns) == runner.SOURCE_COLUMNS
        return source.copy()

    monkeypatch.setattr(pd, "read_parquet", read)
    result = runner.load_source(runner.training_paths(tmp_path))
    assert len(result) == count
    assert calls == ["candles_2024-11.parquet"]
    source.loc[100, "open_time"] = source.loc[99, "open_time"]
    with pytest.raises(ValueError, match="continuity"):
        runner.load_source(runner.training_paths(tmp_path))


def test_real_parquet_roundtrip(tmp_path, spec, frame):
    pytest.importorskip("pyarrow")
    target = tmp_path / "train"
    status, actual, manifest = storage.store_or_verify(target, spec, provenance,
                                                        builder=lambda: frame)
    assert status == "created"
    pd.testing.assert_frame_equal(actual, frame, check_exact=True)
    assert manifest["compression"] == "zstd"
    status, actual, _ = storage.store_or_verify(target, spec, provenance, verify_only=True)
    assert status == "verified"
    pd.testing.assert_frame_equal(actual, frame, check_exact=True)


def test_real_parquet_wrong_physical_type(tmp_path, spec, frame):
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq
    frame["a"] = frame["a"].astype("float32")
    path = tmp_path / "wrong.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="zstd")
    with pytest.raises(ValueError, match="physical schema"):
        storage.read_parquet(path, spec)


def test_real_parquet_wrong_compression(tmp_path, spec, frame):
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = tmp_path / "wrong.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="snappy")
    with pytest.raises(ValueError, match="compression"):
        storage.read_parquet(path, spec)
