"""3W data loader — real parquet instances, with a synthetic fallback.

The loader normalises real 3W parquet instances to our schema (timestamp column,
the 8 sensors, the class label), tolerating the real-data realities the synthetic
fixture lacks: a datetime index, missing sensor columns, and NaN sensor/label
values. load_or_synthetic falls back to the generator when data/raw is empty, so
the app and tests run with or without the multi-GB download.
"""
import numpy as np
import pandas as pd
import pytest

from ops_pred.case_a_wells.schema import (
    LABEL_COL,
    REQUIRED_COLUMNS,
    SENSORS,
    TIMESTAMP,
    validate_columns,
)
from ops_pred.case_a_wells.data import (
    data_source,
    find_instances,
    is_real_data_available,
    load_instance,
    load_instances,
    load_or_synthetic,
)


def _write_fake_3w(root, cls, n=30, missing_sensor=None, nan_label_rows=(),
                   label_column=LABEL_COL, name="inst.parquet"):
    """Write a 3W-like parquet: datetime index named 'timestamp', sensors, class."""
    idx = pd.date_range("2024-01-01", periods=n, freq="s")
    rng = np.random.default_rng(0)
    data = {s: rng.normal(size=n) for s in SENSORS if s != missing_sensor}
    df = pd.DataFrame(data, index=idx)
    df.index.name = TIMESTAMP
    labels = [float(cls)] * n
    for r in nan_label_rows:
        labels[r] = np.nan
    df[label_column] = labels
    folder = root / str(cls)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    df.to_parquet(path)
    return path


# ------------------------------------------------------------------- discovery
def test_find_instances_globs_parquet(tmp_path):
    _write_fake_3w(tmp_path, 3, name="a.parquet")
    _write_fake_3w(tmp_path, 4, name="b.parquet")
    found = find_instances(tmp_path)
    assert len(found) == 2
    assert all(str(p).endswith(".parquet") for p in found)


def test_find_instances_empty_for_missing_root(tmp_path):
    assert find_instances(tmp_path / "nope") == []


def test_is_real_data_available(tmp_path):
    assert is_real_data_available(tmp_path) is False
    _write_fake_3w(tmp_path, 3)
    assert is_real_data_available(tmp_path) is True


def test_data_source_reflects_availability(tmp_path):
    assert data_source(tmp_path) == "synthetic"
    _write_fake_3w(tmp_path, 3)
    assert data_source(tmp_path) == "real"


# ----------------------------------------------------------- normalisation
def test_load_instance_conforms_to_schema(tmp_path):
    path = _write_fake_3w(tmp_path, 3, n=20)
    df = load_instance(path)
    assert list(df.columns) == list(REQUIRED_COLUMNS)
    validate_columns(df.columns)
    assert df[TIMESTAMP].is_monotonic_increasing


def test_load_instance_fills_missing_sensor_with_nan(tmp_path):
    path = _write_fake_3w(tmp_path, 3, missing_sensor="QGL")
    df = load_instance(path)
    assert "QGL" in df.columns
    assert df["QGL"].isna().all()


def test_load_instance_drops_nan_label_rows(tmp_path):
    path = _write_fake_3w(tmp_path, 3, n=10, nan_label_rows=(2, 5))
    df = load_instance(path, dropna_labels=True)
    assert len(df) == 8
    assert df[LABEL_COL].notna().all()
    assert df[LABEL_COL].dtype.kind == "i"  # coerced to int once clean


def test_load_instance_handles_label_as_index(tmp_path):
    # a parquet where timestamp is a column but `class` is the (named) index
    n = 10
    df = pd.DataFrame({
        TIMESTAMP: pd.date_range("2024-01-01", periods=n, freq="s"),
        **{s: np.arange(n, dtype=float) for s in SENSORS},
    }).set_index(pd.Index([3] * n, name=LABEL_COL))
    path = tmp_path / "label_idx.parquet"
    df.to_parquet(path)
    out = load_instance(path)
    assert list(out.columns) == list(REQUIRED_COLUMNS)
    assert (out[LABEL_COL] == 3).all()


def test_load_instance_renames_label_column(tmp_path):
    path = _write_fake_3w(tmp_path, 6, label_column="label")
    df = load_instance(path, label_column="label")
    assert LABEL_COL in df.columns
    assert (df[LABEL_COL] == 6).all()


# --------------------------------------------------------------- bulk loading
def test_load_instances_respects_limit(tmp_path):
    for i in range(4):
        _write_fake_3w(tmp_path, 3, name=f"i{i}.parquet")
    assert len(load_instances(tmp_path, limit=2)) == 2


def test_load_instances_filters_by_class(tmp_path):
    _write_fake_3w(tmp_path, 3, name="a.parquet")
    _write_fake_3w(tmp_path, 7, name="b.parquet")
    frames = load_instances(tmp_path, classes=[7])
    assert len(frames) == 1
    assert (frames[0][LABEL_COL] == 7).all()


# ------------------------------------------------------------ synthetic fallback
def test_load_or_synthetic_falls_back_when_empty(tmp_path):
    frames = load_or_synthetic(tmp_path / "empty")
    assert len(frames) >= 1
    for f in frames:
        assert list(f.columns) == list(REQUIRED_COLUMNS)
        validate_columns(f.columns)


def test_load_or_synthetic_uses_real_when_present(tmp_path):
    _write_fake_3w(tmp_path, 3, name="only.parquet")
    frames = load_or_synthetic(tmp_path)
    # exactly the one real instance, not the (multi-frame) synthetic default
    assert len(frames) == 1
    assert list(frames[0].columns) == list(REQUIRED_COLUMNS)
