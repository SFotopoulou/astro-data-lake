"""Unit tests for target-list identity bridge helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def test_build_bridge_without_via() -> None:
    from data_lake.export.target_id_bridge import build_target_id_bridge

    identity = pa.table({
        "TARGETID": pa.array([11, 13], type=pa.int64()),
        "SURVEY": pa.array(["main", "sv3"], type=pa.string()),
    })
    bridge = build_target_id_bridge(
        np.array([11, 13], dtype=np.int64),
        identity,
    )
    assert bridge.column_names == ["_source_id", "TARGETID", "SURVEY"]
    assert bridge.column("_source_id").to_pylist() == [11, 13]
    assert bridge.column("TARGETID").to_pylist() == [11, 13]


def test_build_bridge_via_pairs_expands() -> None:
    from data_lake.export.target_id_bridge import build_target_id_bridge

    identity = pa.table({"TARGETID": pa.array([11, 12], type=pa.int64())})
    pairs = pa.table({
        "partner_id": pa.array([11, 12], type=pa.int64()),
        "extract_id": pa.array([101, 102], type=pa.int64()),
    })
    bridge = build_target_id_bridge(
        np.array([11, 12], dtype=np.int64),
        identity,
        via_pairs=pairs,
    )
    assert bridge.column("_source_id").to_pylist() == [101, 102]
    assert bridge.column("TARGETID").to_pylist() == [11, 12]


def test_attach_bridge_to_table_expands_rows() -> None:
    from data_lake.export.target_id_bridge import (
        attach_bridge_to_table,
        build_target_id_bridge,
    )

    extract = pa.table({
        "_source_id": pa.array([101], type=pa.int64()),
        "flux_g": pa.array([1.5], type=pa.float64()),
    })
    # Two partner targets map to the same extract source.
    identity = pa.table({"TARGETID": pa.array([11, 99], type=pa.int64())})
    pairs = pa.table({
        "partner_id": pa.array([11, 99], type=pa.int64()),
        "extract_id": pa.array([101, 101], type=pa.int64()),
    })
    bridge = build_target_id_bridge(
        np.array([11, 99], dtype=np.int64),
        identity,
        via_pairs=pairs,
    )
    merged = attach_bridge_to_table(extract, bridge, via_crossmatch=True)
    assert merged.num_rows == 2
    assert sorted(merged.column("TARGETID").to_pylist()) == [11, 99]
    assert merged.column("flux_g").to_pylist() == [1.5, 1.5]


def test_write_target_id_sidecar(tmp_path: Path) -> None:
    from data_lake.export.target_id_bridge import (
        build_target_id_bridge,
        target_id_sidecar_path,
        write_target_id_sidecar,
    )

    out = tmp_path / "subset.zarr"
    out.mkdir()
    bridge = build_target_id_bridge(
        np.array([1], dtype=np.int64),
        pa.table({"TARGETID": pa.array([1], type=pa.int64())}),
    )
    side = write_target_id_sidecar(out, bridge)
    assert side == target_id_sidecar_path(out)
    assert pq.read_table(side).column("TARGETID").to_pylist() == [1]


def _expanding_bridge() -> pa.Table:
    from data_lake.export.target_id_bridge import build_target_id_bridge

    identity = pa.table({
        "TARGETID": pa.array([11, 99, 7], type=pa.int64()),
        "flux_g": pa.array([0.0, 0.0, 0.0], type=pa.float64()),
    })
    pairs = pa.table({
        "partner_id": pa.array([11, 99, 7], type=pa.int64()),
        "extract_id": pa.array([101, 101, 102], type=pa.int64()),
    })
    return build_target_id_bridge(
        np.array([11, 99, 7], dtype=np.int64), identity, via_pairs=pairs,
    )


def _read_extract(path: Path) -> pa.Table:
    if path.suffix == ".parquet":
        return pq.read_table(path)
    if path.suffix == ".csv":
        import pyarrow.csv as pacsv

        return pacsv.read_csv(path)
    from astropy.table import Table

    from data_lake.ingest.fits_to_parquet import _astropy_table_to_arrow

    return _astropy_table_to_arrow(Table.read(path))


def _write_extract(path: Path) -> None:
    from data_lake.export.catalog_extract import write_catalog_extract

    write_catalog_extract(
        pa.table({
            "_source_id": pa.array([101, 102, 103], type=pa.int64()),
            "flux_g": pa.array([1.5, 2.5, 3.5], type=pa.float64()),
        }),
        path,
    )


@pytest.mark.parametrize("suffix", [".parquet", ".csv", ".fits"])
def test_apply_bridge_to_catalog_file(tmp_path: Path, suffix: str) -> None:
    from data_lake.export.target_id_bridge import apply_bridge_to_catalog_file

    out = tmp_path / f"extract{suffix}"
    _write_extract(out)
    path, n_rows, n_cols, attached = apply_bridge_to_catalog_file(
        out, _expanding_bridge(), via_crossmatch=True,
    )
    assert path == out
    assert (n_rows, n_cols) == (4, 4)
    assert attached == ("TARGETID", "target_flux_g")
    merged = _read_extract(out)
    rows = sorted(
        zip(
            merged.column("_source_id").to_pylist(),
            merged.column("TARGETID").to_pylist(),
            merged.column("flux_g").to_pylist(),
        ),
        key=lambda r: (r[0], r[1] if r[1] is not None else -1),
    )
    assert rows == [(101, 11, 1.5), (101, 99, 1.5), (102, 7, 2.5), (103, None, 3.5)]
    assert not list(tmp_path.glob(".*bridge-tmp"))


def test_apply_bridge_requires_join_key(tmp_path: Path) -> None:
    from data_lake.export.target_id_bridge import apply_bridge_to_catalog_file

    out = tmp_path / "extract.parquet"
    pq.write_table(pa.table({"flux_g": [1.0]}), out)
    with pytest.raises(ValueError, match="no _source_id join key"):
        apply_bridge_to_catalog_file(out, _expanding_bridge())
    assert pq.read_table(out).column_names == ["flux_g"]
