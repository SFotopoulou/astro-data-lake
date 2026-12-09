"""
Tests for update_catalog_indices: resolve_link_id_column, update_index_column,
and build_index_map_from_zarr.

Key cases covered:
  - catalog with TARGETID (DESI-style) – the main production bug
  - catalog with sequential source_id (regression guard)
  - update_index_column uses the correct column from catalog_info.json
  - zero-match warning path (wrong survey name)
  - build_index_map_from_zarr reconstructs the mapping from Zarr on disk
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.io import fits


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_mini_catalog(
    catalog_root: Path,
    survey_name: str,
    id_col: str,
    ids: list[int],
    ra: list[float],
    dec: list[float],
    healpix_order: int = 5,
    link_id_mode: str | None = None,
) -> None:
    """Write a minimal HEALPix-partitioned Parquet catalog for testing."""
    from data_lake.ingest.fits_to_parquet import (
        LAKE_JOIN_ID_COLUMN,
        assign_healpix,
        healpix_dir,
        _ZSTD_LEVEL,
    )

    ids_arr = np.array(ids, dtype=np.int64)
    ra_arr = np.array(ra, dtype=np.float64)
    dec_arr = np.array(dec, dtype=np.float64)
    pix_arr = assign_healpix(ra_arr, dec_arr, healpix_order)
    hp_col = f"_healpix_order{healpix_order}"

    cols: dict = {
        LAKE_JOIN_ID_COLUMN: pa.array(ids_arr, type=pa.int64()),
        "ra": pa.array(ra_arr, type=pa.float64()),
        "dec": pa.array(dec_arr, type=pa.float64()),
        hp_col: pa.array(pix_arr, type=pa.int64()),
        "_cutout_index": pa.array(np.full(len(ids), -1, dtype=np.int64), type=pa.int64()),
        "_spectrum_index": pa.array(np.full(len(ids), -1, dtype=np.int64), type=pa.int64()),
    }
    if id_col != LAKE_JOIN_ID_COLUMN:
        cols[id_col] = pa.array(ids_arr, type=pa.int64())
    table = pa.table(cols)

    survey_dir = catalog_root / "catalogs" / survey_name
    unique_pixels = np.unique(pix_arr)
    for npix in unique_pixels.tolist():
        mask = pix_arr == npix
        tile_table = table.filter(pa.array(mask))
        tile_dir = survey_dir / healpix_dir(healpix_order, int(npix))
        tile_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            tile_table,
            str(tile_dir / f"Npix={int(npix)}.parquet"),
            compression="zstd",
            compression_level=_ZSTD_LEVEL,
        )

    sid_mode = link_id_mode or (
        f"column:{id_col}" if id_col != LAKE_JOIN_ID_COLUMN else "sequential"
    )
    info = {
        "catalog_name": survey_name,
        "healpix_order": healpix_order,
        "ra_column": "ra",
        "dec_column": "dec",
        "link_id_mode": sid_mode,
        "link_id_column": LAKE_JOIN_ID_COLUMN,
    }
    if id_col != LAKE_JOIN_ID_COLUMN:
        info["native_id_column"] = id_col
    with open(survey_dir / "catalog_info.json", "w") as fh:
        json.dump(info, fh)


def _write_mini_spectra_zarr(
    lake_root: Path,
    survey_name: str,
    ids: list[int],
    ra: list[float],
    dec: list[float],
    healpix_order: int = 5,
) -> dict[int, int]:
    """Write synthetic Zarr spectrum tiles and return the expected index_map."""
    import zarr
    from data_lake.ingest.fits_to_parquet import assign_healpix, healpix_dir
    from data_lake.ingest.zarr_ids import create_zarr_join_array, zarr_join_array

    ids_arr = np.array(ids, dtype=np.int64)
    ra_arr = np.array(ra, dtype=np.float64)
    dec_arr = np.array(dec, dtype=np.float64)
    pix_arr = assign_healpix(ra_arr, dec_arr, healpix_order)

    survey_root = lake_root / "spectra" / survey_name
    index_map: dict[int, int] = {}
    tile_buffers: dict[int, list[int]] = {}
    for sid, npix in zip(ids_arr.tolist(), pix_arr.tolist()):
        tile_buffers.setdefault(npix, []).append(sid)

    for npix, tile_ids in tile_buffers.items():
        tile_dir = survey_root / healpix_dir(healpix_order, int(npix))
        tile_dir.mkdir(parents=True, exist_ok=True)
        tile_path = tile_dir / f"Npix={int(npix)}.zarr"
        store = zarr.storage.LocalStore(str(tile_path))
        root = zarr.open_group(store=store, mode="w", zarr_format=3)
        create_zarr_join_array(root, shape=(0,), chunks=(4096,), dtype=np.int64, fill_value=-1)
        zarr_join_array(root).append(np.array(tile_ids, dtype=np.int64))
        for local_i, sid in enumerate(tile_ids):
            index_map[sid] = local_i

    return index_map


# ---------------------------------------------------------------------------
# resolve_link_id_column
# ---------------------------------------------------------------------------

class TestNormalizeObjectId:
    def test_int_and_numpy_int64(self) -> None:
        from data_lake.ingest.fits_to_parquet import normalize_object_id

        assert normalize_object_id(39627658462934656) == 39627658462934656
        assert normalize_object_id(np.int64(39627658462934656)) == 39627658462934656

    def test_string_digits(self) -> None:
        from data_lake.ingest.fits_to_parquet import normalize_object_id

        assert normalize_object_id("39627658462934656") == 39627658462934656

    def test_alphanumeric_label_hashed(self) -> None:
        from data_lake.ingest.fits_to_parquet import (
            normalize_object_id,
            stable_object_id_from_string,
        )

        label = "J000000.00-314627.5"
        h = stable_object_id_from_string(label)
        assert normalize_object_id(label) == h
        assert normalize_object_id(label) == normalize_object_id(label)

    def test_float_rejected(self) -> None:
        from data_lake.ingest.fits_to_parquet import normalize_object_id

        with pytest.raises(ValueError, match="floating-point"):
            normalize_object_id(39627658462934656.0)

    def test_none_rejected(self) -> None:
        from data_lake.ingest.fits_to_parquet import normalize_object_id

        with pytest.raises(ValueError, match="None"):
            normalize_object_id(None)

    def test_sdss_uint64_range_objid(self) -> None:
        from data_lake.ingest.fits_to_parquet import (
            cast_object_id_column_to_int64,
            normalize_object_id,
            storage_int64_from_integer,
        )

        v = 9223372435012999168
        expected = int(np.int64(np.uint64(v)))
        assert storage_int64_from_integer(v) == expected
        assert normalize_object_id(str(v)) == expected
        assert normalize_object_id(np.uint64(v)) == expected
        col = pa.array([v], type=pa.uint64())
        assert cast_object_id_column_to_int64(col).to_pylist() == [expected]


class TestResolveSourceIdColumn:
    def test_targetid_catalog(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN, resolve_link_id_column

        info = {"link_id_mode": "column:TARGETID", "link_id_column": LAKE_JOIN_ID_COLUMN}
        (tmp_path / "catalog_info.json").write_text(json.dumps(info))
        assert resolve_link_id_column(tmp_path) == LAKE_JOIN_ID_COLUMN

    def test_sequential_catalog(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN, resolve_link_id_column

        info = {"link_id_mode": "sequential", "link_id_column": LAKE_JOIN_ID_COLUMN}
        (tmp_path / "catalog_info.json").write_text(json.dumps(info))
        assert resolve_link_id_column(tmp_path) == LAKE_JOIN_ID_COLUMN

    def test_missing_info_file_defaults_to_source_id(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN, resolve_link_id_column

        assert resolve_link_id_column(tmp_path) == LAKE_JOIN_ID_COLUMN

    def test_arbitrary_column_name(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN, resolve_link_id_column

        info = {
            "link_id_mode": "column:OBJ_ID",
            "link_id_column": LAKE_JOIN_ID_COLUMN,
            "native_id_column": "OBJ_ID",
        }
        (tmp_path / "catalog_info.json").write_text(json.dumps(info))
        assert resolve_link_id_column(tmp_path) == LAKE_JOIN_ID_COLUMN

    def test_schema_fallback_targetid_when_info_says_sequential(self, tmp_path: Path) -> None:
        """Tiles with TARGETID + _source_id resolve to the lake join column."""
        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN, resolve_link_id_column

        info = {"link_id_mode": "sequential"}
        (tmp_path / "catalog_info.json").write_text(json.dumps(info))
        schema_names = [
            "TARGETID", LAKE_JOIN_ID_COLUMN, "ra", "dec",
            "_healpix_order5", "_spectrum_index",
        ]
        assert resolve_link_id_column(tmp_path, schema_names=schema_names) == LAKE_JOIN_ID_COLUMN

    def test_schema_fallback_id_when_info_says_sequential(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN, resolve_link_id_column

        info = {"link_id_mode": "sequential", "link_id_column": "source_id"}
        (tmp_path / "catalog_info.json").write_text(json.dumps(info))
        schema_names = ["id", LAKE_JOIN_ID_COLUMN, "ALPHA_J2000", "DELTA_J2000", "_healpix_order5"]
        assert resolve_link_id_column(tmp_path, schema_names=schema_names) == LAKE_JOIN_ID_COLUMN

    def test_recorded_link_id_column_in_info(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN, resolve_link_id_column

        info = {
            "link_id_mode": "column:id",
            "link_id_column": LAKE_JOIN_ID_COLUMN,
            "native_id_column": "id",
        }
        (tmp_path / "catalog_info.json").write_text(json.dumps(info))
        schema_names = ["id", LAKE_JOIN_ID_COLUMN, "ra", "dec"]
        assert resolve_link_id_column(tmp_path, schema_names=schema_names) == LAKE_JOIN_ID_COLUMN


# ---------------------------------------------------------------------------
# update_index_column – TARGETID catalog (the production bug)
# ---------------------------------------------------------------------------

class TestUpdateIndexColumnTargetId:
    def test_patches_spectrum_index_via_targetid(self, tmp_path: Path) -> None:
        """update_index_column must update _spectrum_index when ID col is TARGETID."""
        from data_lake.ingest.update_catalog_indices import update_index_column

        ids = [1_000_001, 1_000_002, 1_000_003]
        ra = [10.0, 20.0, 30.0]
        dec = [5.0, -5.0, 15.0]
        _write_mini_catalog(tmp_path, "desi_test", "TARGETID", ids, ra, dec)

        index_map = {ids[0]: 0, ids[1]: 1, ids[2]: 2}
        n_modified = update_index_column(
            lake_root=tmp_path,
            survey_name="desi_test",
            source_id_to_index=index_map,
            kind="spectrum",
        )
        assert n_modified > 0

        # Verify the written values (read each file directly to avoid Hive partition discovery)
        tiles = list((tmp_path / "catalogs" / "desi_test").rglob("Npix=*.parquet"))
        merged = pa.concat_tables([pq.ParquetFile(str(t)).read() for t in tiles])
        targetids = merged.column("TARGETID").to_pylist()
        spec_idx = merged.column("_spectrum_index").to_pylist()
        for tid, expected_idx in index_map.items():
            row_i = targetids.index(tid)
            assert spec_idx[row_i] == expected_idx, (
                f"TARGETID={tid}: expected _spectrum_index={expected_idx}, "
                f"got {spec_idx[row_i]}"
            )

    def test_patches_cutout_index_via_targetid(self, tmp_path: Path) -> None:
        from data_lake.ingest.update_catalog_indices import update_index_column

        ids = [2_000_001, 2_000_002]
        ra = [45.0, 90.0]
        dec = [10.0, -10.0]
        _write_mini_catalog(tmp_path, "survey_cut", "TARGETID", ids, ra, dec)

        index_map = {ids[0]: 7, ids[1]: 3}
        n_modified = update_index_column(
            lake_root=tmp_path,
            survey_name="survey_cut",
            source_id_to_index=index_map,
            kind="cutout",
        )
        assert n_modified > 0

        tiles = list((tmp_path / "catalogs" / "survey_cut").rglob("Npix=*.parquet"))
        merged = pa.concat_tables([pq.ParquetFile(str(t)).read() for t in tiles])
        targetids = merged.column("TARGETID").to_pylist()
        cut_idx = merged.column("_cutout_index").to_pylist()
        for tid, expected_idx in index_map.items():
            row_i = targetids.index(tid)
            assert cut_idx[row_i] == expected_idx


# ---------------------------------------------------------------------------
# update_index_column – sequential source_id catalog (regression guard)
# ---------------------------------------------------------------------------

class TestUpdateIndexColumnSourceId:
    def test_patches_via_link_id_column(self, tmp_path: Path) -> None:
        from data_lake.ingest.update_catalog_indices import update_index_column

        ids = [0, 1, 2, 3]
        ra = [5.0, 15.0, 25.0, 35.0]
        dec = [0.0, 0.0, 0.0, 0.0]
        _write_mini_catalog(
            tmp_path, "seq_survey", "source_id", ids, ra, dec,
            link_id_mode="sequential",
        )

        index_map = {0: 10, 2: 20}
        n_modified = update_index_column(
            lake_root=tmp_path,
            survey_name="seq_survey",
            source_id_to_index=index_map,
            kind="spectrum",
        )
        assert n_modified > 0

        tiles = list((tmp_path / "catalogs" / "seq_survey").rglob("Npix=*.parquet"))
        merged = pa.concat_tables([pq.ParquetFile(str(t)).read() for t in tiles])
        sids = merged.column("source_id").to_pylist()
        spec_idx = merged.column("_spectrum_index").to_pylist()
        assert spec_idx[sids.index(0)] == 10
        assert spec_idx[sids.index(2)] == 20
        assert spec_idx[sids.index(1)] == -1
        assert spec_idx[sids.index(3)] == -1

    def test_no_match_returns_zero_and_warns(self, tmp_path: Path, caplog) -> None:
        """When no tiles match, n_modified==0 and a warning is emitted."""
        import logging
        from data_lake.ingest.update_catalog_indices import update_index_column

        ids = [0, 1]
        ra = [5.0, 15.0]
        dec = [0.0, 0.0]
        _write_mini_catalog(
            tmp_path, "seq_survey", "source_id", ids, ra, dec,
            link_id_mode="sequential",
        )

        # IDs that don't exist in the catalog
        index_map = {9999: 0, 8888: 1}
        with caplog.at_level(logging.WARNING):
            n_modified = update_index_column(
                lake_root=tmp_path,
                survey_name="seq_survey",
                source_id_to_index=index_map,
                kind="spectrum",
            )
        assert n_modified == 0
        assert any("No catalog tiles were modified" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# build_index_map_from_zarr + update roundtrip
# ---------------------------------------------------------------------------

class TestUpdateIndexFromZarrTiles:
    def test_patches_catalog_without_full_index_map(self, tmp_path: Path) -> None:
        """Per-tile Zarr scan patches catalog without a global source_id dict."""
        from data_lake.ingest.update_catalog_indices import (
            update_index_column_from_zarr_tiles,
        )

        ids = [5_000_001, 5_000_002, 5_000_003]
        ra = [50.0, 60.0, 70.0]
        dec = [20.0, -20.0, 5.0]
        _write_mini_catalog(tmp_path, "desi_tile_patch", "TARGETID", ids, ra, dec)
        _write_mini_spectra_zarr(tmp_path, "desi_tile_patch", ids, ra, dec)

        n_modified = update_index_column_from_zarr_tiles(
            lake_root=tmp_path,
            survey_name="desi_tile_patch",
            kind="spectrum",
        )
        assert n_modified > 0

        tiles = list((tmp_path / "catalogs" / "desi_tile_patch").rglob("Npix=*.parquet"))
        merged = pa.concat_tables([pq.ParquetFile(str(t)).read() for t in tiles])
        spec_idx = merged.column("_spectrum_index").to_pylist()
        assert all(v >= 0 for v in spec_idx)

    def test_rebuild_uses_catalog_info_healpix_order(self, tmp_path: Path) -> None:
        """Rebuild reads healpix_order from catalog_info.json when --healpix-order omitted."""
        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN
        from data_lake.ingest.update_catalog_indices import (
            update_index_column_from_zarr_tiles,
        )

        ids = [5_000_001, 5_000_002]
        ra = [50.0, 60.0]
        dec = [20.0, -20.0]
        _write_mini_catalog(
            tmp_path, "zcosmos_like", LAKE_JOIN_ID_COLUMN, ids, ra, dec, healpix_order=1,
        )
        _write_mini_spectra_zarr(tmp_path, "zcosmos_like", ids, ra, dec, healpix_order=1)

        n_modified = update_index_column_from_zarr_tiles(
            lake_root=tmp_path,
            survey_name="zcosmos_like",
            kind="spectrum",
            healpix_order=None,
        )
        assert n_modified > 0

        tiles = list((tmp_path / "catalogs" / "zcosmos_like").rglob("Npix=*.parquet"))
        merged = pa.concat_tables([pq.ParquetFile(str(t)).read() for t in tiles])
        assert all(v >= 0 for v in merged.column("_spectrum_index").to_pylist())

    def test_rebuild_rglob_fallback(self, tmp_path: Path) -> None:
        """Catalog tile found via rglob when not under expected Norder/Dir path."""
        from data_lake.ingest.fits_to_parquet import (
            LAKE_JOIN_ID_COLUMN,
            assign_healpix,
            healpix_dir,
        )
        from data_lake.ingest.update_catalog_indices import (
            update_index_column_from_zarr_tiles,
        )

        ids = [7_000_001]
        ra = [120.0]
        dec = [45.0]
        healpix_order = 1
        npix = int(assign_healpix(np.array(ra), np.array(dec), healpix_order)[0])
        _write_mini_catalog(
            tmp_path, "rglob_survey", LAKE_JOIN_ID_COLUMN, ids, ra, dec, healpix_order=healpix_order,
        )
        _write_mini_spectra_zarr(tmp_path, "rglob_survey", ids, ra, dec, healpix_order=healpix_order)

        # Move catalog tile off canonical HATS path (rglob must still find it).
        cat_root = tmp_path / "catalogs" / "rglob_survey"
        canonical = cat_root / healpix_dir(healpix_order, npix) / f"Npix={npix}.parquet"
        alt = cat_root / "legacy_layout" / f"Npix={npix}.parquet"
        alt.parent.mkdir(parents=True)
        alt.write_bytes(canonical.read_bytes())
        canonical.unlink()
        canonical.parent.rmdir()
        canonical.parent.parent.rmdir()

        n_modified = update_index_column_from_zarr_tiles(
            lake_root=tmp_path,
            survey_name="rglob_survey",
            kind="spectrum",
            healpix_order=None,
        )
        assert n_modified == 1
        tbl = pq.ParquetFile(alt).read()
        assert tbl.column("_spectrum_index").to_pylist() == [0]

    def test_rebuild_clears_stale_indices_not_in_zarr(self, tmp_path: Path) -> None:
        """Stale _spectrum_index values must be reset when ID is absent from Zarr."""
        from data_lake.ingest.fits_to_parquet import (
            LAKE_JOIN_ID_COLUMN,
            assign_healpix,
            healpix_dir,
            _ZSTD_LEVEL,
        )
        from data_lake.ingest.update_catalog_indices import (
            update_index_column_from_zarr_tiles,
        )

        healpix_order = 5
        ra = [50.0, 50.0, 50.0]
        dec = [20.0, 20.0, 20.0]
        npix = int(assign_healpix(np.array(ra), np.array(dec), healpix_order)[0])
        in_zarr = 5_000_001
        only_catalog = 5_000_099
        ghost = 5_000_088

        cols = {
            LAKE_JOIN_ID_COLUMN: pa.array([in_zarr, only_catalog, ghost], type=pa.int64()),
            "ra": pa.array(ra, type=pa.float64()),
            "dec": pa.array(dec, type=pa.float64()),
            f"_healpix_order{healpix_order}": pa.array([npix] * 3, type=pa.int64()),
            "_spectrum_index": pa.array([21_011, 76_10, -1], type=pa.int64()),
        }
        survey = "stale_clear"
        tile_dir = tmp_path / "catalogs" / survey / healpix_dir(healpix_order, npix)
        tile_dir.mkdir(parents=True)
        pq.write_table(
            pa.table(cols),
            str(tile_dir / f"Npix={npix}.parquet"),
            compression="zstd",
            compression_level=_ZSTD_LEVEL,
        )
        (tmp_path / "catalogs" / survey / "catalog_info.json").write_text(
            json.dumps({
                "healpix_order": healpix_order,
                "link_id_column": LAKE_JOIN_ID_COLUMN,
                "link_id_mode": "sequential",
                "ra_column": "ra",
                "dec_column": "dec",
            })
        )
        _write_mini_spectra_zarr(tmp_path, survey, [in_zarr], ra[:1], dec[:1], healpix_order=healpix_order)

        n_modified = update_index_column_from_zarr_tiles(
            lake_root=tmp_path,
            survey_name=survey,
            kind="spectrum",
        )
        assert n_modified == 1
        idx = pq.ParquetFile(tile_dir / f"Npix={npix}.parquet").read().column(
            "_spectrum_index"
        ).to_pylist()
        assert idx == [0, -1, -1]

    def test_rebuild_warns_missing_catalog_tile(self, tmp_path: Path, caplog) -> None:
        import logging

        from data_lake.ingest.update_catalog_indices import (
            update_index_column_from_zarr_tiles,
        )

        caplog.set_level(logging.WARNING)
        ids = [8_000_001]
        _write_mini_spectra_zarr(tmp_path, "no_cat", ids, [10.0], [0.0], healpix_order=5)
        cat_root = tmp_path / "catalogs" / "no_cat"
        cat_root.mkdir(parents=True)
        (cat_root / "catalog_info.json").write_text(json.dumps({"healpix_order": 5}))

        n_modified = update_index_column_from_zarr_tiles(
            lake_root=tmp_path,
            survey_name="no_cat",
            kind="spectrum",
            healpix_order=None,
        )
        assert n_modified == 0
        assert any(
            "No catalog tiles were modified" in r.message
            or "no catalog rows matched" in r.message
            or "no catalog tile" in r.message
            for r in caplog.records
        )


    def test_mixed_order_patches_across_different_npix(self, tmp_path: Path) -> None:
        """Catalog at healpix_order=5, spectra at healpix_order=1 — Zarr Npix differs from catalog Npix.

        After rebuild, catalog rows should have _spectrum_npix set to the Zarr
        tile pixel and _spectrum_index set to the local row index.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN
        from data_lake.ingest.update_catalog_indices import (
            update_index_column_from_zarr_tiles,
        )

        cat_order = 5
        spec_order = 1
        survey = "mixed_order"

        ids = [9_000_001, 9_000_002]
        ra = [50.0, 50.5]
        dec = [20.0, 20.5]

        # Build catalog tiles at healpix_order=5.
        _write_mini_catalog(tmp_path, survey, LAKE_JOIN_ID_COLUMN, ids, ra, dec, healpix_order=cat_order)

        # Build spectrum Zarr at healpix_order=1 (all fall in same coarse tile).
        _write_mini_spectra_zarr(tmp_path, survey, ids, ra, dec, healpix_order=spec_order)

        n_modified = update_index_column_from_zarr_tiles(
            lake_root=tmp_path,
            survey_name=survey,
            kind="spectrum",
        )
        assert n_modified > 0

        tiles = sorted((tmp_path / "catalogs" / survey).rglob("Npix=*.parquet"))
        merged = pa.concat_tables([pq.ParquetFile(str(t)).read() for t in tiles])
        spec_idx = merged.column("_spectrum_index").to_pylist()
        spec_npix = merged.column("_spectrum_npix").to_pylist()

        assert all(v >= 0 for v in spec_idx), f"Unlinked _spectrum_index: {spec_idx}"
        assert all(v >= 0 for v in spec_npix), f"Unset _spectrum_npix: {spec_npix}"
        # All rows in this survey map to the same Zarr tile (coarse healpix_order=1).
        assert len(set(spec_npix)) == 1, "Expected all rows in one Zarr tile"

    def test_parallel_matches_serial(self, tmp_path: Path) -> None:
        """n_workers=2 must produce the same patched catalog as n_workers=1."""
        from data_lake.ingest.update_catalog_indices import (
            update_index_column_from_zarr_tiles,
        )

        ids = [5_000_001, 5_000_002, 5_000_003]
        ra = [50.0, 60.0, 70.0]
        dec = [20.0, -20.0, 5.0]
        _write_mini_catalog(tmp_path, "parallel_rebuild", "TARGETID", ids, ra, dec)
        _write_mini_spectra_zarr(tmp_path, "parallel_rebuild", ids, ra, dec)

        serial = update_index_column_from_zarr_tiles(
            lake_root=tmp_path,
            survey_name="parallel_rebuild",
            kind="spectrum",
            n_workers=1,
        )
        # Re-run on fresh catalog (rebuild is idempotent but re-write from scratch).
        _write_mini_catalog(tmp_path, "parallel_rebuild", "TARGETID", ids, ra, dec)
        parallel = update_index_column_from_zarr_tiles(
            lake_root=tmp_path,
            survey_name="parallel_rebuild",
            kind="spectrum",
            n_workers=2,
        )
        assert serial > 0
        assert parallel == serial

        tiles = list((tmp_path / "catalogs" / "parallel_rebuild").rglob("Npix=*.parquet"))
        merged = pa.concat_tables([pq.ParquetFile(str(t)).read() for t in tiles])
        assert all(v >= 0 for v in merged.column("_spectrum_index").to_pylist())


class TestBuildIndexMapFromZarr:
    def test_roundtrip_via_zarr_scan(self, tmp_path: Path) -> None:
        """Simulate a lake where spectra exist but catalog was never patched.

        build_index_map_from_zarr must reconstruct the index_map; then
        update_index_column must correctly patch TARGETID catalog tiles.
        """
        from data_lake.ingest.update_catalog_indices import (
            build_index_map_from_zarr,
            update_index_column,
        )

        ids = [5_000_001, 5_000_002, 5_000_003]
        ra = [50.0, 60.0, 70.0]
        dec = [20.0, -20.0, 5.0]

        # 1. Write catalog (TARGETID)
        _write_mini_catalog(tmp_path, "desi_backfill", "TARGETID", ids, ra, dec)

        # 2. Write Zarr tiles (simulating a prior ingest run with no catalog patch)
        written_map = _write_mini_spectra_zarr(tmp_path, "desi_backfill", ids, ra, dec)

        # 3. Reconstruct map from Zarr — values are now (zarr_npix, local_index) tuples.
        recovered_map = build_index_map_from_zarr(tmp_path, "desi_backfill", kind="spectrum")
        assert set(recovered_map.keys()) == set(written_map.keys())
        for sid in written_map:
            # written_map has plain local_index; recovered_map has (npix, local_index).
            assert recovered_map[sid][1] == written_map[sid]

        # 4. Patch catalog using the recovered map
        n_modified = update_index_column(
            lake_root=tmp_path,
            survey_name="desi_backfill",
            source_id_to_index=recovered_map,
            kind="spectrum",
        )
        assert n_modified > 0

        # 5. Verify all rows are patched
        tiles = list((tmp_path / "catalogs" / "desi_backfill").rglob("Npix=*.parquet"))
        merged = pa.concat_tables([pq.ParquetFile(str(t)).read() for t in tiles])
        spec_idx = merged.column("_spectrum_index").to_pylist()
        assert all(v >= 0 for v in spec_idx), f"Some _spectrum_index still -1: {spec_idx}"


class TestCutoutIngestThenRebuild:
    """Cutout ingest leaves the catalog alone; ``dl-rebuild-catalog-indices`` links it."""

    def test_ingest_then_rebuild_links_cutout_index(self, tmp_path: Path, monkeypatch) -> None:
        from click.testing import CliRunner

        from data_lake.cli_utils import INGEST_TOKEN_ENV, write_ingest_token_hash
        from data_lake.ingest.file_list_ingest import cli_cutout_list
        from data_lake.ingest.update_catalog_indices import cli_rebuild

        # Ingest is guarded: give the test its own deployment and token so the
        # result never depends on the operator's shell environment.
        token = "parallel-patch-token"
        dep = tmp_path / "dep"
        dep.mkdir()
        cfg_path = dep / "lake_config.toml"
        cfg_path.write_text(
            'schema_version = "1"\n[lake]\nname = "t"\n'
            f'root = "{(tmp_path / "cfg_lake").as_posix()}"\n'
            '[guardrails]\ningest_token_file = ".ingest_token_hash"\n'
        )
        write_ingest_token_hash(dep, token)
        monkeypatch.setenv("DATA_LAKE_CONFIG", str(cfg_path))
        monkeypatch.setenv(INGEST_TOKEN_ENV, token)

        ids = [7_000_001, 7_000_002, 7_000_003]
        ra = [45.0, 90.0, 120.0]
        dec = [10.0, -10.0, 30.0]
        _write_mini_catalog(tmp_path, "cut_par", "TARGETID", ids, ra, dec)

        paths = []
        for sid, r, d in zip(ids, ra, dec):
            hdu = fits.PrimaryHDU(np.full((4, 4), float(sid % 10), dtype=np.float32))
            hdu.header["RA"] = r
            hdu.header["DEC"] = d
            hdu.header["TARGETID"] = sid
            p = tmp_path / f"stamp_{sid}.fits"
            hdu.writeto(p)
            paths.append(str(p))
        file_list = tmp_path / "stamps.txt"
        file_list.write_text("\n".join(paths) + "\n")

        cat_root = tmp_path / "catalogs" / "cut_par"

        def cutout_index() -> list[int] | None:
            tiles = list(cat_root.rglob("Npix=*.parquet"))
            merged = pa.concat_tables([pq.read_table(t) for t in tiles])
            if "_cutout_index" not in merged.column_names:
                return None
            return merged.column("_cutout_index").to_pylist()

        before = cutout_index()
        ingest_args = [
            str(file_list), str(tmp_path),
            "--survey", "cut_par",
            "--link-id-col", "TARGETID",
            "--healpix-order", "5",
            "--n-workers", "2",
            "--no-progress",
        ]
        result = CliRunner().invoke(cli_cutout_list, ingest_args)
        assert result.exit_code == 0, result.output + repr(result.exception)
        assert "dl-rebuild-catalog-indices --survey cut_par --kind cutout" in result.output
        assert cutout_index() == before

        result = CliRunner().invoke(
            cli_rebuild,
            ["--survey", "cut_par", "--kind", "cutout", "--no-progress", str(tmp_path)],
        )
        assert result.exit_code == 0, result.output + repr(result.exception)
        assert all(v >= 0 for v in cutout_index())

    @pytest.mark.parametrize("flag", ["--update-catalog", "--no-update-catalog"])
    def test_removed_update_catalog_flag(self, tmp_path: Path, flag: str) -> None:
        from click.testing import CliRunner

        from data_lake.ingest.file_list_ingest import cli_spectra_list

        file_list = tmp_path / "files.txt"
        file_list.write_text("")
        result = CliRunner().invoke(
            cli_spectra_list, [str(file_list), str(tmp_path), "--survey", "s", flag],
        )
        assert result.exit_code == 2
        assert "dl-rebuild-catalog-indices" in result.output


class TestIndexLookup:
    _KW = dict(sid_col="_source_id", index_col="_spectrum_index", npix_col="_spectrum_npix")

    @staticmethod
    def _tile(path: Path) -> Path:
        pq.write_table(pa.table({
            "_source_id": pa.array([10, 20, None, 30, 10], type=pa.int64()),
            "_spectrum_index": pa.array([-1, 5, 7, -1, -1], type=pa.int64()),
            "_spectrum_npix": pa.array([-1, 9, 9, -1, -1], type=pa.int64()),
        }), path)
        return path

    def test_lookup_matches_dict_with_reset(self, tmp_path: Path) -> None:
        from data_lake.ingest.update_catalog_indices import (
            IndexLookup,
            _patch_catalog_parquet_file,
        )

        index_map = {10: (3, 0), 30: (3, 1)}
        a = self._tile(tmp_path / "Npix=1.parquet")
        b = self._tile(tmp_path / "Npix=2.parquet")
        assert _patch_catalog_parquet_file(a, index_map, reset_unmatched=True, **self._KW)
        assert _patch_catalog_parquet_file(
            b, IndexLookup.from_mapping(index_map), reset_unmatched=True, **self._KW,
        )
        ta, tb = pq.ParquetFile(a).read(), pq.ParquetFile(b).read()
        assert ta.column("_spectrum_index").to_pylist() == [0, -1, -1, 1, 0]
        assert ta.column("_spectrum_npix").to_pylist() == [3, -1, -1, 3, 3]
        assert ta.equals(tb)

    def test_no_reset_keeps_unmatched_rows(self, tmp_path: Path) -> None:
        from data_lake.ingest.update_catalog_indices import _patch_catalog_parquet_file

        tile = self._tile(tmp_path / "Npix=1.parquet")
        assert _patch_catalog_parquet_file(tile, {30: (4, 2)}, **self._KW)
        t = pq.ParquetFile(tile).read()
        assert t.column("_spectrum_index").to_pylist() == [-1, 5, 7, 2, -1]
        assert t.column("_spectrum_npix").to_pylist() == [-1, 9, 9, 4, -1]
        assert not _patch_catalog_parquet_file(tile, {99: (1, 1)}, **self._KW)

    def test_duplicates_last_wins_and_roundtrip(self, tmp_path: Path) -> None:
        import numpy as np

        from data_lake.ingest.update_catalog_indices import IndexLookup

        lk = IndexLookup.from_arrays(
            np.array([5, 1, 5, 3]), np.array([10, 11, 12, 13]), np.array([0, 1, 2, 3]),
        )
        assert lk.to_dict() == {1: (11, 1), 3: (13, 3), 5: (12, 2)}
        lk.save(tmp_path)
        loaded = IndexLookup.load(tmp_path, mmap=True)
        assert loaded.to_dict() == lk.to_dict()
        hit, pos = loaded.match(np.array([3, 4, 99, 5]), np.array([True, True, True, False]))
        assert hit.tolist() == [True, False, False, False]
        assert int(loaded.local[pos[0]]) == 3

    def test_empty_lookup(self) -> None:
        import numpy as np

        from data_lake.ingest.update_catalog_indices import IndexLookup

        lk = IndexLookup.from_mapping({})
        assert len(lk) == 0
        hit, _ = lk.match(np.array([1, 2]), np.array([True, True]))
        assert not hit.any()
