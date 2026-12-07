"""Tests for dl-debug-specobj-lookup / probe_catalog_specobj_lookup."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from data_lake.ingest.fits_to_parquet import normalize_object_id
from data_lake.ingest.sdss_specobj_lookup import probe_catalog_specobj_lookup
from data_lake.ingest.sdss_specobj_lookup_debug import (
    cli,
    debug_specobj_lookup,
    format_debug_report,
    inspect_spplate_plugmap,
)
from astropy.io import fits

_BOSS_SPPLATE = Path(__file__).resolve().parents[1] / "data" / "spPlate-3523-55144.fits"


@pytest.fixture
def boss_spplate_path() -> Path:
    return _BOSS_SPPLATE


class TestProbeCatalog:
    def test_probe_finds_specobjid_rows(self, tmp_path: Path) -> None:
        lake = tmp_path / "lake"
        tile_dir = lake / "catalogs" / "sdss_spec" / "Norder=5" / "Dir=0"
        tile_dir.mkdir(parents=True)
        pq.write_table(
            pa.table({
                "plate": pa.array([3523, 3523], type=pa.int32()),
                "mjd": pa.array([55144.0, 55144.0], type=pa.float64()),
                "fiber": pa.array([501, 502], type=pa.int16()),
                "specobjid": pa.array([9001, 9002], type=pa.int64()),
            }),
            tile_dir / "Npix=1.parquet",
        )
        probe = probe_catalog_specobj_lookup("sdss_spec", 3523, 55144, catalog_root=lake)
        assert probe.ok
        assert probe.n_plate_mjd_rows == 2
        assert probe.fiber_map == {
            501: normalize_object_id(9001),
            502: normalize_object_id(9002),
        }

    def test_probe_reports_missing_columns(self, tmp_path: Path) -> None:
        lake = tmp_path / "lake"
        tile_dir = lake / "catalogs" / "photo" / "Norder=5" / "Dir=0"
        tile_dir.mkdir(parents=True)
        pq.write_table(
            pa.table({"objid": pa.array([1], type=pa.int64())}),
            tile_dir / "Npix=1.parquet",
        )
        probe = probe_catalog_specobj_lookup("photo", 1, 2, catalog_root=lake)
        assert probe.error
        assert probe.fiber_map == {}


class TestCatalogIndexCache:
    @staticmethod
    def _write(tile_dir: Path, name: str, **cols: pa.Array) -> None:
        tile_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), tile_dir / name)

    def _lake(self, tmp_path: Path) -> Path:
        lake = tmp_path / "lake"
        cat = lake / "catalogs" / "sdss_spec"
        d = cat / "Norder=5" / "Dir=0"
        self._write(
            d, "Npix=1.parquet",
            plate=pa.array([100, 200, 100], type=pa.int32()),
            mjd=pa.array([5, 6, 5], type=pa.int64()),
            fiberid=pa.array([1, 1, 2], type=pa.int16()),
            specobjid=pa.array([11, 21, None], type=pa.int64()),
        )
        self._write(
            d, "Npix=2.parquet",
            plate=pa.array([100, 100, 100], type=pa.int32()),
            mjd=pa.array([5, 7, 5], type=pa.int64()),
            fiberid=pa.array([1, 3, 4], type=pa.int16()),
            specobjid=pa.array([99, 13, 14], type=pa.int64()),
        )
        (cat / "catalog_info.json").write_text("{}")
        return lake

    def test_one_scan_for_many_plates(self, tmp_path: Path) -> None:
        from data_lake.ingest import sdss_specobj_lookup as mod

        lake = self._lake(tmp_path)
        mod._load_catalog_specobj_index_cached.cache_clear()
        p1 = probe_catalog_specobj_lookup("sdss_spec", 100, 5, catalog_root=lake)
        p2 = probe_catalog_specobj_lookup("sdss_spec", 200, 6, catalog_root=lake)
        info = mod._load_catalog_specobj_index_cached.cache_info()
        assert (info.misses, info.hits) == (1, 1)

        # Keep-first across tiles (tile 1 fiber 1 wins over tile 2), null ID skipped.
        assert p1.fiber_map == {1: 11, 4: 14}
        assert p1.n_plate_rows == 5
        assert p1.n_plate_mjd_rows == 4
        assert p1.mjds_for_plate == [5, 7]
        assert p2.fiber_map == {1: 21}

        miss = probe_catalog_specobj_lookup("sdss_spec", 300, 1, catalog_root=lake)
        assert not miss.ok and miss.error is None and miss.n_plate_rows == 0

    def test_cache_invalidated_by_catalog_info(self, tmp_path: Path) -> None:
        import os

        from data_lake.ingest import sdss_specobj_lookup as mod

        lake = self._lake(tmp_path)
        mod._load_catalog_specobj_index_cached.cache_clear()
        probe_catalog_specobj_lookup("sdss_spec", 100, 5, catalog_root=lake)
        cat = lake / "catalogs" / "sdss_spec"
        self._write(
            cat / "Norder=5" / "Dir=0", "Npix=3.parquet",
            plate=pa.array([300], type=pa.int32()),
            mjd=pa.array([1], type=pa.int64()),
            fiberid=pa.array([9], type=pa.int16()),
            specobjid=pa.array([31], type=pa.int64()),
        )
        info = cat / "catalog_info.json"
        st = info.stat()
        os.utime(info, (st.st_atime, st.st_mtime + 10))
        probe = probe_catalog_specobj_lookup("sdss_spec", 300, 1, catalog_root=lake)
        assert probe.fiber_map == {9: 31}

    def test_uint64_ids_use_storage_bit_pattern(self, tmp_path: Path) -> None:
        lake = tmp_path / "lake"
        big = 2**63 + 5
        self._write(
            lake / "catalogs" / "u" / "Norder=5" / "Dir=0", "Npix=1.parquet",
            plate=pa.array([1], type=pa.int32()),
            mjd=pa.array([2], type=pa.int64()),
            fiberid=pa.array([3], type=pa.int16()),
            specobjid=pa.array([big], type=pa.uint64()),
        )
        probe = probe_catalog_specobj_lookup("u", 1, 2, catalog_root=lake)
        assert probe.fiber_map == {3: normalize_object_id(big)}


class TestDebugCli:
    def test_cli_plate_only(self, boss_spplate_path: Path) -> None:
        if not boss_spplate_path.is_file():
            pytest.skip("BOSS spPlate fixture not present")
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                str(boss_spplate_path),
                "--survey",
                "boss_dr12",
                "--no-catalog",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "from_plate" in result.output
        assert "fiber mappings:" in result.output

    def test_cli_catalog_and_plate(self, boss_spplate_path: Path, tmp_path: Path) -> None:
        if not boss_spplate_path.is_file():
            pytest.skip("BOSS spPlate fixture not present")
        lake = tmp_path / "lake"
        tile_dir = lake / "catalogs" / "boss_dr12" / "Norder=5" / "Dir=0"
        tile_dir.mkdir(parents=True)
        pq.write_table(
            pa.table({
                "plate": pa.array([3523], type=pa.int32()),
                "mjd": pa.array([55144], type=pa.int64()),
                "fiber": pa.array([501], type=pa.int16()),
                "specobjid": pa.array([12345], type=pa.int64()),
            }),
            tile_dir / "Npix=1.parquet",
        )
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [str(boss_spplate_path), "--survey", "boss_dr12", str(lake)],
        )
        assert result.exit_code == 0, result.output
        assert "catalog" in result.output
        assert "rows with plate+mjd: 1" in result.output

    def test_format_report(self, boss_spplate_path: Path) -> None:
        if not boss_spplate_path.is_file():
            pytest.skip("BOSS spPlate fixture not present")
        report = debug_specobj_lookup(
            boss_spplate_path,
            "boss_dr12",
            try_from_catalog=False,
            specobj_id_layout="dr8plus",
        )
        text = format_debug_report(report, sample=2)
        assert "plate:" in text
        assert "from_plate" in text
        assert "PLUGMAP columns" in text
        assert "OBJID" in text
        assert "photometric_objid_not_specobjid" in text

    def test_inspect_plugmap_flags_objid_not_specobjid(self, boss_spplate_path: Path) -> None:
        if not boss_spplate_path.is_file():
            pytest.skip("BOSS spPlate fixture not present")
        with fits.open(boss_spplate_path, memmap=True) as hdul:
            audit = inspect_spplate_plugmap(hdul)
        assert audit["hdu_name"] == "PLUGMAP"
        assert "FIBERID" in {c["name"] for c in audit["columns"]}
        assert "OBJID" in audit["objid_like"]
        assert not audit["specobjid_like"]
        assert any("not specObjID" in n or "No SPECOBJID" in n for n in audit["notes"])
