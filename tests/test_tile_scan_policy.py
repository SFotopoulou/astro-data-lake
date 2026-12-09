"""Tests for the ``tile_scan`` ID-resolution policy (spectra and cutouts)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_lake.ingest.fits_to_parquet import healpix_dir
from data_lake.io.catalog import CatalogAccessor
from data_lake.io.cutouts import CutoutAccessor
from data_lake.io.id_lookup import catalog_links_modality, sorted_id_mask
from data_lake.io.spectra import SpectrumAccessor

from synthetic_lake_helpers import HEALPIX_ORDER, SURVEY, ingest_synthetic_spectrum_lake
from test_cutout_lookup import _make_cutout_tile


def _write_catalog(lake_root: Path, rows: list[dict], survey: str = SURVEY) -> CatalogAccessor:
    cat_root = lake_root / "catalogs" / survey
    table = pa.Table.from_pylist(rows)
    hp_col = f"_healpix_order{HEALPIX_ORDER}"
    for npix in sorted(set(table[hp_col].to_pylist())):
        sub = table.filter(pa.compute.equal(table[hp_col], npix))
        out_dir = cat_root / healpix_dir(HEALPIX_ORDER, npix)
        out_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(sub, out_dir / f"Npix={npix}.parquet")
    (cat_root / "catalog_info.json").write_text(
        json.dumps({"healpix_order": HEALPIX_ORDER, "link_id_column": "_source_id"})
    )
    return CatalogAccessor(lake_root, survey, healpix_order=HEALPIX_ORDER)


def _linked_row(kind: str, sid: int, npix: int, local_idx: int) -> dict:
    return {
        "_source_id": sid,
        f"_healpix_order{HEALPIX_ORDER}": npix,
        f"_{kind}_index": local_idx,
        f"_{kind}_npix": npix if local_idx >= 0 else -1,
    }


@pytest.fixture
def spectrum_lake(tmp_path: Path) -> tuple[Path, dict[int, tuple[int, int]]]:
    ingest_synthetic_spectrum_lake(tmp_path)
    truth = SpectrumAccessor(tmp_path, SURVEY)._build_source_id_lookup(
        np.array([101, 102], dtype=np.int64), show_progress=False,
    )
    return tmp_path, truth


@pytest.fixture
def stale_spectrum_catalog(spectrum_lake) -> tuple[Path, dict, CatalogAccessor]:
    """Catalog links 101 but has 102 with ``_spectrum_index = -1``."""
    lake, truth = spectrum_lake
    rows = [
        _linked_row("spectrum", 101, *truth[101]),
        _linked_row("spectrum", 102, truth[102][0], -1),
    ]
    return lake, truth, _write_catalog(lake, rows)


class TestSpectrumTileScanPolicy:
    def test_auto_catalog_is_authoritative(self, stale_spectrum_catalog) -> None:
        lake, truth, cat = stale_spectrum_catalog
        acc = SpectrumAccessor(lake, SURVEY, catalog_accessor=cat)
        with patch.object(acc, "_scan_tile_for_ids", wraps=acc._scan_tile_for_ids) as spy:
            lookup = acc._build_source_id_lookup(
                np.array([101, 102], dtype=np.int64), show_progress=False,
            )
        assert lookup == {101: truth[101]}
        assert spy.call_count == 0

    def test_always_scans_for_unlinked(self, stale_spectrum_catalog) -> None:
        lake, truth, cat = stale_spectrum_catalog
        acc = SpectrumAccessor(lake, SURVEY, catalog_accessor=cat, tile_scan="always")
        lookup = acc._build_source_id_lookup(
            np.array([101, 102], dtype=np.int64), show_progress=False,
        )
        assert lookup == {101: truth[101], 102: truth[102]}

    def test_single_id_auto_raises_for_unlinked(self, stale_spectrum_catalog) -> None:
        lake, truth, cat = stale_spectrum_catalog
        acc = SpectrumAccessor(lake, SURVEY, catalog_accessor=cat)
        assert acc._source_id_to_tile_and_local(101) == truth[101]
        with pytest.raises(KeyError, match="dl-rebuild-catalog-indices"):
            acc._source_id_to_tile_and_local(102)

    def test_single_id_always_scans(self, stale_spectrum_catalog) -> None:
        lake, truth, cat = stale_spectrum_catalog
        acc = SpectrumAccessor(lake, SURVEY, catalog_accessor=cat, tile_scan="always")
        assert acc._source_id_to_tile_and_local(102) == truth[102]

    def test_auto_scans_when_catalog_lacks_index(self, spectrum_lake) -> None:
        lake, truth = spectrum_lake
        cat = _write_catalog(lake, [{
            "_source_id": 101, f"_healpix_order{HEALPIX_ORDER}": truth[101][0],
        }])
        assert not catalog_links_modality(cat, "spectrum")
        acc = SpectrumAccessor(lake, SURVEY, catalog_accessor=cat)
        lookup = acc._build_source_id_lookup(
            np.array([101, 102], dtype=np.int64), show_progress=False,
        )
        assert lookup == {101: truth[101], 102: truth[102]}

    def test_never_without_catalog(self, spectrum_lake) -> None:
        lake, _ = spectrum_lake
        acc = SpectrumAccessor(lake, SURVEY, tile_scan="never")
        assert acc._build_source_id_lookup(
            np.array([101], dtype=np.int64), show_progress=False,
        ) == {}
        with pytest.raises(KeyError):
            acc._source_id_to_tile_and_local(101)

    def test_invalid_policy(self, spectrum_lake) -> None:
        lake, _ = spectrum_lake
        with pytest.raises(ValueError, match="tile_scan"):
            SpectrumAccessor(lake, SURVEY, tile_scan="sometimes")


class TestCutoutTileScanPolicy:
    @pytest.fixture
    def lake(self, tmp_path: Path) -> tuple[Path, CatalogAccessor]:
        _make_cutout_tile(tmp_path, 100, [501, 502])
        cat = _write_catalog(tmp_path, [
            _linked_row("cutout", 501, 100, 0),
            _linked_row("cutout", 502, 100, -1),
        ])
        return tmp_path, cat

    def test_unlinked_id_is_not_last_stamp(self, lake) -> None:
        root, cat = lake
        acc = CutoutAccessor(root, SURVEY, catalog_accessor=cat)
        assert acc._source_id_to_tile_and_local(501) == (100, 0)
        with pytest.raises(KeyError):
            acc._source_id_to_tile_and_local(502)

    def test_unlinked_id_always_scans(self, lake) -> None:
        root, cat = lake
        acc = CutoutAccessor(root, SURVEY, catalog_accessor=cat, tile_scan="always")
        assert acc._source_id_to_tile_and_local(502) == (100, 1)

    def test_bulk_auto_reports_missing(self, lake) -> None:
        root, cat = lake
        acc = CutoutAccessor(root, SURVEY, catalog_accessor=cat)
        npix, local = acc.locate([501, 502])
        assert npix.tolist() == [100, -1]
        assert local.tolist() == [0, -1]


class TestGatherCatalogAttachment:
    def test_enter_survey_catalog(self, spectrum_lake) -> None:
        from contextlib import ExitStack

        from data_lake.discovery.gather import _enter_survey_catalog

        lake, truth = spectrum_lake
        _write_catalog(lake, [_linked_row("spectrum", 101, *truth[101])])
        with ExitStack() as stack:
            assert _enter_survey_catalog(stack, lake, "no_such_survey") is None
            cat = _enter_survey_catalog(stack, lake, SURVEY)
            assert catalog_links_modality(cat, "spectrum")


def test_sorted_id_mask_handles_nulls_chunks_and_bounds() -> None:
    ids = np.array([2, 5, 9], dtype=np.int64)
    values = pa.chunked_array([[1, 2, None], [9, 10, 5]], type=pa.int64())
    assert sorted_id_mask(ids, values).tolist() == [False, True, False, True, False, True]
    assert sorted_id_mask(np.array([], dtype=np.int64), values).tolist() == [False] * 6
    assert sorted_id_mask(ids, pa.array([], type=pa.int64())).size == 0
