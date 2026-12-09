"""Tests for survey homogenization."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_lake.discovery.areas import make_area, save_area
from data_lake.discovery.region import Region
from data_lake.discovery import tile_index as ti
from data_lake.discovery.selection import BaseSelection, selection_from_region
from data_lake.homogenize.engine import (
    _homogenize_source_columns,
    _iter_tile_results,
    homogenize_catalog,
)
from data_lake.homogenize.registry import load_transform, validate_transform_schema
from data_lake.homogenize.transforms import (
    TransformRule,
    apply_rules_to_frame,
    build_homogenized_view_sql,
    resolve_applicable_rules,
)
from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN, assign_healpix, healpix_dir
from data_lake.schema_registry import PRODUCT_SUBTYPE_HOMOGENIZED


def _write_wise_tile(lake: Path, healpix_order: int, npix: int, w1: float) -> None:
    tile_dir = lake / "catalogs" / "ALLWISE" / healpix_dir(healpix_order, npix)
    tile_dir.mkdir(parents=True, exist_ok=True)
    hp = f"_healpix_order{healpix_order}"
    pq.write_table(
        pa.table({
            LAKE_JOIN_ID_COLUMN: pa.array([1, 2], type=pa.int64()),
            "ra": pa.array([120.0, 120.001], type=pa.float64()),
            "dec": pa.array([45.0, 45.001], type=pa.float64()),
            hp: pa.array([npix, npix], type=pa.int64()),
            "w1mpro": pa.array([w1, w1 + 0.1], type=pa.float32()),
            "w1sigmpro": pa.array([0.05, 0.06], type=pa.float32()),
        }),
        tile_dir / f"Npix={npix}.parquet",
    )
    (lake / "catalogs" / "ALLWISE" / "catalog_info.json").write_text(json.dumps({
        "healpix_order": healpix_order,
        "ra_column": "ra",
        "dec_column": "dec",
        "link_id_column": LAKE_JOIN_ID_COLUMN,
        "link_id_mode": "column:_source_id",
        "total_rows": 2,
        "total_columns": 6,
    }))


class TestTransformRegistry:
    def test_load_phot_ab_v1(self) -> None:
        t = load_transform(None, "phot_ab_v1")
        assert t["transform_id"] == "phot_ab_v1"
        assert validate_transform_schema(t) == []


class TestTransforms:
    def test_wise_mag_offset(self) -> None:
        import polars as pl

        from data_lake.homogenize.survey_registry import resolve_catalog_rules

        rules = resolve_catalog_rules(None, "ALLWISE", "phot_ab_v1")
        assert len(rules) >= 1
        rule = next(r for r in rules if r.target_column == "phot_ab_w1")
        df = pl.DataFrame({"w1mpro": [10.0], "w1sigmpro": [0.05]})
        out, lin = apply_rules_to_frame(df, [rule])
        assert out["phot_ab_w1"][0] == pytest.approx(12.699)
        assert out["phot_ab_w1_err"][0] == pytest.approx(0.05)

    def test_unwise_flux_to_ab(self) -> None:
        import polars as pl

        from data_lake.homogenize.survey_registry import resolve_catalog_rules

        rules = resolve_catalog_rules(None, "UNWISE_W1", "phot_ab_v1")
        rule = next(r for r in rules if r.target_column == "phot_ab_w1")
        df = pl.DataFrame({"flux": [1.0, 0.0, -1.0], "dflux": [0.1, 0.1, 0.1]})
        out, _ = apply_rules_to_frame(df, [rule])
        assert out["phot_ab_w1"][0] == pytest.approx(8.906)
        assert out["phot_ab_w1_err"][0] == pytest.approx(0.1085736, rel=1e-4)
        assert out["phot_ab_w1"][1] is None
        assert out["phot_ab_w1"][2] is None

    def test_identity(self) -> None:
        import polars as pl

        rule = resolve_applicable_rules(
            {
                "transform_id": "phot_ab_v1",
                "rules": [
                    {
                        "survey": "TEST",
                        "source_column": "mag_r",
                        "target_column": "phot_ab_r",
                        "transform": {"type": "identity"},
                    }
                ],
            },
            "TEST",
            {"mag_r"},
        ).applied[0]
        df = pl.DataFrame({"mag_r": [17.5, -9999.0, float("nan"), 9999.0]})
        out, _ = apply_rules_to_frame(df, [rule])
        assert out["phot_ab_r"][0] == pytest.approx(17.5)
        assert out["phot_ab_r"][1] is None
        assert out["phot_ab_r"][2] is None
        assert out["phot_ab_r"][3] is None

    def test_null_if_sentinel_custom_values(self) -> None:
        import polars as pl

        rule = resolve_applicable_rules(
            {
                "transform_id": "phot_ab_v1",
                "rules": [
                    {
                        "survey": "TEST",
                        "source_column": "mag_r",
                        "target_column": "phot_ab_r",
                        "uncertainty_column": "mag_r_err",
                        "target_uncertainty_column": "phot_ab_r_err",
                        "transform": {"type": "null_if_sentinel", "values": [99.0, -99.0]},
                    }
                ],
            },
            "TEST",
            {"mag_r", "mag_r_err"},
        ).applied[0]
        df = pl.DataFrame({
            "mag_r": [17.5, 99.0, -99.0, -9999.0, float("nan")],
            "mag_r_err": [0.02, 0.02, 0.02, 0.02, 0.02],
        })
        out, _ = apply_rules_to_frame(df, [rule])
        assert out["phot_ab_r"][0] == pytest.approx(17.5)
        assert out["phot_ab_r"][1] is None   # custom sentinel 99.0
        assert out["phot_ab_r"][2] is None   # custom sentinel -99.0
        assert out["phot_ab_r"][3] is None   # built-in -9999
        assert out["phot_ab_r"][4] is None   # NaN
        assert out["phot_ab_r_err"][0] == pytest.approx(0.02)
        assert out["phot_ab_r_err"][1] is None  # uncertainty also nulled

    def test_explicit_uncertainty_transform_scale(self) -> None:
        """uncertainty_transform overrides the default auto-propagation."""
        import polars as pl

        rule = resolve_applicable_rules(
            {
                "transform_id": "phot_ab_v1",
                "rules": [
                    {
                        "survey": "TEST",
                        "source_column": "mag_r",
                        "target_column": "phot_ab_r",
                        "uncertainty_column": "mag_r_err",
                        "target_uncertainty_column": "phot_ab_r_err",
                        # value transform is identity (would default-copy err),
                        # but uncertainty is explicitly scaled
                        "transform": {"type": "identity"},
                        "uncertainty_transform": {"type": "scale", "factor": 0.001},
                    }
                ],
            },
            "TEST",
            {"mag_r", "mag_r_err"},
        ).applied[0]
        df = pl.DataFrame({"mag_r": [17.5], "mag_r_err": [20.0]})
        out, lin = apply_rules_to_frame(df, [rule])
        assert out["phot_ab_r"][0] == pytest.approx(17.5)
        assert out["phot_ab_r_err"][0] == pytest.approx(0.02)
        assert lin[0]["uncertainty_transform"]["type"] == "scale"

    def test_chained_scale_then_flux_to_ab(self) -> None:
        """transform may be a list of steps applied left-to-right."""
        import polars as pl

        rule = TransformRule.from_dict({
            "survey": "FAKE",
            "source_column": "flux",
            "target_column": "phot_ab_x",
            "uncertainty_column": "dflux",
            "target_uncertainty_column": "phot_ab_x_err",
            "transform": [
                {"type": "scale", "factor": 0.001},
                {"type": "flux_to_ab", "zp": 8.906},
            ],
        })
        # flux=1000 → scale to 1.0 Jy → AB = -2.5*log10(1)+8.906 = 8.906
        df = pl.DataFrame({"flux": [1000.0], "dflux": [100.0]})
        out, lin = apply_rules_to_frame(df, [rule])
        assert out["phot_ab_x"][0] == pytest.approx(8.906)
        # err: 100*0.001=0.1; then K*0.1/1.0
        assert out["phot_ab_x_err"][0] == pytest.approx(0.1085736, rel=1e-4)
        assert isinstance(lin[0]["transform"], list)
        assert [s["type"] for s in lin[0]["transform"]] == ["scale", "flux_to_ab"]

    def test_inverse_transform(self) -> None:
        import polars as pl

        rule = TransformRule.from_dict({
            "survey": "FAKE",
            "source_column": "x",
            "target_column": "inv_x",
            "uncertainty_column": "dx",
            "target_uncertainty_column": "inv_x_err",
            "transform": {"type": "inverse"},
        })
        df = pl.DataFrame({"x": [2.0, 0.0, -4.0], "dx": [0.1, 0.1, 0.2]})
        out, _ = apply_rules_to_frame(df, [rule])
        assert out["inv_x"][0] == pytest.approx(0.5)
        assert out["inv_x"][1] is None
        assert out["inv_x"][2] == pytest.approx(-0.25)
        # No auto uncertainty for inverse — error is copied (nulled when target null).
        assert out["inv_x_err"][0] == pytest.approx(0.1)
        assert out["inv_x_err"][1] is None
        assert out["inv_x_err"][2] == pytest.approx(0.2)

    def test_inverse_uncertainty_transform_is_reciprocal(self) -> None:
        """Explicit uncertainty_transform inverse takes 1/err, not |err|/x²."""
        import polars as pl

        rule = TransformRule.from_dict({
            "survey": "FAKE",
            "source_column": "x",
            "target_column": "inv_x",
            "uncertainty_column": "dx",
            "target_uncertainty_column": "inv_dx",
            "transform": {"type": "inverse"},
            "uncertainty_transform": {"type": "inverse"},
        })
        df = pl.DataFrame({"x": [2.0], "dx": [0.25]})
        out, _ = apply_rules_to_frame(df, [rule])
        assert out["inv_x"][0] == pytest.approx(0.5)
        assert out["inv_dx"][0] == pytest.approx(4.0)

    def test_explicit_uncertainty_transform_flux_to_ab(self) -> None:
        """Explicit flux_to_ab uncertainty transform uses flux-error propagation."""
        import polars as pl

        rule = resolve_applicable_rules(
            {
                "transform_id": "phot_ab_v1",
                "rules": [
                    {
                        "survey": "TEST",
                        "source_column": "flux",
                        "target_column": "phot_ab_w1",
                        "uncertainty_column": "dflux",
                        "target_uncertainty_column": "phot_ab_w1_err",
                        "transform": {"type": "flux_to_ab", "zp": 8.906},
                        "uncertainty_transform": {"type": "flux_to_ab"},
                    }
                ],
            },
            "TEST",
            {"flux", "dflux"},
        ).applied[0]
        df = pl.DataFrame({"flux": [1.0], "dflux": [0.1]})
        out, _ = apply_rules_to_frame(df, [rule])
        assert out["phot_ab_w1"][0] == pytest.approx(8.906)
        assert out["phot_ab_w1_err"][0] == pytest.approx(0.1085736, rel=1e-4)

    def test_string_source_column_skipped_not_raised(self) -> None:
        """Rule whose source column is a string in the product must be skipped, not crash."""
        import polars as pl

        rule = TransformRule(
            survey="FAKE",
            source_column="w1mpro",
            target_column="phot_ab_w1",
            transform_steps=({"type": "identity"},),
        )
        # Product has w1mpro stored as String (name collision, not a photometric column)
        df = pl.DataFrame({"w1mpro": ["AB", "CD"], "other": [1.0, 2.0]})
        out, lineage = apply_rules_to_frame(df, [rule])
        assert "phot_ab_w1" not in out.columns
        assert lineage == []

    def test_validate_uncertainty_transform_requires_columns(self) -> None:
        from data_lake.homogenize.survey_registry import validate_survey_homogenize

        msgs = validate_survey_homogenize({
            "survey": "TEST",
            "catalog": {
                "phot_ab_v1": {
                    "rules": [
                        {
                            "source_column": "mag_r",
                            "target_column": "phot_ab_r",
                            "transform": {"type": "identity"},
                            "uncertainty_transform": {"type": "scale", "factor": 2.0},
                        }
                    ]
                }
            },
        })
        assert any("uncertainty_transform requires" in m for m in msgs)

    def test_view_sql(self) -> None:
        t = load_transform(None, "phot_ab_v1")
        sql = build_homogenized_view_sql("ALLWISE", t, lake_root=None)
        assert "phot_ab_w1" in sql
        assert "2.699" in sql


class TestHomogenizeSourceColumns:
    def test_projects_join_coords_and_rule_inputs(self) -> None:
        rule = TransformRule(
            survey="ALLWISE",
            source_column="w1mpro",
            target_column="phot_ab_w1",
            transform_steps=({"type": "mag_offset", "delta": 2.699},),
            uncertainty_column="w1sigmpro",
            target_uncertainty_column="phot_ab_w1_err",
        )
        cols = _homogenize_source_columns(
            healpix_order=5,
            ra_col="ra",
            dec_col="dec",
            rules=[rule],
            passthrough=["class"],
        )
        assert cols == [
            LAKE_JOIN_ID_COLUMN,
            "ra",
            "dec",
            "_healpix_order5",
            "class",
            "w1mpro",
            "w1sigmpro",
        ]


class TestHomogenizeCatalog:
    def test_region_homogenize(self, tmp_path: Path) -> None:
        lake = tmp_path / "lake"
        healpix_order = 5
        ra, dec = 120.0, 45.0
        npix = int(assign_healpix(np.array([ra]), np.array([dec]), healpix_order)[0])
        _write_wise_tile(lake, healpix_order, npix, w1=10.0)
        ti.write_tile_index(lake, "ALLWISE", "catalog")

        region = Region.cone(ra, dec, 60.0)
        sel = selection_from_region(lake, "ALLWISE", region)
        result = homogenize_catalog(
            lake, "ALLWISE", "phot_ab_v1", sel,
            materialize_as="ALLWISE_ab_test",
        )
        assert result.n_rows == 2
        info = json.loads(
            (lake / "products" / "ALLWISE_ab_test" / "catalog_info.json").read_text()
        )
        assert info["product_subtype"] == PRODUCT_SUBTYPE_HOMOGENIZED
        assert info["provenance"]["transform_id"] == "phot_ab_v1"

        tile = pq.read_table(
            lake / "products" / "ALLWISE_ab_test" / healpix_dir(healpix_order, npix) / f"Npix={npix}.parquet"
        )
        assert "phot_ab_w1" in tile.column_names
        assert tile.column("phot_ab_w1")[0].as_py() == pytest.approx(12.699)

    def test_check_only(self, tmp_path: Path) -> None:
        lake = tmp_path / "lake"
        healpix_order = 5
        npix = 0
        _write_wise_tile(lake, healpix_order, npix, w1=11.0)
        ti.write_tile_index(lake, "ALLWISE", "catalog")
        sel = selection_from_region(
            lake, "ALLWISE", Region.from_npix([npix], healpix_order),
        )
        result = homogenize_catalog(
            lake, "ALLWISE", "phot_ab_v1", sel,
            materialize_as="ALLWISE_ab_check",
            check_only=True,
        )
        assert result.check_only
        assert result.resolution["n_applied"] >= 1
        assert not (lake / "products" / "ALLWISE_ab_check").exists()

    def test_multi_tile_parallel_writes_every_tile(self, tmp_path: Path) -> None:
        lake = tmp_path / "lake"
        healpix_order = 5
        npix_list = list(range(12))
        for npix in npix_list:
            _write_wise_tile(lake, healpix_order, npix, w1=10.0 + npix)
        ti.write_tile_index(lake, "ALLWISE", "catalog")
        sel = selection_from_region(
            lake, "ALLWISE", Region.from_npix(npix_list, healpix_order),
        )
        result = homogenize_catalog(
            lake, "ALLWISE", "phot_ab_v1", sel,
            materialize_as="ALLWISE_ab_multi", n_workers=3,
        )
        assert result.n_tiles_written == len(npix_list)
        assert result.n_rows == 2 * len(npix_list)

    def test_id_selection_filters_rows(self, tmp_path: Path) -> None:
        lake = tmp_path / "lake"
        healpix_order = 5
        for npix in (0, 1):
            _write_wise_tile(lake, healpix_order, npix, w1=10.0)
        ti.write_tile_index(lake, "ALLWISE", "catalog")
        sel = BaseSelection(
            base_survey="ALLWISE", healpix_order=healpix_order,
            npix={0, 1}, source_ids=[2, 2, 99],
        )
        result = homogenize_catalog(
            lake, "ALLWISE", "phot_ab_v1", sel, materialize_as="ALLWISE_ab_ids",
        )
        assert result.n_rows == 2
        for npix in (0, 1):
            tile = pq.read_table(
                lake / "products" / "ALLWISE_ab_ids" / healpix_dir(healpix_order, npix)
                / f"Npix={npix}.parquet"
            )
            assert tile.column(LAKE_JOIN_ID_COLUMN).to_pylist() == [2]


class TestIterTileResults:
    def test_ordered_and_bounded(self) -> None:
        lock = threading.Lock()
        live = 0
        peak = 0

        def work(npix: int):
            nonlocal live, peak
            with lock:
                live += 1
                peak = max(peak, live)
            time.sleep(0.002 * (npix % 3))
            with lock:
                live -= 1
            return npix, None, []

        consumed = []
        for n, _, _ in _iter_tile_results(work, list(range(40)), 4):
            consumed.append(n)
        assert consumed == list(range(40))
        assert peak <= 4

    def test_bounded_submission_ahead_of_consumer(self) -> None:
        submitted = []
        lock = threading.Lock()

        def work(npix: int):
            with lock:
                submitted.append(npix)
            return npix, None, []

        it = _iter_tile_results(work, list(range(100)), 2)
        next(it)
        time.sleep(0.05)
        assert len(submitted) <= 2 * 2 + 1
        it.close()

    def test_serial(self) -> None:
        out = [r[0] for r in _iter_tile_results(lambda n: (n, None, []), [3, 1, 2], 1)]
        assert out == [3, 1, 2]


def _write_minimal_lake_config(lake: Path) -> Path:
    cfg_path = lake.parent / "lake_config.toml"
    cfg_path.write_text(
        f"""
schema_version = "1"
[lake]
name = "test"
root = "{lake.as_posix()}"
[paths]
catalogs = "catalogs"
spectra = "spectra"
cutouts = "cutouts"
shared = "shared"
"""
    )
    return cfg_path


class TestHomogenizeCli:
    def test_data_lake_config_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from click.testing import CliRunner

        from data_lake.homogenize.homogenize_cli import cli

        lake = tmp_path / "lake"
        healpix_order = 5
        ra, dec = 120.0, 45.0
        npix = int(assign_healpix(np.array([ra]), np.array([dec]), healpix_order)[0])
        _write_wise_tile(lake, healpix_order, npix, w1=10.0)
        ti.write_tile_index(lake, "ALLWISE", "catalog")

        area = make_area(
            "WiseCone",
            Region.cone(ra, dec, 60.0),
            homogenize={
                "survey": "ALLWISE",
                "transform": "phot_ab_v1",
                "materialize_as": "ALLWISE_from_config",
            },
        )
        save_area(lake, area)

        cfg_path = _write_minimal_lake_config(lake)
        monkeypatch.setenv("DATA_LAKE_CONFIG", str(cfg_path))

        result = CliRunner().invoke(cli, ["--from-area", "WiseCone"])
        assert result.exit_code == 0, result.output
        assert (lake / "products" / "ALLWISE_from_config").is_dir()

    def test_from_area_homogenize_block(self, tmp_path: Path) -> None:
        from click.testing import CliRunner

        from data_lake.homogenize.homogenize_cli import cli

        lake = tmp_path / "lake"
        healpix_order = 5
        ra, dec = 120.0, 45.0
        npix = int(assign_healpix(np.array([ra]), np.array([dec]), healpix_order)[0])
        _write_wise_tile(lake, healpix_order, npix, w1=10.0)
        ti.write_tile_index(lake, "ALLWISE", "catalog")

        area = make_area(
            "WiseCone",
            Region.cone(ra, dec, 60.0),
            homogenize={
                "survey": "ALLWISE",
                "transform": "phot_ab_v1",
                "materialize_as": "ALLWISE_from_area",
            },
        )
        save_area(lake, area)

        result = CliRunner().invoke(cli, [str(lake), "--from-area", "WiseCone"])
        assert result.exit_code == 0, result.output
        assert (lake / "products" / "ALLWISE_from_area").is_dir()


def _write_gather_like_product(lake: Path, healpix_order: int, npix: int, w1: float) -> None:
    tile_dir = lake / "catalogs" / "EUCLID_wise_native" / healpix_dir(healpix_order, npix)
    tile_dir.mkdir(parents=True, exist_ok=True)
    hp = f"_healpix_order{healpix_order}"
    pq.write_table(
        pa.table({
            LAKE_JOIN_ID_COLUMN: pa.array([1], type=pa.int64()),
            "ra": pa.array([120.0], type=pa.float64()),
            "dec": pa.array([45.0], type=pa.float64()),
            hp: pa.array([npix], type=pa.int64()),
            "ALLWISE_w1mpro": pa.array([w1], type=pa.float32()),
            "ALLWISE_w1sigmpro": pa.array([0.05], type=pa.float32()),
        }),
        tile_dir / f"Npix={npix}.parquet",
    )
    (lake / "catalogs" / "EUCLID_wise_native" / "catalog_info.json").write_text(
        json.dumps({
            "healpix_order": healpix_order,
            "ra_column": "ra",
            "dec_column": "dec",
            "link_id_column": LAKE_JOIN_ID_COLUMN,
            "kind": "product",
            "provenance": {
                "base_catalog": "EUCLID",
                "partners": [{"survey": "ALLWISE", "columns": ["w1mpro", "w1sigmpro"]}],
            },
        })
    )
    ti.write_tile_index(lake, "EUCLID_wise_native", "catalog")


class TestHomogenizeProduct:
    def test_from_product_wide_table(self, tmp_path: Path) -> None:
        from data_lake.discovery.selection import selection_from_all_tiles
        from data_lake.homogenize.engine import homogenize_product

        lake = tmp_path / "lake"
        healpix_order = 5
        npix = 0
        _write_gather_like_product(lake, healpix_order, npix, w1=10.0)
        sel = selection_from_all_tiles(lake, "EUCLID_wise_native")
        result = homogenize_product(
            lake, "EUCLID_wise_native", "phot_ab_v1", sel,
            materialize_as="EUCLID_wise_ab",
        )
        assert result.n_rows == 1
        from data_lake.io.catalog import CatalogAccessor

        with CatalogAccessor(lake, "EUCLID_wise_ab") as acc:
            df = acc.query("SELECT phot_ab_w1 FROM catalog", fmt="polars")
        assert df["phot_ab_w1"][0] == pytest.approx(12.699)
        info = json.loads(
            (lake / "products" / "EUCLID_wise_ab" / "catalog_info.json").read_text()
        )
        assert info["provenance"]["source_product"] == "EUCLID_wise_native"

    def test_from_product_sparse_columns_finalize_metadata(self, tmp_path: Path) -> None:
        """Tiles missing partner photometry still share one schema after homogenize."""
        from data_lake.discovery.selection import selection_from_all_tiles
        from data_lake.homogenize.engine import homogenize_product

        lake = tmp_path / "lake"
        healpix_order = 5
        product = "EUCLID_wise_native"
        hp = f"_healpix_order{healpix_order}"
        root = lake / "catalogs" / product

        # Tile with partner photometry
        rich_dir = root / healpix_dir(healpix_order, 0)
        rich_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({
                LAKE_JOIN_ID_COLUMN: pa.array([1], type=pa.int64()),
                "ra": pa.array([120.0], type=pa.float64()),
                "dec": pa.array([45.0], type=pa.float64()),
                hp: pa.array([0], type=pa.int64()),
                "ALLWISE_w1mpro": pa.array([10.0], type=pa.float64()),
                "ALLWISE_w1sigmpro": pa.array([0.05], type=pa.float64()),
            }),
            rich_dir / "Npix=0.parquet",
        )
        # Tile without partner columns (sparse gather)
        sparse_dir = root / healpix_dir(healpix_order, 10_500)
        sparse_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({
                LAKE_JOIN_ID_COLUMN: pa.array([2], type=pa.int64()),
                "ra": pa.array([121.0], type=pa.float64()),
                "dec": pa.array([46.0], type=pa.float64()),
                hp: pa.array([10_500], type=pa.int64()),
            }),
            sparse_dir / "Npix=10500.parquet",
        )
        (root / "catalog_info.json").write_text(json.dumps({
            "healpix_order": healpix_order,
            "ra_column": "ra",
            "dec_column": "dec",
            "link_id_column": LAKE_JOIN_ID_COLUMN,
            "kind": "product",
            "provenance": {
                "base_catalog": "EUCLID",
                "partners": [{"survey": "ALLWISE", "columns": ["w1mpro", "w1sigmpro"]}],
            },
        }))
        ti.write_tile_index(lake, product, "catalog")

        sel = selection_from_all_tiles(lake, product)
        result = homogenize_product(
            lake, product, "phot_ab_v1", sel,
            materialize_as="EUCLID_wise_ab_sparse",
        )
        assert result.n_rows == 2
        out_root = lake / "products" / "EUCLID_wise_ab_sparse"
        assert (out_root / "_metadata").is_file()
        tiles = sorted(out_root.rglob("Npix=*.parquet"))
        assert len(tiles) == 2
        schemas = [pq.read_schema(str(p)) for p in tiles]
        assert schemas[0].equals(schemas[1])
        assert "phot_ab_w1" in schemas[0].names
        assert "phot_ab_w1_err" in schemas[0].names
        assert schemas[0].field("phot_ab_w1").type == pa.float64()

    def test_from_product_null_vs_float_partner_column(self, tmp_path: Path) -> None:
        """null-typed partner columns unify to float64 across tiles."""
        from data_lake.discovery.selection import selection_from_all_tiles
        from data_lake.homogenize.engine import homogenize_product

        lake = tmp_path / "lake"
        healpix_order = 5
        product = "EUCLID_wise_native"
        hp = f"_healpix_order{healpix_order}"
        root = lake / "catalogs" / product

        typed_dir = root / healpix_dir(healpix_order, 0)
        typed_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({
                LAKE_JOIN_ID_COLUMN: pa.array([1], type=pa.int64()),
                "ra": pa.array([120.0], type=pa.float64()),
                "dec": pa.array([45.0], type=pa.float64()),
                hp: pa.array([0], type=pa.int64()),
                "ALLWISE_w1mpro": pa.array([10.0], type=pa.float64()),
                "ALLWISE_w1sigmpro": pa.array([0.05], type=pa.float64()),
            }),
            typed_dir / "Npix=0.parquet",
        )
        null_dir = root / healpix_dir(healpix_order, 10_500)
        null_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({
                LAKE_JOIN_ID_COLUMN: pa.array([2], type=pa.int64()),
                "ra": pa.array([121.0], type=pa.float64()),
                "dec": pa.array([46.0], type=pa.float64()),
                hp: pa.array([10_500], type=pa.int64()),
                "ALLWISE_w1mpro": pa.array([None], type=pa.null()),
                "ALLWISE_w1sigmpro": pa.array([None], type=pa.null()),
            }),
            null_dir / "Npix=10500.parquet",
        )
        (root / "catalog_info.json").write_text(json.dumps({
            "healpix_order": healpix_order,
            "ra_column": "ra",
            "dec_column": "dec",
            "link_id_column": LAKE_JOIN_ID_COLUMN,
            "kind": "product",
            "provenance": {
                "base_catalog": "EUCLID",
                "partners": [{"survey": "ALLWISE", "columns": ["w1mpro", "w1sigmpro"]}],
            },
        }))
        ti.write_tile_index(lake, product, "catalog")

        sel = selection_from_all_tiles(lake, product)
        result = homogenize_product(
            lake, product, "phot_ab_v1", sel,
            materialize_as="EUCLID_wise_ab_null",
        )
        assert result.n_rows == 2
        out_root = lake / "products" / "EUCLID_wise_ab_null"
        assert (out_root / "_metadata").is_file()
        for path in out_root.rglob("Npix=*.parquet"):
            sch = pq.read_schema(str(path))
            assert sch.field("ALLWISE_w1mpro").type == pa.float64()
            assert sch.field("phot_ab_w1").type == pa.float64()

    def test_from_product_null_string_before_typed_string(self, tmp_path: Path) -> None:
        """Passthrough string cols: null tiles must not lock float64 before typed."""
        from data_lake.discovery.selection import selection_from_all_tiles
        from data_lake.homogenize.engine import homogenize_product, union_product_tile_schema

        lake = tmp_path / "lake"
        healpix_order = 5
        product = "EUCLID_sdss_native"
        hp = f"_healpix_order{healpix_order}"
        root = lake / "catalogs" / product

        def _write(npix: int, *, klass, w1: float | None) -> None:
            tile_dir = root / healpix_dir(healpix_order, npix)
            tile_dir.mkdir(parents=True, exist_ok=True)
            if klass is None:
                class_arr = pa.array([None], type=pa.null())
            else:
                class_arr = pa.array([klass], type=pa.large_string())
            if w1 is None:
                w1_arr = pa.array([None], type=pa.null())
                w1e_arr = pa.array([None], type=pa.null())
            else:
                w1_arr = pa.array([w1], type=pa.float64())
                w1e_arr = pa.array([0.05], type=pa.float64())
            pq.write_table(
                pa.table({
                    LAKE_JOIN_ID_COLUMN: pa.array([npix], type=pa.int64()),
                    "ra": pa.array([120.0 + npix * 1e-4], type=pa.float64()),
                    "dec": pa.array([45.0], type=pa.float64()),
                    hp: pa.array([npix], type=pa.int64()),
                    "ALLWISE_w1mpro": w1_arr,
                    "ALLWISE_w1sigmpro": w1e_arr,
                    "SDSS_DR17_CLASS": class_arr,
                }),
                tile_dir / f"Npix={npix}.parquet",
            )

        # Two null CLASS tiles first (null+null must not become float64 mid-scan).
        _write(0, klass=None, w1=10.0)
        _write(1, klass=None, w1=None)
        _write(10_500, klass="STAR  ", w1=11.0)

        (root / "catalog_info.json").write_text(json.dumps({
            "healpix_order": healpix_order,
            "ra_column": "ra",
            "dec_column": "dec",
            "link_id_column": LAKE_JOIN_ID_COLUMN,
            "kind": "product",
            "provenance": {
                "base_catalog": "EUCLID",
                "partners": [
                    {"survey": "ALLWISE", "columns": ["w1mpro", "w1sigmpro"]},
                    {"survey": "SDSS_DR17", "columns": ["CLASS"]},
                ],
            },
        }))
        ti.write_tile_index(lake, product, "catalog")

        sch = union_product_tile_schema(root)
        assert pa.types.is_string(sch.field("SDSS_DR17_CLASS").type) or pa.types.is_large_string(
            sch.field("SDSS_DR17_CLASS").type
        )

        sel = selection_from_all_tiles(lake, product)
        result = homogenize_product(
            lake, product, "phot_ab_v1", sel,
            materialize_as="EUCLID_sdss_ab",
        )
        assert result.n_rows == 3
        for path in (lake / "products" / "EUCLID_sdss_ab").rglob("Npix=*.parquet"):
            out = pq.read_table(path)
            ftype = out.schema.field("SDSS_DR17_CLASS").type
            assert pa.types.is_string(ftype) or pa.types.is_large_string(ftype)

    def test_from_product_float64_pad_vs_large_string(self, tmp_path: Path) -> None:
        """Legacy gather float64 null pads must lose to large_string on union."""
        from data_lake.discovery.selection import selection_from_all_tiles
        from data_lake.homogenize.engine import homogenize_product, union_product_tile_schema

        lake = tmp_path / "lake"
        healpix_order = 5
        product = "EUCLID_sdss_legacy"
        hp = f"_healpix_order{healpix_order}"
        root = lake / "catalogs" / product

        float_dir = root / healpix_dir(healpix_order, 0)
        float_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({
                LAKE_JOIN_ID_COLUMN: pa.array([1], type=pa.int64()),
                "ra": pa.array([120.0], type=pa.float64()),
                "dec": pa.array([45.0], type=pa.float64()),
                hp: pa.array([0], type=pa.int64()),
                "ALLWISE_w1mpro": pa.array([10.0], type=pa.float64()),
                "ALLWISE_w1sigmpro": pa.array([0.05], type=pa.float64()),
                # Pre-fix gather pad: unmatched string col as float64 nulls
                "SDSS_DR17_CLASS": pa.array([None], type=pa.float64()),
            }),
            float_dir / "Npix=0.parquet",
        )
        str_dir = root / healpix_dir(healpix_order, 10_500)
        str_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({
                LAKE_JOIN_ID_COLUMN: pa.array([2], type=pa.int64()),
                "ra": pa.array([121.0], type=pa.float64()),
                "dec": pa.array([46.0], type=pa.float64()),
                hp: pa.array([10_500], type=pa.int64()),
                "ALLWISE_w1mpro": pa.array([11.0], type=pa.float64()),
                "ALLWISE_w1sigmpro": pa.array([0.06], type=pa.float64()),
                "SDSS_DR17_CLASS": pa.array(["STAR  "], type=pa.large_string()),
            }),
            str_dir / "Npix=10500.parquet",
        )
        (root / "catalog_info.json").write_text(json.dumps({
            "healpix_order": healpix_order,
            "ra_column": "ra",
            "dec_column": "dec",
            "link_id_column": LAKE_JOIN_ID_COLUMN,
            "kind": "product",
            "provenance": {
                "base_catalog": "EUCLID",
                "partners": [
                    {"survey": "ALLWISE", "columns": ["w1mpro", "w1sigmpro"]},
                    {"survey": "SDSS_DR17", "columns": ["CLASS"]},
                ],
            },
        }))
        ti.write_tile_index(lake, product, "catalog")

        sch = union_product_tile_schema(root)
        ftype = sch.field("SDSS_DR17_CLASS").type
        assert pa.types.is_string(ftype) or pa.types.is_large_string(ftype), ftype

        sel = selection_from_all_tiles(lake, product)
        result = homogenize_product(
            lake, product, "phot_ab_v1", sel,
            materialize_as="EUCLID_sdss_legacy_ab",
        )
        assert result.n_rows == 2
        for path in (lake / "products" / "EUCLID_sdss_legacy_ab").rglob("Npix=*.parquet"):
            out = pq.read_table(path)
            col = out.column("SDSS_DR17_CLASS")
            assert pa.types.is_string(col.type) or pa.types.is_large_string(col.type)
            if path.name == "Npix=10500.parquet":
                assert col[0].as_py().strip() == "STAR"


class TestValidateHomogenization:
    def test_golden_phot_ab(self) -> None:
        from data_lake.homogenize.validate_homogenization import validate_golden_transform

        rep = validate_golden_transform("phot_ab_v1")
        assert rep.errors == []

    def test_registry_lint(self) -> None:
        from data_lake.homogenize.validate_homogenization import validate_transform_registry

        rep = validate_transform_registry(None)
        assert rep.errors == []

    def test_survey_registry_allwise(self) -> None:
        from data_lake.homogenize.survey_registry import load_survey_homogenize, resolve_catalog_rules

        doc = load_survey_homogenize(None, "ALLWISE")
        assert doc is not None
        rules = resolve_catalog_rules(None, "ALLWISE", "phot_ab_v1")
        assert any(r.target_column == "phot_ab_w1" for r in rules)

    def test_transform_pack_has_no_survey_rules(self) -> None:
        t = load_transform(None, "phot_ab_v1")
        assert not t.get("rules")

    def test_missing_survey_recipe_raises(self) -> None:
        from data_lake.homogenize.survey_registry import SurveyHomogenizeNotFound, resolve_catalog_rules

        with pytest.raises(SurveyHomogenizeNotFound):
            resolve_catalog_rules(None, "NONEXISTENT_SURVEY_XX", "phot_ab_v1")


class TestZarrHomogenize:
    def test_spectra_flux_scale(self, tmp_path: Path) -> None:
        from data_lake.discovery.selection import selection_from_all_tiles
        from data_lake.homogenize.zarr_engine import homogenize_zarr
        from synthetic_lake_helpers import SURVEY, ingest_synthetic_spectrum_lake

        lake = tmp_path / "lake"
        ingest_synthetic_spectrum_lake(lake)
        ti.write_tile_index(lake, SURVEY, "spectra")
        sel = selection_from_all_tiles(lake, SURVEY, modality="spectra")
        result = homogenize_zarr(
            lake, "spectra", SURVEY, "spec_observed_v1", sel,
            materialize_as="synthetic_spec_hom",
        )
        assert result.n_sources > 0
        import zarr

        tiles = list((lake / "spectra" / "synthetic_spec_hom").rglob("Npix=*.zarr"))
        assert tiles
        root = zarr.open_group(
            store=zarr.storage.LocalStore(str(tiles[0])), mode="r", zarr_format=3,
        )
        assert root["flux"].shape[0] > 0
