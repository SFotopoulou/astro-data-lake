"""Tests for layout-aware tile enumeration."""

from __future__ import annotations

from pathlib import Path

import pytest

from data_lake.ingest.fits_to_parquet import healpix_dir
from data_lake.tile_walk import iter_tile_paths, tile_npix


def _make_tree(root: Path, suffix: str) -> None:
    for order, npix in ((5, 3), (5, 10_007), (5, 12_000), (7, 42)):
        tile = root / healpix_dir(order, npix) / f"Npix={npix}{suffix}"
        if suffix == ".zarr":
            (tile / "flux" / "c").mkdir(parents=True)
            (tile / "flux" / "c" / "0").write_bytes(b"")
        else:
            tile.parent.mkdir(parents=True, exist_ok=True)
            tile.write_bytes(b"")
    # Tiles without a Dir= level, and directly under the survey root.
    (root / "Norder=5" / f"Npix=99{suffix}").mkdir(parents=True)
    (root / f"Npix=1{suffix}").mkdir()
    # Decoys: wrong suffix, non-layout directory, metadata files.
    (root / "Norder=5" / "Dir=0" / "Npix=5.tmp").write_bytes(b"")
    (root / "notes").mkdir()
    (root / "catalog_info.json").write_text("{}")


@pytest.mark.parametrize("suffix", [".zarr", ".parquet"])
def test_matches_sorted_rglob(tmp_path: Path, suffix: str) -> None:
    _make_tree(tmp_path, suffix)
    expected = sorted(tmp_path.rglob(f"Npix=*{suffix}"))
    assert list(iter_tile_paths(tmp_path, suffix)) == expected
    assert len(expected) == 6


def test_does_not_enter_zarr_stores(tmp_path: Path) -> None:
    tile = tmp_path / healpix_dir(5, 3) / "Npix=3.zarr"
    (tile / "nested" / "Norder=5" / "Dir=0" / "Npix=4.zarr").mkdir(parents=True)
    assert list(iter_tile_paths(tmp_path, ".zarr")) == [tile]


def test_missing_root(tmp_path: Path) -> None:
    assert list(iter_tile_paths(tmp_path / "absent", ".zarr")) == []


@pytest.mark.parametrize(
    ("name", "npix"),
    [("Npix=123.zarr", 123), ("Npix=7.parquet", 7), ("Npix=x.zarr", None), ("other.zarr", None)],
)
def test_tile_npix(name: str, npix: int | None) -> None:
    assert tile_npix(Path("/a") / name) == npix
