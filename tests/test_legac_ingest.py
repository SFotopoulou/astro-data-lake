"""Tests for LEGA-C / ESO Phase-3 1-D spectra ingest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits


def _write_legac_like(
    path: Path,
    *,
    n_pix: int = 128,
    with_qual: bool = True,
) -> None:
    """Minimal LEGA-C / Phase-3 spectral table FITS."""
    wave = np.linspace(4800.0, 7800.0, n_pix, dtype=np.float32)
    flux = np.linspace(1e-18, 2e-18, n_pix, dtype=np.float64)
    err = np.full(n_pix, 2e-19, dtype=np.float64)
    err[0] = 0.0  # masked via invalid ERR
    flux[1] = np.nan  # masked via non-finite flux

    primary = fits.PrimaryHDU()
    primary.header["RA"] = 150.250946
    primary.header["DEC"] = 2.251
    primary.header["INSTRUME"] = "VIMOS"
    primary.header["EXPTIME"] = 1000.0
    primary.header["SPEC_RES"] = 2500.0
    primary.header["SNR"] = 10.0

    columns = [
        fits.Column(name="WAVE", format=f"{n_pix}E", array=[wave]),
        fits.Column(name="FLUX", format=f"{n_pix}D", array=[flux]),
        fits.Column(name="ERR", format=f"{n_pix}D", array=[err]),
    ]
    if with_qual:
        qual = np.zeros(n_pix, dtype=np.int16)
        qual[2] = 1  # masked via QUAL != 0
        columns.append(fits.Column(name="QUAL", format=f"{n_pix}I", array=[qual]))

    table = fits.BinTableHDU.from_columns(columns, name="PHASE3SPECTRA")
    table.header["RA"] = 150.250946
    table.header["DEC"] = 2.251

    fits.HDUList([primary, table]).writeto(path, overwrite=True)


class TestLegacIngest:
    def test_auto_detects_legac(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_spectra_zarr import _detect_format_from_path

        p = tmp_path / "legac_M101_test.fits"
        _write_legac_like(p)
        assert _detect_format_from_path(p) == "legac"

    def test_reads_phase3_table(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_parquet import normalize_object_id
        from data_lake.ingest.fits_to_spectra_zarr import _read_legac_spectrum

        p = tmp_path / "legac_M101_123999_v3.0.fits"
        _write_legac_like(p)

        with fits.open(p, memmap=True) as hdul:
            records, wcs = _read_legac_spectrum(hdul, p)
        assert len(records) == 1
        r = records[0]
        assert r.source_id == normalize_object_id(p.name)
        assert r.flux.shape == (128,)
        assert r.wavelength.shape == (128,)
        assert r.ivar[3] > 0
        assert r.ivar[0] == 0
        assert r.mask[0] == 1  # bad ERR
        assert r.mask[1] == 1  # NaN flux
        assert r.mask[2] == 1  # QUAL != 0
        assert r.mask[3] == 0
        assert abs(r.ra - 150.250946) < 1e-6
        assert abs(r.dec - 2.251) < 1e-6
        assert wcs["wcs_source"] == "explicit"
        assert wcs["n_pix"] == 128

    def test_without_qual_column(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_spectra_zarr import _read_legac_spectrum

        p = tmp_path / "legac_no_qual.fits"
        _write_legac_like(p, with_qual=False)

        with fits.open(p, memmap=True) as hdul:
            records, _ = _read_legac_spectrum(hdul, p)
        r = records[0]
        assert r.mask[0] == 1
        assert r.mask[1] == 1
        assert r.mask[2] == 0

    def test_non_legac_basename_not_detected(self, tmp_path: Path) -> None:
        from data_lake.ingest.fits_to_spectra_zarr import _detect_format_from_path

        p = tmp_path / "other_phase3.fits"
        _write_legac_like(p)
        assert _detect_format_from_path(p) != "legac"

    @pytest.mark.skipif(
        not Path("data/spectroscopy/legac_M101_123999_v3.0.fits").is_file(),
        reason="LEGA-C example FITS not in data/spectroscopy/",
    )
    def test_example_file(self) -> None:
        from data_lake.ingest.fits_to_parquet import normalize_object_id
        from data_lake.ingest.fits_to_spectra_zarr import (
            _detect_format_from_path,
            _read_legac_spectrum,
        )

        p = Path("data/spectroscopy/legac_M101_123999_v3.0.fits")
        assert _detect_format_from_path(p) == "legac"
        with fits.open(p, memmap=True) as hdul:
            records, wcs = _read_legac_spectrum(hdul, p)
        r = records[0]
        assert r.source_id == normalize_object_id(p.name)
        assert r.flux.shape == (6166,)
        assert r.wavelength.shape == (6166,)
        assert r.mask.shape == (6166,)
        assert wcs["wcs_source"] == "explicit"
        assert wcs["n_pix"] == 6166
        assert abs(r.ra - 150.250946) < 1e-6
        assert abs(r.dec - 2.251) < 1e-6
        # Real product: non-finite flux and QUAL!=0 pixels are masked; good pixels keep IVAR.
        assert r.mask.sum() > 0
        good = r.mask == 0
        assert good.any()
        assert (r.ivar[good] > 0).all()
        assert np.isfinite(r.wavelength).all()
