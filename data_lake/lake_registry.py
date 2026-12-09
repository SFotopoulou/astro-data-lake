"""
lake_registry – lake-wide survey index and master-association metadata.

* ``shared/registry/surveys.parquet`` — one row per survey × modality
* ``<master>.meta.json`` — maps master Parquet ID columns → catalog join keys
* ``dl-describe-lake``, ``dl-describe-master``, ``dl-refresh-lake-registry``
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

from data_lake.healpix_order import require_healpix_order
from data_lake.schema_registry import (
    CATALOG_KIND_INGESTED,
    MANIFEST_FILENAME,
    MODALITY_CATALOG,
    MODALITY_CROSSMATCH,
    MODALITY_CUTOUT,
    MODALITY_SPECTRA,
    SPECTRUM_SKY_META_FIELDS,
    format_manifest_table,
    load_catalog_schema_manifest,
    load_schema_manifest,
    overlay_search_paths,
    write_catalog_schema_manifest,
    write_cutout_schema_manifest,
    write_spectra_schema_manifest,
)

log = logging.getLogger(__name__)

MASTER_META_VERSION = "1"
REGISTRY_DIRNAME = "registry"
REGISTRY_FILENAME = "surveys.parquet"

_MASTER_QA_COLUMNS = frozenset(
    {
        "sep_arcsec",
        "sep_arcsec_1",
        "sep_arcsec_2",
        "match_rank",
        "rank",
        "healpix_npix",
        "npix",
        "healpix_order",
        "primary_survey",
    }
)


def registry_root(lake_root: Path | str, *, shared_subdir: str = REGISTRY_DIRNAME) -> Path:
    return Path(lake_root) / "shared" / shared_subdir


def registry_path(lake_root: Path | str) -> Path:
    return registry_root(lake_root) / REGISTRY_FILENAME


def master_meta_path(master_parquet: Path | str) -> Path:
    """Sidecar path: ``master.parquet`` → ``master.meta.json``."""
    p = Path(master_parquet)
    return p.with_suffix(".meta.json")


def read_parquet_column_names(path: Path | str) -> list[str]:
    return list(pq.read_schema(str(path)).names)


def _is_likely_id_column(name: str) -> bool:
    lower = name.lower()
    if lower in _MASTER_QA_COLUMNS:
        return False
    if lower.endswith("_zarr_row") or (lower.endswith("_row") and "id" not in lower):
        return False
    if lower.endswith("_index"):
        return False
    return (
        lower.endswith("_id")
        or lower.endswith("_targetid")
        or lower.endswith("_source_id")
        or lower in ("source_id", "targetid", "objid")
    )


def iter_catalog_surveys(catalogs_root: Path) -> Iterator[tuple[str, Path]]:
    if not catalogs_root.is_dir():
        return
    for p in sorted(catalogs_root.iterdir()):
        if not p.is_dir() or p.name == "crossmatch":
            continue
        if (p / "catalog_info.json").is_file() or any(p.glob("Norder=*")):
            yield p.name, p


def iter_modality_surveys(layer_root: Path, info_name: str) -> Iterator[tuple[str, Path]]:
    if not layer_root.is_dir():
        return
    for p in sorted(layer_root.iterdir()):
        if p.is_dir() and ((p / info_name).is_file() or any(p.glob("Norder=*"))):
            yield p.name, p


def _iter_zarr_tiles(survey_root: Path) -> Iterator[Path]:
    from data_lake.tile_walk import iter_tile_paths

    yield from iter_tile_paths(survey_root, ".zarr")


def _zarr_tile_n_sources(tile_path: Path) -> int | None:
    """Row count for one spectrum/cutout tile (reads ``source_id`` array metadata only)."""
    from data_lake.ingest.fits_to_parquet import LAKE_JOIN_ID_COLUMN

    meta_path = tile_path / LAKE_JOIN_ID_COLUMN / "zarr.json"
    if not meta_path.is_file():
        meta_path = tile_path / LAKE_JOIN_ID_COLUMN / "zarr.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            shape = meta.get("shape")
            if shape:
                return int(shape[0])
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
            log.debug(
                "Could not read Zarr array metadata at %s: %s", meta_path, exc,
            )
    try:
        import zarr

        root = zarr.open_group(
            store=zarr.storage.LocalStore(str(tile_path)),
            mode="r",
            zarr_format=3,
        )
        from data_lake.ingest.zarr_ids import zarr_join_array

        return int(zarr_join_array(root).shape[0])
    except Exception:
        log.debug("Could not count sources in Zarr tile %s", tile_path, exc_info=True)
        return None


def _count_zarr_sources(survey_root: Path) -> int | None:
    """Sum ``source_id`` lengths across all ``Npix=*.zarr`` tiles under a survey."""
    total = 0
    n_tiles = 0
    for tile in _iter_zarr_tiles(survey_root):
        n = _zarr_tile_n_sources(tile)
        if n is None:
            log.warning("Skipping unreadable Zarr tile for row count: %s", tile)
            continue
        total += n
        n_tiles += 1
    return total if n_tiles else None


def _count_parquet_tiles(survey_root: Path) -> int:
    return sum(1 for _ in survey_root.rglob("Npix=*.parquet"))


FOOTER_READ_THREADS = 16
"""Concurrent footer reads when summing tile row counts (I/O-bound; latency on Lustre)."""


def _parquet_tree_stats(survey_root: Path) -> tuple[int | None, int]:
    """Return ``(total_rows, n_tiles)`` from one directory walk and the tile footers.

    ``total_rows`` is ``None`` when any footer cannot be read.
    """
    paths = list(survey_root.rglob("Npix=*.parquet"))
    if not paths:
        return 0, 0
    from concurrent.futures import ThreadPoolExecutor

    def rows(path: Path) -> int:
        return int(pq.read_metadata(str(path)).num_rows)

    try:
        with ThreadPoolExecutor(max_workers=min(FOOTER_READ_THREADS, len(paths))) as pool:
            total = sum(pool.map(rows, paths))
    except Exception:
        log.debug(
            "Could not sum Parquet footers under %s", survey_root, exc_info=True,
        )
        return None, len(paths)
    return total, len(paths)


def _sum_parquet_rows(survey_root: Path) -> int | None:
    """Sum row counts from Parquet footers (no full column read)."""
    return _parquet_tree_stats(survey_root)[0]


def _count_zarr_tiles(survey_root: Path) -> int:
    return sum(1 for _ in _iter_zarr_tiles(survey_root))


def _wcs_summary(wcs: Any) -> str | None:
    if not isinstance(wcs, dict) or not wcs:
        return None
    parts: list[str] = []
    for key in ("ctype", "unit", "air_or_vacuum"):
        val = wcs.get(key)
        if val:
            parts.append(str(val))
    return "/".join(parts) if parts else None


def _truncate_link_id_mode(mode: str | None, *, max_len: int = 24) -> str:
    if not mode:
        return "—"
    if len(mode) <= max_len:
        return mode
    return mode[: max_len - 1] + "…"


def _filesystem_registry_fields(
    lake_root: Path,
    survey: str,
    survey_root: Path,
    modality: str,
) -> dict[str, Any]:
    if modality == MODALITY_CATALOG:
        n_tiles = _count_parquet_tiles(survey_root)
        has_aggregate_metadata = (survey_root / "_metadata").is_file()
    else:
        n_tiles = _count_zarr_tiles(survey_root)
        has_aggregate_metadata = None

    return {
        "n_tiles": n_tiles if n_tiles else None,
        "has_aggregate_metadata": has_aggregate_metadata,
        "has_ingest_checkpoint": (survey_root / ".ingest_checkpoint.json").is_file(),
        "has_ingest_inflight": (survey_root / ".ingest_inflight.json").is_file(),
        "has_column_overlay": any(
            p.is_file() for p in overlay_search_paths(lake_root, survey, modality)
        ),
    }


def _annotate_healpix_order_match(rows: list[dict[str, Any]]) -> None:
    """Set ``healpix_order_match`` on catalog/spectra rows when both layers exist."""
    orders_by_survey: dict[str, dict[str, int | None]] = {}
    for row in rows:
        survey = str(row["survey"])
        modality = str(row["modality"])
        order = row.get("healpix_order")
        orders_by_survey.setdefault(survey, {})[modality] = (
            int(order) if order is not None else None
        )

    for row in rows:
        modality = str(row["modality"])
        if modality not in (MODALITY_CATALOG, MODALITY_SPECTRA):
            row["healpix_order_match"] = None
            continue
        orders = orders_by_survey.get(str(row["survey"]), {})
        cat_order = orders.get(MODALITY_CATALOG)
        spec_order = orders.get(MODALITY_SPECTRA)
        if cat_order is None or spec_order is None:
            row["healpix_order_match"] = None
        else:
            row["healpix_order_match"] = cat_order == spec_order


def _format_sky_columns(row: dict[str, Any]) -> str:
    ra = row.get("ra_column")
    dec = row.get("dec_column")
    if ra and dec:
        return f"{ra}/{dec}"
    return "—"


def _spectrum_sky_meta_status(row: dict[str, Any]) -> str | None:
    """Compact label for Zarr sky provenance meta (ra_key, dec_key, ra, dec, source_file)."""
    meta_fields = row.get("meta_fields")
    if not meta_fields:
        return None
    present = {str(f) for f in meta_fields}
    expected = set(SPECTRUM_SKY_META_FIELDS)
    if expected <= present:
        return "sky_meta"
    if present & expected:
        return "sky_meta?"
    return None


def _format_spectrum_meta_fields(row: dict[str, Any], *, max_len: int = 48) -> str:
    """Comma-separated Zarr meta field names for spectra (truncated)."""
    meta_fields = row.get("meta_fields")
    if not meta_fields:
        return "—"
    text = ",".join(str(f) for f in meta_fields)
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _format_modality_detail(row: dict[str, Any]) -> str:
    modality = row.get("modality")
    if modality == MODALITY_CATALOG:
        return _truncate_link_id_mode(row.get("link_id_mode"))
    if modality == MODALITY_SPECTRA:
        parts: list[str] = []
        n_pix = row.get("n_pix")
        if n_pix is not None:
            parts.append(f"n={n_pix}")
        wl = row.get("wavelength_mode")
        if wl:
            parts.append(str(wl))
        if row.get("has_resolution"):
            parts.append("res")
        sky_meta = _spectrum_sky_meta_status(row)
        if sky_meta:
            parts.append(sky_meta)
        n_meta = row.get("n_meta_fields")
        if n_meta is not None:
            parts.append(f"m={n_meta}")
        return " ".join(parts) if parts else "—"
    if modality == MODALITY_CUTOUT:
        n_bands = row.get("n_bands")
        height = row.get("height")
        width = row.get("width")
        if n_bands is not None and height is not None and width is not None:
            return f"{n_bands}x{height}x{width}"
    if modality == MODALITY_CROSSMATCH:
        mode = row.get("match_mode")
        col_a = row.get("match_col_a")
        col_b = row.get("match_col_b")
        # Infer column mode from the tree name when match_mode was dropped
        # (mixed Arrow schemas from heterogeneous from_pylist).
        if mode != "column" and (not col_a or not col_b):
            from data_lake.io.crossmatch import parse_column_crossmatch_dirname

            parsed = parse_column_crossmatch_dirname(str(row.get("survey") or ""))
            if parsed is not None:
                mode = "column"
                if not col_a:
                    col_a = parsed[2]
                if not col_b:
                    col_b = parsed[3]
            elif not mode:
                mode = "sky"
        if mode == "column":
            if col_a and col_b:
                return f"col:{col_a}:{col_b}"
            return "col"
        radius = row.get("match_radius_arcsec")
        if radius is not None:
            return f"r={radius}\""
        return "sky"
    return "—"


def _load_catalog_manifest_or_none(catalog_root: Path, survey: str) -> dict[str, Any] | None:
    path = catalog_root / MANIFEST_FILENAME
    if path.is_file():
        return load_catalog_schema_manifest(catalog_root)
    info_path = catalog_root / "catalog_info.json"
    if not info_path.is_file():
        return None
    with open(info_path) as fh:
        info = json.load(fh)
    try:
        write_catalog_schema_manifest(
            catalog_root,
            survey,
            healpix_order=require_healpix_order(info, str(info_path)),
            ra_column=str(info.get("ra_column", "ra")),
            dec_column=str(info.get("dec_column", "dec")),
            link_id_mode=str(info.get("link_id_mode", "sequential")),
            total_rows=info.get("total_rows"),
        )
        return load_catalog_schema_manifest(catalog_root)
    except Exception as exc:
        log.warning("Could not build manifest for %s: %s", survey, exc)
        return None


def guess_master_meta(
    master_parquet: Path | str,
    lake_root: Path | str,
    *,
    primary_survey: str | None = None,
) -> dict[str, Any]:
    """Infer partner mapping from master column names + on-disk catalog manifests."""
    master_parquet = Path(master_parquet)
    lake_root = Path(lake_root)
    columns = read_parquet_column_names(master_parquet)

    from data_lake.schema_registry import CATALOGS_LAYER, PRODUCTS_LAYER
    manifests: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for layer in (CATALOGS_LAYER, PRODUCTS_LAYER):
        for survey, root in iter_catalog_surveys(lake_root / layer):
            if survey in seen:
                continue
            seen.add(survey)
            m = _load_catalog_manifest_or_none(root, survey)
            if m is not None:
                manifests[survey] = m

    partners: list[dict[str, str]] = []
    used_surveys: set[str] = set()

    for col in columns:
        if not _is_likely_id_column(col):
            continue
        col_lower = col.lower().replace("-", "_")
        best: tuple[str, str] | None = None

        for survey, manifest in manifests.items():
            if survey in used_surveys:
                continue
            cat_id = manifest["link_id_column"]
            cat_lower = cat_id.lower()
            survey_key = survey.lower().replace("-", "_")

            if col_lower == cat_lower or col == cat_id:
                best = (survey, cat_id)
                break
            if col_lower.endswith(f"_{cat_lower}") or col_lower == f"{survey_key}_{cat_lower}":
                best = (survey, cat_id)
                break
            tokens = [t for t in survey_key.split("_") if len(t) > 2]
            if tokens and all(t in col_lower for t in tokens[:2]):
                best = (survey, cat_id)
                break
            if any(t in col_lower for t in tokens):
                best = (survey, cat_id)
                break

        if best is not None:
            used_surveys.add(best[0])
            partners.append(
                {
                    "survey": best[0],
                    "master_column": col,
                    "catalog_id_column": best[1],
                }
            )

    if primary_survey is None and partners:
        primary_survey = partners[0]["survey"]

    return {
        "meta_version": MASTER_META_VERSION,
        "master_parquet": str(master_parquet),
        "primary_survey": primary_survey,
        "partners": partners,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inferred": True,
    }


def load_master_meta(
    master_parquet: Path | str,
    lake_root: Path | str,
    *,
    allow_guess: bool = True,
) -> dict[str, Any]:
    master_parquet = Path(master_parquet)
    meta_path = master_meta_path(master_parquet)
    if meta_path.is_file():
        with open(meta_path, encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("inferred", False)
        return data
    if allow_guess:
        return guess_master_meta(master_parquet, lake_root)
    raise FileNotFoundError(
        f"No master metadata at {meta_path}. "
        "Create it manually or re-run with default guess enabled."
    )


def write_master_meta(master_parquet: Path | str, meta: dict[str, Any]) -> Path:
    master_parquet = Path(master_parquet)
    out = master_meta_path(master_parquet)
    meta = dict(meta)
    meta["meta_version"] = MASTER_META_VERSION
    meta["master_parquet"] = str(master_parquet)
    meta["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["inferred"] = False
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return out


def _catalog_registry_row(
    lake_root: Path,
    survey: str,
    survey_root: Path,
) -> dict[str, Any]:
    info_path = survey_root / "catalog_info.json"
    info: dict[str, Any] = {}
    if info_path.is_file():
        with open(info_path) as fh:
            info = json.load(fh)

    manifest_rel = None
    manifest_path = survey_root / MANIFEST_FILENAME
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest_rel = str(manifest_path.relative_to(lake_root))
        with open(manifest_path) as fh:
            manifest = json.load(fh)

    row: dict[str, Any] = {
        "survey": survey,
        "modality": MODALITY_CATALOG,
        "kind": info.get("kind") or CATALOG_KIND_INGESTED,
        "product_subtype": info.get("product_subtype"),
        "lifecycle": info.get("lifecycle") or "static",
        "finalized": info.get("finalized"),
        "source_area": info.get("source_area"),
        "path": str(survey_root.relative_to(lake_root)),
        "healpix_order": require_healpix_order(info, str(info_path)),
        "link_id_column": manifest.get("link_id_column") or info.get("link_id_column"),
        "ra_column": manifest.get("ra_column") or info.get("ra_column"),
        "dec_column": manifest.get("dec_column") or info.get("dec_column"),
        "link_id_mode": manifest.get("link_id_mode") or info.get("link_id_mode"),
        "native_id_column": info.get("native_id_column"),
        "redshift_column": manifest.get("redshift_column"),
        "allow_incomplete_link_id": info.get("allow_incomplete_link_id"),
        "ingest_streaming": info.get("ingest_streaming"),
        "epoch": info.get("epoch"),
        "schema_version": info.get("schema_version"),
        "created_utc": info.get("created_utc"),
        "n_columns": info.get("total_columns") or manifest.get("n_columns"),
        "total_rows": info.get("total_rows") or manifest.get("total_rows"),
        "manifest_path": manifest_rel,
        "has_schema_manifest": manifest_path.is_file(),
    }
    row.update(_filesystem_registry_fields(lake_root, survey, survey_root, MODALITY_CATALOG))
    return row


def _load_layer_manifest_or_none(
    survey_root: Path,
    survey: str,
    modality: str,
) -> dict[str, Any] | None:
    path = survey_root / MANIFEST_FILENAME
    if path.is_file():
        return load_schema_manifest(survey_root)
    try:
        if modality == MODALITY_SPECTRA:
            write_spectra_schema_manifest(survey_root, survey)
        elif modality == MODALITY_CUTOUT:
            write_cutout_schema_manifest(survey_root, survey)
        else:
            return None
        return load_schema_manifest(survey_root)
    except Exception as exc:
        log.warning("Could not build %s manifest for %s: %s", modality, survey, exc)
        return None


def _info_registry_row(
    lake_root: Path,
    survey: str,
    survey_root: Path,
    modality: str,
    info_name: str,
) -> dict[str, Any] | None:
    info_path = survey_root / info_name
    if not info_path.is_file():
        return None
    with open(info_path) as fh:
        info = json.load(fh)

    manifest_rel = None
    n_columns = None
    source_id = "source_id"
    manifest_path = survey_root / MANIFEST_FILENAME
    manifest = _load_layer_manifest_or_none(survey_root, survey, modality)
    if manifest is not None:
        manifest_rel = str(manifest_path.relative_to(lake_root))
        n_columns = manifest.get("n_columns")
        source_id = manifest.get("link_id_column") or source_id
    if n_columns is None:
        n_columns = info.get("total_columns") or info.get("n_columns")

    total_rows: int | None = None
    if modality in (MODALITY_SPECTRA, MODALITY_CUTOUT):
        counted = _count_zarr_sources(survey_root)
        if counted is not None:
            total_rows = counted
        else:
            raw = info.get("total_spectra", info.get("total_rows"))
            total_rows = int(raw) if raw is not None else None

    row: dict[str, Any] = {
        "survey": survey,
        "modality": modality,
        # Same provenance axis as catalogs: primary ingest defaults to
        # "ingested"; homogenized spectra/cutouts write kind: "product".
        "kind": info.get("kind") or CATALOG_KIND_INGESTED,
        "product_subtype": info.get("product_subtype"),
        "path": str(survey_root.relative_to(lake_root)),
        "healpix_order": require_healpix_order(info, str(info_path)),
        "link_id_column": source_id,
        "ra_column": info.get("ra_column"),
        "dec_column": info.get("dec_column"),
        "n_columns": n_columns,
        "total_rows": total_rows,
        "manifest_path": manifest_rel or str(info_path.relative_to(lake_root)),
        "has_schema_manifest": manifest_path.is_file(),
        "schema_version": info.get("schema_version"),
        "created_utc": info.get("created_utc"),
        "on_duplicate_source_id": info.get("on_duplicate_source_id"),
        "compression": info.get("compression"),
        "zarr_format": info.get("zarr_format"),
    }
    row.update(_filesystem_registry_fields(lake_root, survey, survey_root, modality))

    if modality == MODALITY_SPECTRA:
        meta_fields = info.get("meta_fields")
        meta_list = [str(f) for f in meta_fields] if meta_fields else None
        row.update(
            {
                "n_pix": info.get("n_pix"),
                "wavelength_mode": info.get("wavelength_mode"),
                "has_resolution": bool(info.get("has_resolution")),
                "resolution_n_diag": info.get("resolution_n_diag"),
                "wcs_summary": _wcs_summary(info.get("wcs")),
                "meta_fields": meta_list,
                "n_meta_fields": len(meta_list) if meta_list else None,
                "spectrum_sky_meta_fields": (
                    [f for f in SPECTRUM_SKY_META_FIELDS if f in meta_list]
                    if meta_list
                    else None
                ),
                "has_spectrum_sky_meta": (
                    set(SPECTRUM_SKY_META_FIELDS) <= set(meta_list)
                    if meta_list
                    else None
                ),
            }
        )
    elif modality == MODALITY_CUTOUT:
        row.update(
            {
                "n_bands": info.get("n_bands"),
                "height": info.get("height"),
                "width": info.get("width"),
                "band_names": info.get("band_names"),
                "dtype": info.get("dtype"),
            }
        )

    return row


def _crossmatch_registry_rows(lake_root: Path) -> list[dict[str, Any]]:
    """One row per crossmatch tree under the top-level ``crossmatch/`` modality."""
    from data_lake.io.crossmatch import (
        find_column_crossmatch_roots,
        find_crossmatch_roots,
    )

    rows: list[dict[str, Any]] = []

    def _row_from_info(
        *,
        root: Path,
        survey_a: str,
        survey_b: str,
        match_mode: str,
        match_radius_arcsec: float | None,
        match_col_a: str | None = None,
        match_col_b: str | None = None,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {}
        info_path = root / "crossmatch_info.json"
        if info_path.is_file():
            try:
                with open(info_path) as fh:
                    info = json.load(fh)
            except (OSError, json.JSONDecodeError):
                info = {}
        # Prefer on-disk Parquet footers so a region-bounded re-run that shrank
        # crossmatch_info.json cannot hide matches still present on disk.
        total_rows, n_tiles = _parquet_tree_stats(root)
        return {
            "survey": root.name,
            "modality": MODALITY_CROSSMATCH,
            "kind": "crossmatch",
            "path": str(root.relative_to(lake_root)),
            "healpix_order": require_healpix_order(info, str(info_path)),
            "survey_a": info.get("survey_a", survey_a),
            "survey_b": info.get("survey_b", survey_b),
            "match_mode": info.get("match_mode", match_mode),
            "match_radius_arcsec": info.get(
                "match_radius_arcsec", match_radius_arcsec
            ),
            "match_col_a": info.get("match_col_a", match_col_a),
            "match_col_b": info.get("match_col_b", match_col_b),
            "match_backend": info.get("match_backend"),
            "total_rows": total_rows,
            "n_tiles": n_tiles,
            "schema_version": info.get("schema_version"),
            "created_utc": info.get("created_utc"),
        }

    for survey_a, survey_b, radius, root in find_crossmatch_roots(lake_root):
        rows.append(
            _row_from_info(
                root=root,
                survey_a=survey_a,
                survey_b=survey_b,
                match_mode="sky",
                match_radius_arcsec=radius,
            )
        )
    for survey_a, survey_b, col_a, col_b, root in find_column_crossmatch_roots(
        lake_root
    ):
        rows.append(
            _row_from_info(
                root=root,
                survey_a=survey_a,
                survey_b=survey_b,
                match_mode="column",
                match_radius_arcsec=None,
                match_col_a=col_a,
                match_col_b=col_b,
            )
        )
    return rows


def sum_crossmatch_rows_in_npix(
    catalog_root: Path | str,
    npix: set[int] | frozenset[int],
) -> tuple[int, int]:
    """Sum match rows / tiles whose ``Npix=`` is in *npix* (survey-A partition).

    Thin re-export of :func:`data_lake.discovery.engine.sum_crossmatch_rows_in_npix`
    so existing lake-registry callers keep working. Prefer
    :func:`data_lake.discovery.engine.sum_parquet_rows_in_npix` when
    ``healpix_order`` is known.
    """
    from data_lake.discovery.engine import sum_crossmatch_rows_in_npix as _sum

    return _sum(catalog_root, npix)


def _align_registry_row_keys(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pad rows so every dict shares the same keys before ``pa.Table.from_pylist``.

    PyArrow builds the schema from the *first* row only: keys that appear only on
    later rows (e.g. crossmatch ``match_mode`` / ``match_col_a`` after catalog rows)
    are silently dropped. Aligning keys first preserves the full union.
    """
    if not rows:
        return rows
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return [{key: row.get(key) for key in keys} for row in rows]


def build_lake_registry_table(lake_root: Path | str) -> pa.Table:
    """Scan the lake and build registry rows for all discovered surveys."""
    from data_lake.schema_registry import CATALOGS_LAYER, PRODUCTS_LAYER
    lake_root = Path(lake_root)
    rows: list[dict[str, Any]] = []

    seen_catalogs: set[str] = set()
    for survey, root in iter_catalog_surveys(lake_root / CATALOGS_LAYER):
        seen_catalogs.add(survey)
        rows.append(_catalog_registry_row(lake_root, survey, root))
    for survey, root in iter_catalog_surveys(lake_root / PRODUCTS_LAYER):
        if survey not in seen_catalogs:
            rows.append(_catalog_registry_row(lake_root, survey, root))

    for survey, root in iter_modality_surveys(lake_root / "spectra", "spectrum_info.json"):
        row = _info_registry_row(lake_root, survey, root, MODALITY_SPECTRA, "spectrum_info.json")
        if row:
            rows.append(row)

    for survey, root in iter_modality_surveys(lake_root / "cutouts", "cutout_info.json"):
        row = _info_registry_row(lake_root, survey, root, MODALITY_CUTOUT, "cutout_info.json")
        if row:
            rows.append(row)

    rows.extend(_crossmatch_registry_rows(lake_root))

    if rows:
        generated = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _annotate_healpix_order_match(rows)
        for row in rows:
            row["registry_generated_utc"] = generated

    if not rows:
        return pa.table(
            {
                "survey": pa.array([], type=pa.string()),
                "modality": pa.array([], type=pa.string()),
                "path": pa.array([], type=pa.string()),
            }
        )

    return pa.Table.from_pylist(_align_registry_row_keys(rows))


def refresh_lake_registry(lake_root: Path | str) -> Path:
    """Write ``shared/registry/surveys.parquet``."""
    lake_root = Path(lake_root)
    out_dir = registry_root(lake_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = registry_path(lake_root)
    table = build_lake_registry_table(lake_root)
    pq.write_table(table, str(out_path), compression="zstd")
    log.info("Wrote lake registry (%d rows) → %s", table.num_rows, out_path)

    # Refresh per-survey/per-modality tile indices so discovery (dl-region)
    # avoids full-tree rglob.
    try:
        from data_lake.discovery.tile_index import refresh_tile_indices

        summary = refresh_tile_indices(lake_root)
        log.info(
            "Refreshed tile indices: %s",
            ", ".join(f"{m}={n}" for m, n in summary.items()),
        )
    except Exception as exc:  # never fail registry refresh on index build
        log.warning("Tile index refresh failed: %s", exc)
    return out_path


def load_lake_registry(lake_root: Path | str) -> pa.Table:
    path = registry_path(lake_root)
    if not path.is_file():
        raise FileNotFoundError(
            f"No lake registry at {path}. Run: dl-refresh-lake-registry"
        )
    return pq.read_table(str(path))


def filter_lake_registry_table(
    table: pa.Table,
    modality: str | None,
) -> pa.Table:
    """Return registry rows for one modality (``catalog``, ``spectra``, ``cutout``)."""
    if modality is None:
        return table
    if "modality" not in table.schema.names:
        return table.slice(0, 0)
    import pyarrow.compute as pc

    return table.filter(pc.equal(table.column("modality"), modality))


def coalesce_registry_kinds(table: pa.Table) -> pa.Table:
    """Fill null ``kind`` with ``ingested`` (legacy spectra/cutout registry rows).

    Registries built before spectra/cutouts carried ``kind`` store null after
    key alignment with catalog rows. Missing kind always meant primary ingest.
    """
    if "kind" not in table.schema.names or table.num_rows == 0:
        return table
    import pyarrow.compute as pc

    col = table.column("kind")
    if col.null_count == 0:
        return table
    filled = pc.fill_null(col, CATALOG_KIND_INGESTED)
    idx = table.schema.get_field_index("kind")
    return table.set_column(idx, "kind", filled)


def filter_registry_by_kind(table: pa.Table, kind: str | None) -> pa.Table:
    """Return registry rows whose ``kind`` matches (``ingested``/``product``/``crossmatch``).

    Applies across modalities: catalogs, spectra, and cutouts all carry a
    provenance ``kind`` (primary ingest → ``ingested``; derived → ``product``).

    Legacy registries may have null ``kind`` on spectra/cutouts; those are
    treated as ``ingested``. A missing ``kind`` column is treated the same way
    for ``--kind ingested`` (all non-crossmatch rows).
    """
    if kind is None:
        return table
    import pyarrow.compute as pc

    if "kind" not in table.schema.names:
        if kind == CATALOG_KIND_INGESTED:
            if "modality" in table.schema.names:
                return table.filter(
                    pc.not_equal(table.column("modality"), MODALITY_CROSSMATCH)
                )
            return table
        if kind == "crossmatch" and "modality" in table.schema.names:
            return table.filter(pc.equal(table.column("modality"), MODALITY_CROSSMATCH))
        return table.slice(0, 0)

    table = coalesce_registry_kinds(table)
    return table.filter(pc.equal(table.column("kind"), kind))


def format_areas_block(lake_root: Path | str) -> str:
    """Render the areas/ block for ``dl-describe-lake --areas``."""
    from data_lake.discovery.areas import iter_areas

    areas = list(iter_areas(lake_root))
    if not areas:
        return "Areas: (none)"
    lines = ["Areas:"]
    for area in areas:
        region = area.data.get("region", {})
        rtype = region.get("type", "?")
        mods = ",".join(area.discover_modalities)
        surveys = area.discover_surveys
        surveys_str = surveys if isinstance(surveys, str) else ",".join(surveys)
        extras = []
        if area.crossmatch_plan:
            extras.append("crossmatch_plan")
        if area.gather:
            extras.append("gather")
        suffix = f"  [{', '.join(extras)}]" if extras else ""
        lines.append(
            f"  {area.area_id:<24} region={rtype:<6} surveys={surveys_str} "
            f"modalities={mods}{suffix}"
        )
    return "\n".join(lines)


_REGISTRY_MODALITY_ORDER = (
    MODALITY_CATALOG,
    MODALITY_SPECTRA,
    MODALITY_CUTOUT,
    MODALITY_CROSSMATCH,
)


def summarize_registry_row_counts(table: pa.Table) -> dict[str, Any]:
    """Sum ``total_rows`` from registry rows (no on-disk rescan)."""
    grand_total = 0
    by_modality: dict[str, int] = {}
    surveys_by_modality: dict[str, int] = {}
    unknown_by_modality: dict[str, int] = {}
    for row in table.to_pylist():
        modality = str(row.get("modality") or "?")
        surveys_by_modality[modality] = surveys_by_modality.get(modality, 0) + 1
        total = row.get("total_rows")
        if total is None:
            unknown_by_modality[modality] = unknown_by_modality.get(modality, 0) + 1
            continue
        n = int(total)
        grand_total += n
        by_modality[modality] = by_modality.get(modality, 0) + n
    return {
        "grand_total": grand_total,
        "by_modality": by_modality,
        "surveys_by_modality": surveys_by_modality,
        "unknown_by_modality": unknown_by_modality,
        "surveys_listed": int(table.num_rows),
        "surveys_unknown_rows": sum(unknown_by_modality.values()),
    }


def format_registry_count_footer(summary: dict[str, Any]) -> str:
    """Footer lines for ``--count-total`` (registry sums only)."""
    lines: list[str] = ["By modality:"]
    by_mod = summary.get("by_modality") or {}
    surveys_by_mod = summary.get("surveys_by_modality") or {}
    unknown_by_mod = summary.get("unknown_by_modality") or {}
    modalities_seen = set(surveys_by_mod) | set(by_mod)
    ordered = [m for m in _REGISTRY_MODALITY_ORDER if m in modalities_seen]
    ordered.extend(sorted(modalities_seen - set(ordered)))

    for mod in ordered:
        n_rows = by_mod.get(mod, 0)
        n_surveys = surveys_by_mod.get(mod, 0)
        n_unknown = unknown_by_mod.get(mod, 0)
        detail = f"{n_surveys} survey{'s' if n_surveys != 1 else ''}"
        if n_unknown:
            detail += f"; {n_unknown} without row count"
        lines.append(f"  {mod:<10} {n_rows:>14,} rows  ({detail})")

    unknown = int(summary.get("surveys_unknown_rows", 0))
    listed = int(summary.get("surveys_listed", 0))
    suffix = f" ({listed} entries"
    if unknown:
        suffix += f"; {unknown} without row count in registry"
    suffix += ")"
    lines.append(f"Total: {int(summary.get('grand_total', 0)):,} rows{suffix}")
    return "\n".join(lines)


def _pairing_summary_from_table(table: pa.Table) -> list[dict[str, Any]]:
    by_survey: dict[str, dict[str, Any]] = {}
    for row in table.to_pylist():
        by_survey.setdefault(str(row["survey"]), {})[str(row["modality"])] = row
    out: list[dict[str, Any]] = []
    for survey in sorted(by_survey):
        layers = by_survey[survey]
        cat = layers.get(MODALITY_CATALOG)
        spec = layers.get(MODALITY_SPECTRA)
        if cat is None or spec is None:
            continue
        out.append(
            {
                "survey": survey,
                "catalog_healpix_order": cat.get("healpix_order"),
                "spectra_healpix_order": spec.get("healpix_order"),
                "healpix_order_match": cat.get("healpix_order_match"),
            }
        )
    return out


def format_registry_pair_footer(table: pa.Table) -> str:
    """Catalog vs spectra ``healpix_order`` for surveys present in both layers."""
    by_survey: dict[str, dict[str, Any]] = {}
    for row in table.to_pylist():
        survey = str(row["survey"])
        modality = str(row["modality"])
        by_survey.setdefault(survey, {})[modality] = row

    lines = ["", "Catalog + spectra pairing (healpix_order):"]
    any_pairs = False
    for survey in sorted(by_survey):
        layers = by_survey[survey]
        cat = layers.get(MODALITY_CATALOG)
        spec = layers.get(MODALITY_SPECTRA)
        if cat is None or spec is None:
            continue
        any_pairs = True
        cat_order = cat.get("healpix_order")
        spec_order = spec.get("healpix_order")
        match = cat.get("healpix_order_match")
        if match is True:
            status = "match"
        elif match is False:
            status = "MISMATCH"
        else:
            status = "—"
        lines.append(
            f"  {survey:<24} catalog={cat_order}  spectra={spec_order}  ({status})"
        )
    if not any_pairs:
        lines.append("  (no survey with both catalog and spectra rows)")
    return "\n".join(lines)


def format_lake_registry_table(
    table: pa.Table,
    *,
    count_total: bool = False,
    verbose: bool = False,
    pair_surveys: bool = False,
) -> str:
    import polars as pl

    df = pl.from_arrow(table).sort(["modality", "survey"])
    lines: list[str] = []

    if verbose:
        header = (
            f"{'survey':<20} {'mod':<8} {'order':>5} {'rows':>10} {'tiles':>6} "
            f"{'sky':<18} {'detail':<22} {'id_col':<14} {'link_mode':<20} "
            f"ckpt infl ovly man"
        )
        lines.extend([header, "-" * len(header)])
        for row in df.iter_rows(named=True):
            rows_s = f"{row['total_rows']:,}" if row.get("total_rows") is not None else "—"
            order_s = str(row["healpix_order"]) if row.get("healpix_order") is not None else "—"
            tiles_s = str(row["n_tiles"]) if row.get("n_tiles") is not None else "—"
            ckpt = "Y" if row.get("has_ingest_checkpoint") else "."
            infl = "Y" if row.get("has_ingest_inflight") else "."
            ovly = "Y" if row.get("has_column_overlay") else "."
            manifest = "Y" if row.get("has_schema_manifest") else "."
            link_mode = _truncate_link_id_mode(row.get("link_id_mode"), max_len=18)
            lines.append(
                f"{row['survey']:<20} {row['modality']:<8} {order_s:>5} {rows_s:>10} "
                f"{tiles_s:>6} {_format_sky_columns(row):<18} "
                f"{_format_modality_detail(row):<22} "
                f"{str(row.get('link_id_column') or '—'):<14} {link_mode:<20} "
                f"{ckpt:>4} {infl:>4} {ovly:>4} {manifest:>3}"
            )
            path = row.get("path")
            if path:
                lines.append(f"    path: {path}")
            if row.get("modality") == MODALITY_CATALOG and row.get("native_id_column"):
                lines.append(f"    native_id: {row['native_id_column']}")
            if row.get("modality") == MODALITY_SPECTRA and row.get("wcs_summary"):
                lines.append(f"    wcs: {row['wcs_summary']}")
            if row.get("modality") == MODALITY_SPECTRA and row.get("meta_fields"):
                lines.append(f"    meta_fields: {_format_spectrum_meta_fields(row, max_len=120)}")
                sky = row.get("spectrum_sky_meta_fields")
                if sky:
                    lines.append(
                        f"    spectrum_sky_meta: {', '.join(sky)}"
                        " (per-source FITS sky provenance in Zarr meta)"
                    )
                elif row.get("has_spectrum_sky_meta") is False:
                    lines.append(
                        "    spectrum_sky_meta: — (re-ingest for ra_key/dec_key/ra/dec/source_file)"
                    )
    else:
        survey_w = max(24, max((len(str(s)) for s in df["survey"].to_list()), default=0))
        header = (
            f"{'survey':<{survey_w}} {'modality':<10} {'order':>5} {'cols':>6} {'rows':>14}  "
            f"{'sky':<16} {'detail':<18} {'id_col':<12} mf"
        )
        lines.extend([header, "-" * max(108, len(header))])
        for row in df.iter_rows(named=True):
            rows_s = f"{row['total_rows']:,}" if row.get("total_rows") is not None else "—"
            cols_s = str(row["n_columns"]) if row.get("n_columns") is not None else "—"
            order_s = str(row["healpix_order"]) if row.get("healpix_order") is not None else "—"
            manifest = "Y" if row.get("has_schema_manifest") else "."
            lines.append(
                f"{row['survey']:<{survey_w}} {row['modality']:<10} {order_s:>5} {cols_s:>6} "
                f"{rows_s:>14}  {_format_sky_columns(row):<16} "
                f"{_format_modality_detail(row):<18} "
                f"{str(row.get('link_id_column') or '—'):<12} {manifest}"
            )

    if count_total:
        sep = "-" * (len(lines[0]) if lines else 90)
        lines.append(sep)
        lines.append(format_registry_count_footer(summarize_registry_row_counts(table)))
    if pair_surveys:
        lines.append(format_registry_pair_footer(table))
    return "\n".join(lines)


def format_master_report(
    master_parquet: Path | str,
    meta: dict[str, Any],
    lake_root: Path | str,
    *,
    column_limit: int = 15,
) -> str:
    master_parquet = Path(master_parquet)
    lake_root = Path(lake_root)
    cols = read_parquet_column_names(master_parquet)
    meta_path = master_meta_path(master_parquet)

    lines = [
        f"Master Parquet: {master_parquet}",
        f"Master columns ({len(cols)}): {', '.join(cols[:column_limit])}"
        + (f" … (+{len(cols) - column_limit})" if len(cols) > column_limit else ""),
        f"Metadata: {meta_path} ({'found' if meta_path.is_file() else 'not on disk; ' + ('guessed' if meta.get('inferred') else 'missing')})",
        f"Primary survey: {meta.get('primary_survey')}",
        "",
        f"{'survey':<20} {'master_column':<24} {'catalog_id_column':<20} {'n_cols':>6}",
        "-" * 74,
    ]

    for p in meta.get("partners", []):
        survey = p["survey"]
        n_cols = "—"
        manifest_path = lake_root / "catalogs" / survey / MANIFEST_FILENAME
        if manifest_path.is_file():
            with open(manifest_path) as fh:
                n_cols = str(json.load(fh).get("n_columns", "—"))
        lines.append(
            f"{survey:<20} {p['master_column']:<24} {p['catalog_id_column']:<20} {n_cols:>6}"
        )

    lines.extend(
        [
            "",
            "Per-survey column manifests (dl-describe-survey <name>):",
        ]
    )
    for p in meta.get("partners", []):
        survey = p["survey"]
        root = lake_root / "catalogs" / survey
        try:
            manifest = load_catalog_schema_manifest(root)
            lines.append("")
            lines.append(format_manifest_table(manifest, limit=8))
        except FileNotFoundError:
            lines.append(f"\n  {survey}: no schema_manifest.json (run dl-describe-survey {survey} --rebuild)")

    return "\n".join(lines)


try:
    import click

    from data_lake import __version__ as _package_version
    from data_lake.cli_utils import (
        config_option,
        configure_cli_logging,
        load_optional_config,
        log_file_option,
        logging_options,
        quiet_option,
        resolve_log_level,
        validate_quiet_verbose,
    )

    def _resolve_lake_root(output_root: Path | None, config_path: Path | None) -> Path:
        cfg = load_optional_config(config_path)
        if cfg is None and output_root is None:
            raise click.UsageError(
                "Provide OUTPUT_ROOT or set DATA_LAKE_CONFIG / lake_config.toml."
            )
        return Path(output_root) if output_root is not None else cfg.lake.root

    @click.command("dl-refresh-lake-registry")
    @click.argument("output_root", type=click.Path(path_type=Path), required=False)
    @config_option
    @logging_options
    def cli_refresh(
        output_root: Path | None,
        config_path: Path | None,
        log_file: Path | None,
        quiet: bool,
        verbose: bool,
    ) -> None:
        """Scan catalogs/spectra/cutouts and write shared/registry/surveys.parquet."""
        validate_quiet_verbose(quiet, verbose)
        configure_cli_logging(
            level=resolve_log_level(quiet=quiet, verbose=verbose),
            quiet=quiet,
            log_file=log_file,
        )
        lake_root = _resolve_lake_root(output_root, config_path)
        out = refresh_lake_registry(lake_root)
        click.echo(f"Wrote {out} ({pq.read_metadata(str(out)).num_rows} surveys/modalities)")

    @click.command("dl-describe-lake")
    @click.version_option(version=_package_version, prog_name="astro-data-lake")
    @click.argument("output_root", type=click.Path(path_type=Path), required=False)
    @config_option
    @click.option(
        "--refresh",
        is_flag=True,
        help="Rebuild shared/registry/surveys.parquet before printing.",
    )
    @click.option(
        "--modality",
        default=None,
        type=click.Choice(
            [MODALITY_CATALOG, MODALITY_SPECTRA, MODALITY_CUTOUT, MODALITY_CROSSMATCH]
        ),
        help="Show only one modality's rows (default: all).",
    )
    @click.option(
        "--kind",
        default=None,
        type=click.Choice(["ingested", "product", "crossmatch"]),
        help=(
            "Filter by provenance kind across modalities "
            "(ingested/product catalogs, spectra, cutouts; or crossmatch)."
        ),
    )
    @click.option(
        "--areas",
        "show_areas",
        is_flag=True,
        help="Append the areas/ block (logical groupings; metadata only).",
    )
    @click.option(
        "--count-total",
        is_flag=True,
        help="Append grand total of registry total_rows (sum only; use --refresh to rescan).",
    )
    @click.option("--json", "as_json", is_flag=True, help="Emit registry as JSON.")
    @click.option(
        "--verbose",
        is_flag=True,
        help=(
            "Wide table columns (path, tiles, ingest sidecars, link_id_mode, "
            "WCS summary, …). This is not DEBUG logging — this command has no "
            "-v log flag; use -q/--log-file for logging only."
        ),
    )
    @click.option(
        "--pair-surveys",
        is_flag=True,
        help="Footer: catalog vs spectra healpix_order per survey name.",
    )
    @log_file_option
    @quiet_option
    def cli_describe_lake(
        output_root: Path | None,
        config_path: Path | None,
        refresh: bool,
        modality: str | None,
        kind: str | None,
        show_areas: bool,
        count_total: bool,
        as_json: bool,
        verbose: bool,
        pair_surveys: bool,
        log_file: Path | None,
        quiet: bool,
    ) -> None:
        """List surveys and modalities on disk (registry index)."""
        # --verbose here means wide table output, not DEBUG logging.
        configure_cli_logging(
            level=resolve_log_level(quiet=quiet, verbose=False),
            quiet=quiet,
            log_file=log_file,
        )
        lake_root = _resolve_lake_root(output_root, config_path)
        if refresh or not registry_path(lake_root).is_file():
            refresh_lake_registry(lake_root)
        # Coalesce legacy null kinds so --json / text show ingested for
        # spectra/cutouts even before the user re-runs --refresh.
        table = coalesce_registry_kinds(load_lake_registry(lake_root))
        table = filter_lake_registry_table(table, modality)
        table = filter_registry_by_kind(table, kind)
        summary = summarize_registry_row_counts(table) if count_total else None
        if as_json:
            payload: dict[str, Any] = {"entries": table.to_pylist()}
            if count_total:
                payload["summary"] = summary
            if pair_surveys:
                payload["pairing"] = _pairing_summary_from_table(table)
            if show_areas:
                from data_lake.discovery.areas import iter_areas

                payload["areas"] = [a.data for a in iter_areas(lake_root)]
            click.echo(json.dumps(payload, indent=2, default=str))
        else:
            click.echo(
                format_lake_registry_table(
                    table,
                    count_total=count_total,
                    verbose=verbose,
                    pair_surveys=pair_surveys,
                ),
            )
            if show_areas:
                click.echo("\n" + format_areas_block(lake_root))

    @click.command("dl-describe-master")
    @click.argument("master_parquet", type=click.Path(exists=True, path_type=Path))
    @click.argument("output_root", type=click.Path(path_type=Path), required=False)
    @config_option
    @click.option(
        "--write-meta",
        is_flag=True,
        help="Save guessed or loaded mapping to <master>.meta.json.",
    )
    @click.option(
        "--primary-survey",
        default=None,
        help="Primary survey name when guessing metadata.",
    )
    @click.option("--json", "as_json", is_flag=True, help="Emit master metadata as JSON.")
    @logging_options
    def cli_describe_master(
        master_parquet: Path,
        output_root: Path | None,
        config_path: Path | None,
        write_meta: bool,
        primary_survey: str | None,
        as_json: bool,
        log_file: Path | None,
        quiet: bool,
        verbose: bool,
    ) -> None:
        """Show master association columns mapped to per-survey catalog schemas."""
        validate_quiet_verbose(quiet, verbose)
        configure_cli_logging(
            level=resolve_log_level(quiet=quiet, verbose=verbose),
            quiet=quiet,
            log_file=log_file,
        )
        lake_root = _resolve_lake_root(output_root, config_path)
        meta = load_master_meta(master_parquet, lake_root, allow_guess=True)
        if primary_survey:
            meta["primary_survey"] = primary_survey
        if write_meta:
            write_master_meta(master_parquet, meta)
            meta["inferred"] = False
            click.echo(f"Wrote {master_meta_path(master_parquet)}", err=True)
        if as_json:
            click.echo(json.dumps(meta, indent=2))
        else:
            click.echo(format_master_report(master_parquet, meta, lake_root))

except ImportError:
    cli_refresh = None  # type: ignore[misc, assignment]
    cli_describe_lake = None
    cli_describe_master = None
