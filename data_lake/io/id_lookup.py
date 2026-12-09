"""
Bulk source_id → (npix, local_index) resolution for spectra and cutouts.

Combines batched DuckDB catalog queries with optional vectorised Zarr tile scans.

Tile-scan policy (``tile_scan``):

* ``"auto"`` (default) — when the attached catalog carries the modality's
  index columns it is authoritative: IDs it does not link are reported as
  missing, without opening Zarr tiles.  Tiles are scanned only when there is
  no catalog or it has no index columns.
* ``"always"`` — also scan tiles for IDs the catalog does not link (stale
  catalog, e.g. spectra ingested since the last ``dl-rebuild-catalog-indices``).
* ``"never"`` — never scan; unresolved IDs are missing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    import pyarrow as pa

    from data_lake.io.catalog import CatalogAccessor

log = logging.getLogger(__name__)

ModalityKind = Literal["spectrum", "cutout"]
TileScanPolicy = Literal["auto", "always", "never"]
TILE_SCAN_POLICIES: tuple[str, ...] = ("auto", "always", "never")


def sorted_id_mask(sorted_ids: np.ndarray, values: "pa.Array | pa.ChunkedArray") -> np.ndarray:
    """Boolean mask of *values* present in *sorted_ids* (sorted, unique int64); nulls are False.

    ``O(n log N)`` per call with no per-call hash build, so one ID array can be
    shared across every tile of a scan.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    arr = values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values
    n = len(arr)
    if n == 0 or sorted_ids.size == 0:
        return np.zeros(n, dtype=bool)
    valid = arr.is_valid().to_numpy(zero_copy_only=False)
    vals = pc.cast(pc.fill_null(arr, 0), pa.int64()).to_numpy(zero_copy_only=False)
    pos = np.searchsorted(sorted_ids, vals)
    np.minimum(pos, sorted_ids.size - 1, out=pos)
    return (sorted_ids[pos] == vals) & valid


@dataclass(frozen=True)
class SourceIdColumns:
    """Catalog column values keyed by sorted unique ``_source_id`` (Arrow, no per-ID objects).

    Row *i* of :attr:`table` belongs to ``ids[i]``.  Build with
    :meth:`CatalogAccessor.columns_for_source_ids`.
    """

    ids: np.ndarray
    table: "pa.Table"

    def __len__(self) -> int:
        return int(self.ids.size)

    @property
    def column_names(self) -> list[str]:
        return list(self.table.column_names)

    def take(self, name: str, source_ids: np.ndarray) -> "pa.Array":
        """Values of *name* for *source_ids* (any order, repeats allowed); null when absent."""
        return self.take_columns([name], source_ids)[name]

    def take_columns(self, names: Sequence[str], source_ids: np.ndarray) -> dict[str, "pa.Array"]:
        """Like :meth:`take` for several columns, resolving positions once."""
        import pyarrow as pa

        sids = np.asarray(source_ids, dtype=np.int64)
        if self.ids.size == 0 or sids.size == 0:
            return {n: pa.nulls(sids.size, type=self.table.schema.field(n).type) for n in names}
        pos = np.searchsorted(self.ids, sids)
        np.minimum(pos, self.ids.size - 1, out=pos)
        found = self.ids[pos] == sids
        indices = pa.array(pos) if found.all() else pa.array(pos, mask=~found)
        return {n: self.table.column(n).take(indices).combine_chunks() for n in names}

    def to_dict(self, name: str) -> dict[int, object]:
        """``{source_id: value}`` for *name* (Python objects; small lookups only)."""
        return dict(zip(self.ids.tolist(), self.table.column(name).to_pylist()))


def sorted_source_id_columns(table: "pa.Table", id_column: str) -> SourceIdColumns:
    """Sort *table* by *id_column*, drop null and repeated IDs (first kept)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    table = table.filter(pc.is_valid(table.column(id_column)))
    ids = table.column(id_column).to_numpy().astype(np.int64, copy=False)
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    keep = np.ones(ids.size, dtype=bool)
    keep[1:] = ids[1:] != ids[:-1]
    rows = order[keep]
    values = table.drop_columns([id_column]).take(pa.array(rows)).combine_chunks()
    return SourceIdColumns(ids=ids[keep], table=values)


def _index_columns(kind: ModalityKind, healpix_order: int) -> tuple[str, str, str]:
    """Return (index_col, npix_col, fallback_hp_col) for a modality."""
    index_col = f"_{kind}_index"
    npix_col = f"_{kind}_npix"
    hp_col = f"_healpix_order{healpix_order}"
    return index_col, npix_col, hp_col


def validate_tile_scan(tile_scan: str) -> TileScanPolicy:
    if tile_scan not in TILE_SCAN_POLICIES:
        raise ValueError(f"tile_scan must be one of {TILE_SCAN_POLICIES}, got {tile_scan!r}")
    return tile_scan  # type: ignore[return-value]


def catalog_links_modality(catalog: CatalogAccessor | None, kind: ModalityKind) -> bool:
    """True when *catalog* has the index and tile columns to resolve *kind* IDs."""
    if catalog is None:
        return False
    index_col, npix_col, hp_col = _index_columns(kind, catalog.healpix_order)
    cols = catalog.columns
    return index_col in cols and (npix_col in cols or hp_col in cols)


def _scan_allowed(catalog: CatalogAccessor | None, kind: ModalityKind, tile_scan: str) -> bool:
    policy = validate_tile_scan(tile_scan)
    if policy == "always":
        return True
    if policy == "never":
        return False
    return not catalog_links_modality(catalog, kind)


def catalog_single_lookup(
    catalog: CatalogAccessor | None,
    kind: ModalityKind,
    source_id: int,
    *,
    tile_scan: str = "auto",
) -> tuple[int, int] | None:
    """Resolve one ID through the catalog.

    Returns ``(npix, local_index)``, or ``None`` when the caller should fall back
    to a tile scan.  Raises ``KeyError`` when the ID is unresolved and the policy
    forbids a scan.
    """
    if catalog_links_modality(catalog, kind):
        assert catalog is not None
        try:
            npix, local_idx = catalog.get_tile_index(int(source_id), kind=kind)
        except KeyError:
            npix, local_idx = -1, -1
        if local_idx >= 0:
            return int(npix), int(local_idx)
        if not _scan_allowed(catalog, kind, tile_scan):
            raise KeyError(
                f"source_id={source_id} has no {kind} linked in catalog "
                f"{catalog.survey_name!r} (_{kind}_index < 0 or not in catalog). "
                f"If it was ingested after the catalog, run dl-rebuild-catalog-indices "
                f"--kind {kind}, or use tile_scan='always'."
            )
        return None
    if not _scan_allowed(catalog, kind, tile_scan):
        raise KeyError(f"source_id={source_id}: no catalog index and tile_scan='never'.")
    return None


def bulk_tile_index_from_catalog(
    catalog: CatalogAccessor,
    source_ids: Sequence[int] | np.ndarray,
    kind: ModalityKind,
    *,
    batch_size: int = 1_000_000,
    show_progress: bool = True,
) -> dict[int, tuple[int, int]]:
    """Resolve IDs via one catalog scan per *batch_size* IDs (semi-join, not literals)."""
    requested_int = np.unique(np.asarray(source_ids, dtype=np.int64).ravel())
    result: dict[int, tuple[int, int]] = {}
    if requested_int.size == 0:
        return result

    cat_cols = catalog.columns
    index_col, npix_col, hp_col = _index_columns(kind, catalog.healpix_order)
    if index_col not in cat_cols:
        return result

    if npix_col in cat_cols:
        tile_col = npix_col
    elif hp_col in cat_cols:
        tile_col = hp_col
    else:
        return result

    sid_col = catalog.link_id_column

    try:
        from tqdm.auto import tqdm
    except ImportError:

        def tqdm(x, **_kw):  # type: ignore[misc]
            return x

    n_batches = -(-len(requested_int) // max(1, int(batch_size)))
    for ids_table in tqdm(
        catalog._id_tables(requested_int, batch_size),
        total=n_batches,
        desc=f"catalog {kind} lookup",
        disable=not show_progress,
        unit="batch",
    ):
        sql = (
            f'SELECT "{sid_col}", "{tile_col}", "{index_col}" '
            f'FROM catalog WHERE "{sid_col}" IN (SELECT id FROM {ids_table}) '
            f'AND "{index_col}" >= 0'
        )
        try:
            rows = catalog._con.execute(sql).fetchnumpy()
        except Exception as exc:
            raise RuntimeError(
                f"Catalog {kind} lookup failed on {catalog.survey_name!r} "
                f"(columns {sid_col}, {tile_col}, {index_col}): {exc}"
            ) from exc
        sids, npixs, lidxs = (np.asarray(col, dtype=np.int64) for col in rows.values())
        result.update(zip(sids.tolist(), zip(npixs.tolist(), lidxs.tolist())))

    return result


def lookup_to_arrays(
    source_ids: np.ndarray,
    lookup: dict[int, tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Map *source_ids* through *lookup* to ``(npix, local_index)`` int64 arrays (-1 if absent)."""
    npix = np.full(source_ids.shape, -1, dtype=np.int64)
    local = np.full(source_ids.shape, -1, dtype=np.int64)
    for i, sid in enumerate(source_ids.tolist()):
        loc = lookup.get(sid)
        if loc is not None:
            npix[i], local[i] = loc
    return npix, local


def bulk_tile_index_with_scan(
    source_ids: Sequence[int] | np.ndarray,
    *,
    catalog: CatalogAccessor | None = None,
    kind: ModalityKind = "spectrum",
    scan_tile: Callable[[int, np.ndarray], dict[int, tuple[int, int]]],
    available_tiles: Callable[[], Iterable[int]],
    show_progress: bool = True,
    tile_scan: str = "auto",
) -> dict[int, tuple[int, int]]:
    """Resolve source IDs using catalog SQL, then a tile scan when *tile_scan* allows.

    See the module docstring for the ``tile_scan`` policy.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:

        def tqdm(x, **_kw):  # type: ignore[misc]
            return x

    scan = _scan_allowed(catalog, kind, tile_scan)
    linked = catalog_links_modality(catalog, kind)
    requested_int = np.unique(np.asarray(source_ids, dtype=np.int64).ravel())
    result: dict[int, tuple[int, int]] = {}

    if linked:
        assert catalog is not None
        result = bulk_tile_index_from_catalog(
            catalog, requested_int, kind, show_progress=show_progress,
        )

    remaining = np.setdiff1d(
        requested_int,
        np.fromiter(result.keys(), dtype=np.int64, count=len(result)),
        assume_unique=True,
    )

    if remaining.size > 0 and not scan:
        if linked:
            assert catalog is not None
            log.warning(
                "%d of %d %s ID(s) are not linked in catalog %r (_%s_index < 0 or "
                "not in catalog); reporting them as missing without a tile scan. "
                "If they were ingested after the catalog, run "
                "dl-rebuild-catalog-indices --kind %s, or pass --tile-scan always.",
                remaining.size, requested_int.size, kind, catalog.survey_name, kind, kind,
            )
        else:
            log.warning(
                "%d %s ID(s) unresolved: no catalog index and tile_scan='never'.",
                remaining.size, kind,
            )
        return result

    if remaining.size > 0:
        tiles = list(available_tiles())
        log.warning(
            "Resolving %d %s ID(s) by scanning up to %d Zarr tile(s)%s.",
            remaining.size, kind, len(tiles),
            "" if linked else
            " (no catalog with an index column attached; this can be slow on large surveys)",
        )
        for npix in tqdm(
            tiles,
            desc=f"{kind} tile scan",
            disable=not show_progress,
            unit="tile",
        ):
            if remaining.size == 0:
                break
            hits = scan_tile(int(npix), remaining)
            if not hits:
                continue
            result.update(hits)
            remaining = np.setdiff1d(
                remaining,
                np.fromiter(hits.keys(), dtype=np.int64, count=len(hits)),
                assume_unique=False,
            )

    return result
