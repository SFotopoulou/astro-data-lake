"""Generalised base-source selection for ``dl-gather``.

Gather does not care how the base subset is chosen; it only needs a set of base
``_source_id`` values (and the HEALPix pixels they fall in, to bound downstream
tile reads). A :class:`BaseSelection` is produced from one of three selectors:

- **region** – spatial (npix/cone/bbox/moc); tile-granular (selects all base
  sources in the overlapping tiles). ``source_ids`` is ``None``.
- **ids** – an explicit list / external file of base source-ids.
- **query** – a DuckDB predicate over the base catalog (``--where``).

The npix set always bounds the crossmatch and modality tiles read downstream, so
even id/predicate selections stay tile-scoped (never full-tree scans).

Predicates that reference partner columns (``--where-joined``) are applied by
``dl-gather`` *after* the crossmatch join, not here (this module resolves the
base catalog only).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from data_lake.discovery import tile_index as ti
from data_lake.discovery.region import Region
from data_lake.io.catalog import ID_SCAN_CHUNK, CatalogAccessor
from data_lake.schema_registry import MODALITY_CATALOG

log = logging.getLogger(__name__)


@dataclass
class BaseSelection:
    """A resolved selection of base-catalog sources."""

    base_survey: str
    healpix_order: int
    npix: set[int]
    #: Explicit base source-ids, or ``None`` for a tile-granular region selection.
    source_ids: list[int] | None

    @property
    def is_tile_granular(self) -> bool:
        return self.source_ids is None


def _base_hp_column(acc: CatalogAccessor) -> str:
    return f"_healpix_order{acc.healpix_order}"


def selection_from_region(
    lake_root: Path | str,
    base_survey: str,
    region: Region,
    *,
    allow_scan: bool = True,
    modality: str = MODALITY_CATALOG,
) -> BaseSelection:
    """Tile-granular base selection from a spatial region.

    The base npix are the region resolved at the base catalog order intersected
    with populated tiles. ``source_ids`` is ``None`` (downstream filters by tile).
    """
    npix_set, healpix_order = ti.survey_npix(
        lake_root, base_survey, modality, allow_scan=allow_scan
    )
    if healpix_order is None:
        # Fall back to the accessor's order if the index lacks it.
        with CatalogAccessor(lake_root, base_survey) as acc:
            healpix_order = acc.healpix_order
    overlap = region.to_npix(healpix_order) & npix_set
    return BaseSelection(
        base_survey=base_survey,
        healpix_order=healpix_order,
        npix=set(overlap),
        source_ids=None,
    )


def selection_from_ids(
    lake_root: Path | str,
    base_survey: str,
    source_ids: Sequence[int] | np.ndarray,
    *,
    batch_size: int = ID_SCAN_CHUNK,
) -> BaseSelection:
    """Base selection from an explicit list of source-ids.

    Looks up the tile (``_healpix_order<N>``) of each id to bound downstream
    reads. IDs are deduplicated and semi-joined against the catalog, one scan
    per *batch_size* unique IDs.
    """
    ids = np.asarray(source_ids, dtype=np.int64).ravel()
    with CatalogAccessor(lake_root, base_survey) as acc:
        if ids.size == 0:
            return BaseSelection(base_survey, acc.healpix_order, set(), [])
        hp_col = _base_hp_column(acc)
        sid_col = acc.link_id_column
        found: list[np.ndarray] = []
        npix: set[int] = set()
        for ids_table in acc._id_tables(ids, batch_size):
            sql = (
                f'SELECT "{sid_col}", "{hp_col}" FROM catalog '
                f'WHERE "{sid_col}" IN (SELECT id FROM {ids_table})'
            )
            rows = acc._con.execute(sql).fetchnumpy()
            sids, pix = (np.asarray(col, dtype=np.int64) for col in rows.values())
            found.append(sids)
            npix.update(np.unique(pix).tolist())
        all_found = np.concatenate(found) if found else np.empty(0, dtype=np.int64)
        return BaseSelection(base_survey, acc.healpix_order, npix, all_found.tolist())


def selection_from_where(
    lake_root: Path | str,
    base_survey: str,
    where_sql: str,
) -> BaseSelection:
    """Base selection from a DuckDB predicate over the base catalog (base columns only).

    Runs ``SELECT <id>, <hp_col> FROM catalog WHERE <where_sql>`` so DuckDB
    applies projection + predicate pushdown over the base tiles.
    """
    predicate = where_sql.strip()
    if predicate.lower().startswith("where "):
        predicate = predicate[6:]
    with CatalogAccessor(lake_root, base_survey) as acc:
        hp_col = _base_hp_column(acc)
        sid_col = acc.link_id_column
        sql = f"SELECT {sid_col}, {hp_col} FROM catalog WHERE {predicate}"
        rows = acc._con.execute(sql).fetchall()
        ids = [int(r[0]) for r in rows]
        npix = {int(r[1]) for r in rows}
        return BaseSelection(base_survey, acc.healpix_order, npix, ids)


def selection_from_all_tiles(
    lake_root: Path | str,
    base_survey: str,
    *,
    allow_scan: bool = True,
    modality: str = MODALITY_CATALOG,
) -> BaseSelection:
    """Select every populated tile in a catalog (used for full-product homogenize)."""
    npix_set, healpix_order = ti.survey_npix(
        lake_root, base_survey, modality, allow_scan=allow_scan,
    )
    if healpix_order is None:
        with CatalogAccessor(lake_root, base_survey) as acc:
            healpix_order = acc.healpix_order
    return BaseSelection(
        base_survey=base_survey,
        healpix_order=healpix_order,
        npix=set(npix_set),
        source_ids=None,
    )


def read_ids_file(path: str | Path, id_col: str | None = None) -> list[int]:
    """Read source-ids from a Parquet or CSV file.

    The column is ``id_col`` when given; otherwise the first column for CSV, or a
    column named like an id (``*_id`` / ``source_id`` / ``targetid``) for Parquet,
    falling back to the first column.

    Parquet reads only the id column (schema is used to guess the column when
    ``id_col`` is omitted).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        import pyarrow.parquet as pq

        names = list(pq.read_schema(str(path)).names)
        if id_col is not None:
            if id_col not in names:
                raise KeyError(f"column {id_col!r} not in {path} (have {names})")
            col = id_col
        else:
            col = _guess_id_column(names)
        table = pq.read_table(str(path), columns=[col])
    elif suffix in (".csv", ".txt", ".tsv"):
        from pyarrow import csv as pacsv

        delimiter = "\t" if suffix == ".tsv" else ","
        parse_options = pacsv.ParseOptions(delimiter=delimiter)
        with pacsv.open_csv(str(path), parse_options=parse_options) as reader:
            names = reader.schema.names
        if id_col is not None:
            if id_col not in names:
                raise KeyError(f"column {id_col!r} not in {path} (have {names})")
            col = id_col
        else:
            col = _guess_id_column(names)
        table = pacsv.read_csv(
            str(path),
            parse_options=parse_options,
            convert_options=pacsv.ConvertOptions(include_columns=[col]),
        )
    else:
        raise ValueError(f"unsupported id file type {suffix!r}; use .parquet or .csv")

    import pyarrow.compute as pc

    arr = pc.cast(table.column(col).drop_null(), "int64")
    return arr.to_numpy().tolist()


def _guess_id_column(names: Iterable[str]) -> str:
    names = list(names)
    for n in names:
        low = n.lower()
        if low in ("source_id", "targetid", "objid") or low.endswith("_id"):
            return n
    if not names:
        raise ValueError("id file has no columns")
    return names[0]
