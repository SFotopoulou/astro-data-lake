"""
catalog – DuckDB-backed accessor for HATS-partitioned Parquet catalogs.

Exposes results as Polars DataFrame, Astropy Table, or PyArrow Table.

Usage
-----
>>> from data_lake.io.catalog import CatalogAccessor
>>> cat = CatalogAccessor("/data/lake", "des_dr2")
>>> df = cat.query("SELECT ra, dec, mag_i FROM catalog WHERE mag_i < 22.0")
>>> cutout_ids = cat.sources_in_cone(ra=150.0, dec=2.2, radius_deg=0.5)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_lake.ingest.fits_to_parquet import (
    _REDSHIFT_COLUMN_CANDIDATES,
    catalog_tile_schema_names,
    healpix_dir,
    match_schema_column,
    native_id_column_from_mode,
    parse_link_id_column_spec,
    resolve_redshift_column,
    resolve_link_id_column,
)
from data_lake.healpix_order import require_healpix_order
from data_lake.io.duckdb_limits import connect as connect_duckdb
from data_lake.io.duckdb_limits import parquet_metadata_cache_default
from data_lake.io.id_lookup import SourceIdColumns, sorted_source_id_columns
from data_lake.schema_registry import catalog_schema_source, resolve_catalog_root

log = logging.getLogger(__name__)

ReturnFormat = Literal["polars", "astropy", "arrow"]

ID_SCAN_CHUNK = 1_000_000
"""Source IDs per catalog scan in batched ID lookups (8 bytes each in memory)."""

_LOOKUP_ID = "__lookup_source_id__"


def _quote_sql_ident(name: str) -> str:
    """Double-quote a SQL identifier (DuckDB)."""
    return '"' + name.replace('"', '""') + '"'


def _arrow_array_to_numpy_or_sequence(arr: pa.Array):
    """Convert a single Arrow array to something Astropy Table columns accept."""
    if pa.types.is_dictionary(arr.type):
        arr = pc.dictionary_decode(arr)
    if pa.types.is_null(arr.type):
        return np.array([], dtype=np.float64)
    if pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type):
        return np.array(arr.to_pylist(), dtype=object)
    if pa.types.is_binary(arr.type) or pa.types.is_large_binary(arr.type):
        return np.array(arr.to_pylist(), dtype=object)
    if pa.types.is_nested(arr.type):
        return arr.to_pylist()
    try:
        return arr.to_numpy(zero_copy_only=False)
    except (pa.ArrowInvalid, TypeError, ValueError):
        return np.array(arr.to_pylist(), dtype=object)


def _arrow_table_to_astropy(table: pa.Table):
    """Build an ``astropy.table.Table`` from PyArrow without pandas."""
    from astropy.table import Table

    cols = {}
    for name in table.column_names:
        arr = table[name].combine_chunks()
        cols[name] = _arrow_array_to_numpy_or_sequence(arr)
    return Table(cols)


class CatalogAccessor:
    """
    Query interface for a single HATS-partitioned survey catalog.

    The underlying storage is Parquet; queries are executed via DuckDB so
    column projection and predicate pushdown happen transparently.

    Parameters
    ----------
    lake_root:
        Data lake root directory (contains ``catalogs/`` sub-tree).
    survey_name:
        Survey identifier (must match the directory under ``catalogs/``).
    healpix_order:
        HEALPix order used for partitioning.  Read from ``catalog_info.json``
        if not supplied.
    metadata_cache:
        Keep parsed tile footers across queries (faster repeated queries,
        memory grows with the tiles read).  Default:
        :data:`~data_lake.knobs.CATALOG_PARQUET_METADATA_CACHE`.
    """

    def __init__(
        self,
        lake_root: Path | str,
        survey_name: str,
        healpix_order: int | None = None,
        *,
        metadata_cache: bool | None = None,
    ) -> None:
        self.lake_root = Path(lake_root)
        self.survey_name = survey_name
        self._catalog_root = resolve_catalog_root(self.lake_root, survey_name)
        if not self._catalog_root.exists():
            raise FileNotFoundError(
                f"Catalog not found: {self._catalog_root} "
                f"(checked catalogs/{survey_name} and products/{survey_name})"
            )

        self._info = self._load_info()
        self.healpix_order: int = (
            healpix_order if healpix_order is not None
            else require_healpix_order(self._info, str(self._catalog_root / "catalog_info.json"))
        )
        tile_schema = catalog_tile_schema_names(self._catalog_root)
        schema_for_ids = tile_schema if tile_schema is not None else list(self.schema.names)
        self._link_id_column: str = resolve_link_id_column(
            self._catalog_root,
            schema_names=schema_for_ids,
        )
        self._redshift_column: str | None = resolve_redshift_column(self.columns)

        # DuckDB in-process connection (no file, memory only)
        if metadata_cache is None:
            metadata_cache = parquet_metadata_cache_default()
        self._con = connect_duckdb(":memory:", parquet_metadata_cache=metadata_cache)
        # Register the full Parquet glob as a view once so queries are cheap
        self._glob = str(self._catalog_root / f"Norder={self.healpix_order}" / "**" / "*.parquet")
        self._con.execute(f"CREATE OR REPLACE VIEW catalog AS SELECT * FROM parquet_scan('{self._glob}')")
        log.debug("Registered view 'catalog' → %s", self._glob)
        self._id_column_cache: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def _load_info(self) -> dict:
        info_path = self._catalog_root / "catalog_info.json"
        if info_path.exists():
            with open(info_path) as fh:
                return json.load(fh)
        return {}

    @property
    def info(self) -> dict:
        return self._info

    @property
    def link_id_column(self) -> str:
        """Column name that holds the integer object identifier (e.g. ``TARGETID`` for DESI)."""
        return self._link_id_column

    @property
    def redshift_column(self) -> str | None:
        """Catalog column for redshift (e.g. ``Z`` for DESI), or ``None`` if absent."""
        return self._redshift_column

    @property
    def link_id_mode(self) -> str:
        """``link_id_mode`` from ``catalog_info.json`` (e.g. ``composite:TARGETID,SURVEY,PROGRAM``)."""
        return str(self._info.get("link_id_mode", ""))

    @property
    def link_id_component_columns(self) -> list[str]:
        """Original catalog columns that define ``_source_id`` (single or composite).

        Parsed from ``link_id_mode`` / ``native_id_column``.  Empty when the
        survey uses sequential IDs with no recoverable native columns.
        Only columns that still exist in the Parquet schema are returned.
        """
        mode = self.link_id_mode
        spec = native_id_column_from_mode(mode) if mode else None
        if not spec:
            spec = self._info.get("native_id_column")
        if not spec:
            return []
        parts = parse_link_id_column_spec(str(spec))
        available = set(self.columns)
        return [p for p in parts if p in available]

    def columns_for_source_ids(
        self,
        source_ids: Sequence[int] | np.ndarray,
        columns: Sequence[str],
        *,
        batch_size: int = ID_SCAN_CHUNK,
    ) -> SourceIdColumns:
        """Catalog *columns* for *source_ids* as a sorted Arrow lookup (absent IDs omitted).

        Results stay in Arrow; use :meth:`SourceIdColumns.take` to align them
        with any ID order.  *batch_size* is the number of IDs per catalog scan.
        """
        cols = [c for c in columns if c]
        missing = [c for c in cols if c not in self.columns]
        if missing:
            raise KeyError(
                f"Column(s) {missing!r} not in catalog {self.survey_name!r}. "
                f"Available: {self.columns[:30]}"
            )
        sid_sql = _quote_sql_ident(self._link_id_column)
        select = ", ".join(
            [f"{sid_sql} AS {_quote_sql_ident(_LOOKUP_ID)}"]
            + [_quote_sql_ident(c) for c in cols]
        )
        parts: list[pa.Table] = []
        for ids_table in self._id_tables(source_ids, batch_size):
            parts.append(self._con.execute(
                f"SELECT {select} FROM catalog "
                f"WHERE {sid_sql} IN (SELECT id FROM {ids_table})"
            ).to_arrow_table())
        if parts:
            table = pa.concat_tables(parts, promote_options="permissive")
        else:
            table = pa.table(
                {_LOOKUP_ID: pa.array([], type=pa.int64())}
                | {c: pa.array([], type=self.schema.field(c).type) for c in cols}
            )
        table = table.set_column(
            0, _LOOKUP_ID, pc.cast(table.column(0), pa.int64()),
        )
        return sorted_source_id_columns(table, _LOOKUP_ID)

    def values_for_source_ids(
        self,
        source_ids: Sequence[int] | np.ndarray,
        columns: Sequence[str],
        *,
        batch_size: int = ID_SCAN_CHUNK,
    ) -> dict[str, dict[int, object]]:
        """Return ``{column: {source_id: value}}`` for the requested columns.

        Convenience wrapper over :meth:`columns_for_source_ids`; prefer that
        for large ID lists (no Python object per ID).
        *batch_size* is the number of IDs per catalog scan.
        """
        cols = [c for c in columns if c]
        if not cols:
            return {}
        lookup = self.columns_for_source_ids(source_ids, cols, batch_size=batch_size)
        return {c: lookup.to_dict(c) for c in cols}

    def _id_tables(
        self,
        source_ids: Sequence[int] | np.ndarray,
        chunk_size: int,
    ):
        """Yield the name of a registered one-column ``id`` table per chunk of unique IDs.

        Queries semi-join against it (``IN (SELECT id FROM …)``), so each chunk
        costs one scan instead of one scan per few thousand literal IDs.
        """
        ids = np.unique(np.asarray(source_ids, dtype=np.int64).ravel())
        name = f"__ids_{id(self)}"
        step = max(1, int(chunk_size))
        for start in range(0, int(ids.size), step):
            self._con.register(name, pa.table({"id": ids[start : start + step]}))
            try:
                yield name
            finally:
                self._con.unregister(name)

    @property
    def schema(self) -> pa.Schema:
        """PyArrow schema of the catalog.

        Read from ``_common_metadata`` when present, else one tile, else the
        aggregate ``_metadata`` (see :func:`catalog_schema_source`). Cached per
        accessor and re-read only when that file changes on disk.
        """
        cached = getattr(self, "_schema_cache", None)
        if cached is not None:
            path, key, schema = cached
            try:
                st = path.stat()
                if (st.st_mtime_ns, st.st_size) == key:
                    return schema
            except OSError:
                pass
        source = catalog_schema_source(self._catalog_root)
        if source is None:
            raise RuntimeError("No Parquet files found in catalog.")
        st = source.stat()
        schema = pq.read_schema(str(source))
        self._schema_cache = (source, (st.st_mtime_ns, st.st_size), schema)
        return schema

    @property
    def columns(self) -> list[str]:
        return self.schema.names

    def resolve_column(self, requested: str) -> str:
        """Return the on-disk column name matching *requested*.

        Handles exact match, case-insensitive match, and leading/trailing
        whitespace tolerance (common when FITS TTYPE names are padded, e.g.
        ``' dec'``).  Raises ``KeyError`` if no match is found.
        """
        hit = match_schema_column(requested, self.columns)
        if hit is not None:
            return hit
        raise KeyError(
            f"Column {requested!r} not found in survey {self.survey_name!r}. "
            f"Available: {self.columns[:20]}"
        )

    # ------------------------------------------------------------------
    # SQL query
    # ------------------------------------------------------------------

    def query(
        self,
        sql: str,
        fmt: ReturnFormat = "polars",
    ):
        """
        Execute an arbitrary SQL query against the catalog view.

        The table is exposed as ``catalog`` inside the SQL string.

        Parameters
        ----------
        sql:
            DuckDB SQL statement.  Use ``catalog`` as the table name.
        fmt:
            Return type: ``"polars"`` (default), ``"astropy"``, or ``"arrow"``.
        """
        raw = self._con.execute(sql).arrow()
        if isinstance(raw, pa.RecordBatchReader):
            try:
                arrow_result = raw.read_all()
            except (ValueError, pa.ArrowInvalid):
                batches = list(raw)
                arrow_result = (
                    pa.Table.from_batches(batches) if batches else pa.table({})
                )
        else:
            arrow_result = raw
        return self._convert(arrow_result, fmt)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def _tile_parquet_path(self, npix: int) -> Path | None:
        """Return the on-disk Parquet path for a HEALPix tile, or ``None`` if absent."""
        path = self._catalog_root / healpix_dir(self.healpix_order, int(npix)) / f"Npix={int(npix)}.parquet"
        return path if path.is_file() else None

    def resolve_id_column_for_tile(self, npix: int) -> str:
        """Return the object-ID column present in the on-disk tile (and catalog metadata)."""
        cached = self._id_column_cache.get(int(npix))
        if cached is not None:
            return cached
        col = self._link_id_column
        path = self._tile_parquet_path(npix)
        if path is None:
            self._id_column_cache[int(npix)] = col
            return col
        names = pq.read_schema(str(path)).names
        if col in names:
            self._id_column_cache[int(npix)] = col
            return col
        resolved = resolve_link_id_column(self._catalog_root, schema_names=names)
        if resolved != col:
            log.warning(
                "Catalog %s tile Npix=%d: metadata ID column %r missing; using %r from tile schema.",
                self.survey_name,
                npix,
                col,
                resolved,
            )
        self._id_column_cache[int(npix)] = resolved
        return resolved

    def bulk_tile_index(
        self,
        source_ids: Sequence[int],
        kind: str = "spectrum",
        *,
        batch_size: int = ID_SCAN_CHUNK,
        show_progress: bool = True,
    ) -> dict[int, tuple[int, int]]:
        """Resolve many source IDs to ``(npix, local_index)`` via batched catalog SQL."""
        from data_lake.io.id_lookup import bulk_tile_index_from_catalog

        if kind not in ("cutout", "spectrum"):
            raise ValueError(f"kind must be 'cutout' or 'spectrum', got {kind!r}")
        return bulk_tile_index_from_catalog(
            self,
            source_ids,
            kind,  # type: ignore[arg-type]
            batch_size=batch_size,
            show_progress=show_progress,
        )

    def sources_in_tile(
        self,
        npix: int,
        columns: list[str] | None = None,
        fmt: ReturnFormat = "polars",
    ):
        """Return all sources in a HEALPix tile."""
        return self.sources_in_healpix_pixels([npix], columns=columns, fmt=fmt)

    def sources_in_healpix_pixels(
        self,
        npixels: Sequence[int],
        columns: list[str] | None = None,
        fmt: ReturnFormat = "polars",
        *,
        ra_col: str | None = None,
        dec_col: str | None = None,
        ra_min: float | None = None,
        ra_max: float | None = None,
        dec_min: float | None = None,
        dec_max: float | None = None,
    ):
        """Load sources from explicit HEALPix tile Parquet files (no full-catalog scan).

        Only existing ``Npix=*.parquet`` paths are read.  Optional RA/Dec bounds
        (degrees) add a cheap row filter — useful when survey-B tiles are coarse.
        """
        paths = [
            p for npix in npixels
            if (p := self._tile_parquet_path(int(npix))) is not None
        ]
        if not paths:
            return self._empty_result(fmt, columns)

        if columns:
            resolved_cols = [self.resolve_column(c) for c in columns]
            # Alias on-disk name back to the requested (logical) name when they differ,
            # so callers always receive columns with the names they passed in.
            col_expr = ", ".join(
                _quote_sql_ident(on_disk) if on_disk == req else
                f"{_quote_sql_ident(on_disk)} AS {_quote_sql_ident(req)}"
                for on_disk, req in zip(resolved_cols, columns)
            )
        else:
            resolved_cols = None
            col_expr = "*"
        escaped = ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths)
        sql = f"SELECT {col_expr} FROM read_parquet([{escaped}])"

        filters: list[str] = []
        if dec_min is not None or dec_max is not None:
            _dec_logical = dec_col or self._info.get("dec_column", "dec")
            dec_sql = _quote_sql_ident(self.resolve_column(_dec_logical))
            if dec_min is not None:
                filters.append(f"{dec_sql} >= {dec_min}")
            if dec_max is not None:
                filters.append(f"{dec_sql} <= {dec_max}")
        if ra_min is not None and ra_max is not None:
            _ra_logical = ra_col or self._info.get("ra_column", "ra")
            ra_sql = _quote_sql_ident(self.resolve_column(_ra_logical))
            if ra_min <= ra_max:
                filters.append(f"{ra_sql} >= {ra_min} AND {ra_sql} <= {ra_max}")
            else:
                filters.append(f"({ra_sql} >= {ra_min} OR {ra_sql} <= {ra_max})")
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        return self.query(sql, fmt=fmt)

    def _empty_result(self, fmt: ReturnFormat, columns: list[str] | None):
        import polars as pl

        if fmt == "polars":
            return pl.DataFrame()
        if fmt == "arrow":
            return pa.table({})
        from astropy.table import Table
        return Table()

    def sources_in_cone(
        self,
        ra: float,
        dec: float,
        radius_deg: float,
        columns: list[str] | None = None,
        fmt: ReturnFormat = "polars",
        *,
        ra_col: str | None = None,
        dec_col: str | None = None,
    ):
        """
        Return sources within a cone.

        Uses a fast HEALPix tile pre-filter plus a per-row angular separation
        check via DuckDB's haversine-equivalent SQL.
        """
        _ra_logical = ra_col or self._info.get("ra_column", "ra")
        _dec_logical = dec_col or self._info.get("dec_column", "dec")
        ra_name = self.resolve_column(_ra_logical)
        dec_name = self.resolve_column(_dec_logical)
        ra_sql = _quote_sql_ident(ra_name)
        dec_sql = _quote_sql_ident(dec_name)

        try:
            import healpy as hp
            nside = hp.order2nside(self.healpix_order)
            vec = hp.ang2vec(np.radians(90.0 - dec), np.radians(ra))
            radius_rad = np.radians(radius_deg)
            tiles = hp.query_disc(nside, vec, radius_rad, nest=True, inclusive=True).tolist()
        except ImportError:
            tiles = None

        col_expr = ", ".join(_quote_sql_ident(c) for c in columns) if columns else "*"
        hp_col = f"_healpix_order{self.healpix_order}"

        if tiles is not None:
            tile_list = ", ".join(str(t) for t in tiles)
            tile_filter = f"AND {hp_col} IN ({tile_list})"
        else:
            tile_filter = ""

        # Haversine angular separation in degrees using DuckDB functions
        sql = f"""
            SELECT {col_expr} FROM catalog
            WHERE 1=1 {tile_filter}
              AND (
                degrees(
                  acos(
                    LEAST(1.0,
                      sin(radians({dec_sql})) * sin(radians({dec}))
                      + cos(radians({dec_sql})) * cos(radians({dec}))
                        * cos(radians({ra_sql} - {ra}))
                    )
                  )
                )
              ) <= {radius_deg}
        """
        return self.query(sql.strip(), fmt=fmt)

    def get_sources_by_id(
        self,
        source_ids: Sequence[int] | np.ndarray,
        columns: list[str] | None = None,
        fmt: ReturnFormat = "polars",
        *,
        batch_size: int = ID_SCAN_CHUNK,
    ):
        """Fetch rows by a list of source_ids (using the catalog's actual ID column).

        Scans the whole survey once per *batch_size* unique IDs; prefer
        :meth:`get_sources_by_id_in_healpix_pixels` when the tiles are known.
        """
        if len(source_ids) == 0:
            return self._empty_result(fmt, columns)
        col_expr = ", ".join(columns) if columns else "*"
        sid_sql = _quote_sql_ident(self._link_id_column)
        chunks = [
            self.query(
                f"SELECT {col_expr} FROM catalog WHERE {sid_sql} IN (SELECT id FROM {ids_table})",
                fmt=fmt,
            )
            for ids_table in self._id_tables(source_ids, batch_size)
        ]
        return self._concat_results(chunks, fmt, columns)

    def get_sources_by_id_in_healpix_pixels(
        self,
        source_ids: Sequence[int],
        npixels: Sequence[int],
        columns: list[str] | None = None,
        fmt: ReturnFormat = "polars",
        *,
        batch_size: int = ID_SCAN_CHUNK,
    ):
        """Fetch rows by ID, reading only the given HEALPix tile Parquet files.

        Unlike :meth:`get_sources_by_id`, this never scans the full survey
        ``catalog`` view — only existing ``Npix=*.parquet`` paths for *npixels*.
        The files are scanned once per *batch_size* IDs.
        """
        ids = [int(s) for s in source_ids]
        if not ids:
            return self._empty_result(fmt, columns)

        paths = [
            p
            for npix in npixels
            if (p := self._tile_parquet_path(int(npix))) is not None
        ]
        if not paths:
            return self._empty_result(fmt, columns)

        if columns:
            resolved_cols = [self.resolve_column(c) for c in columns]
            col_expr = ", ".join(
                _quote_sql_ident(on_disk)
                if on_disk == req
                else f"{_quote_sql_ident(on_disk)} AS {_quote_sql_ident(req)}"
                for on_disk, req in zip(resolved_cols, columns)
            )
        else:
            col_expr = "*"
        sid_sql = _quote_sql_ident(self._link_id_column)
        escaped = ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths)
        from_clause = f"read_parquet([{escaped}])"

        chunks: list = []
        for ids_table in self._id_tables(ids, batch_size):
            sql = (
                f"SELECT {col_expr} FROM {from_clause} "
                f"WHERE {sid_sql} IN (SELECT id FROM {ids_table})"
            )
            chunks.append(self.query(sql, fmt=fmt))
        return self._concat_results(chunks, fmt, columns)

    def _concat_results(self, chunks: list, fmt: ReturnFormat, columns: list[str] | None):
        if not chunks:
            return self._empty_result(fmt, columns)
        if len(chunks) == 1:
            return chunks[0]

        if fmt == "polars":
            import polars as pl

            return pl.concat(chunks, how="vertical_relaxed")
        if fmt == "arrow":
            return pa.concat_tables(
                [c if isinstance(c, pa.Table) else pa.table(c) for c in chunks]
            )
        from astropy.table import vstack

        return vstack(chunks)

    def redshifts_for_source_ids(
        self,
        source_ids: Sequence[int] | np.ndarray,
        *,
        redshift_column: str | None = None,
        batch_size: int = ID_SCAN_CHUNK,
    ) -> dict[int, float]:
        """Return ``{source_id: redshift}`` from the survey catalog (not spectrum tiles).

        Parameters
        ----------
        source_ids:
            IDs to look up.  Duplicates are ignored.
        redshift_column:
            Override auto-detected column (default: :attr:`redshift_column`).
        batch_size:
            Source IDs per catalog scan.

        Raises
        ------
        ValueError
            If no redshift column is available in the catalog schema.
        """
        zcol = redshift_column or self._redshift_column
        if zcol is None:
            raise ValueError(
                f"Catalog {self.survey_name!r} has no redshift column.  "
                f"Tried: {', '.join(_REDSHIFT_COLUMN_CANDIDATES)}.  "
                f"Available columns include: {self.columns[:20]}"
            )

        lookup = self.columns_for_source_ids(source_ids, [zcol], batch_size=batch_size)
        z = pc.cast(lookup.table.column(zcol), pa.float64())
        return dict(zip(
            lookup.ids.tolist(),
            z.to_numpy(zero_copy_only=False).tolist(),
        ))

    def get_tile_index(
        self,
        source_id: int,
        kind: str = "cutout",
    ) -> tuple[int, int]:
        """
        Return ``(modality_npix, local_index)`` for a given source_id.

        When ``_spectrum_npix`` / ``_cutout_npix`` is present (new-format
        catalog), the modality-specific pixel is returned so the caller can
        open the correct Zarr tile regardless of HEALPix order differences.
        In the legacy path (column absent), ``_healpix_order{N}`` is used.

        Parameters
        ----------
        source_id:
            Source identifier (value of the catalog's ID column, e.g. ``TARGETID``).
        kind:
            ``"cutout"`` or ``"spectrum"``.

        Raises KeyError if the source is not found.
        """
        if kind not in ("cutout", "spectrum"):
            raise ValueError(f"kind must be 'cutout' or 'spectrum', got {kind!r}")
        index_col = f"_{kind}_index"
        npix_col = f"_{kind}_npix"
        hp_col = f"_healpix_order{self.healpix_order}"
        sid_col = self._link_id_column

        cols_available = self.columns
        if index_col not in cols_available:
            raise KeyError(
                f"Column {index_col!r} not found in catalog '{self.survey_name}'. "
                f"Re-run catalog ingest or call update_index_column() first."
            )

        # Prefer modality-specific npix when available (decoupled orders).
        if npix_col in cols_available:
            sql = (
                f"SELECT {npix_col}, {index_col} FROM catalog "
                f"WHERE {sid_col} = {source_id} LIMIT 1"
            )
        else:
            sql = (
                f"SELECT {hp_col}, {index_col} FROM catalog "
                f"WHERE {sid_col} = {source_id} LIMIT 1"
            )
        result = self._con.execute(sql).fetchone()
        if result is None:
            raise KeyError(f"source_id={source_id} not found in catalog")
        return int(result[0]), int(result[1])

    # ------------------------------------------------------------------
    # Format conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _convert(table: pa.Table, fmt: ReturnFormat):
        if fmt == "arrow":
            return table
        if fmt == "polars":
            try:
                import polars as pl
                if table.num_columns == 0:
                    return pl.DataFrame()
                return pl.from_arrow(table)
            except ImportError as e:
                raise ImportError("polars is not installed.") from e
        if fmt == "astropy":
            try:
                return _arrow_table_to_astropy(table)
            except ImportError as e:
                raise ImportError("astropy is not installed.") from e
        raise ValueError(f"Unknown fmt={fmt!r}. Choose from: polars, astropy, arrow.")

    # ------------------------------------------------------------------
    # Multi-survey cross-catalog helper
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._con.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self) -> str:
        return (
            f"CatalogAccessor(survey={self.survey_name!r}, "
            f"healpix_order={self.healpix_order}, root={self.lake_root})"
        )


# ---------------------------------------------------------------------------
# Multi-survey accessor
# ---------------------------------------------------------------------------


class MultiCatalogAccessor:
    """
    Convenience wrapper that holds multiple CatalogAccessor instances and
    provides cross-survey joins via a shared DuckDB connection.

    Parameters
    ----------
    lake_root:
        Data lake root.
    surveys:
        List of survey names to load.
    """

    def __init__(self, lake_root: Path | str, surveys: list[str]) -> None:
        self.lake_root = Path(lake_root)
        self._accessors: dict[str, CatalogAccessor] = {}
        self._con = connect_duckdb(
            ":memory:", parquet_metadata_cache=parquet_metadata_cache_default(),
        )
        for name in surveys:
            acc = CatalogAccessor(lake_root, name)
            glob = str(acc._catalog_root / f"Norder={acc.healpix_order}" / "**" / "*.parquet")
            self._con.execute(
                f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM parquet_scan('{glob}')"
            )
            self._accessors[name] = acc

    def query(self, sql: str, fmt: ReturnFormat = "polars"):
        """Run SQL referencing any survey by its name as a table."""
        arrow_result = self._con.execute(sql).arrow()
        return CatalogAccessor._convert(arrow_result, fmt)

    def __getitem__(self, survey: str) -> CatalogAccessor:
        return self._accessors[survey]

    def close(self) -> None:
        self._con.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
