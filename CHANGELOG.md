# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-12-10

### Removed

- **`--update-catalog` / `--no-update-catalog`** on every spectrum and cutout ingest command (`dl-ingest-spectra`, `dl-ingest-cutouts`, `dl-ingest-spectra-from-list`, `dl-ingest-cutouts-from-list`, `dl-ingest-spectra-batch-desi-coadds`, `dl-ingest-spectra-batch-spplate`). Ingest no longer modifies the catalog: run `dl-rebuild-catalog-indices --survey <S> --kind spectrum|cutout --n-workers N` once after all ingest jobs. The on-by-default patch re-read and rewrote catalog tiles and `_metadata` in every batch and competed with ingest I/O. Passing either flag now fails with a usage error that names the rebuild command; ingest prints that command at the end when the survey has a catalog. Sequential file-list ingest also no longer accumulates a per-source index map in memory. Ingest-advisor recommendations (`recommend_ingest`, MCP lake server) drop the flag and add a `rebuild-indices` Slurm script; the bundled Slurm scripts drop it too.

### Fixed

- **Catalog index rebuild** (`dl-rebuild-catalog-indices`) no longer rebuilds the full spectrum/cutout `_source_id` set for every catalog tile (about 12.7 s/tile on DESI DR1, about 65 h for 18k tiles).
- **spPlate `--specobj-lookup-from-catalog`** (`dl-ingest-spectra`, `dl-ingest-spectra-from-list`, `dl-debug-specobj-lookup`) reads the catalog's plate, MJD, fiber and ID columns once per process into a sorted index, invalidated when `catalog_info.json` or `_metadata` changes. Before, it rescanned every catalog tile for each plate (about 10× faster at 2,000 tiles and 50 plates, same fiber maps).
- **spPlate `--specobj-lookup` sidecar** no longer converts the whole survey column to a Python list for every plate.
- **`dl-extract-catalog --target-list` on the tile path** (`--output-dir`, `--engine tiles`, and `--limit` under `auto`) no longer builds a DuckDB semi-join hash table over all target IDs for every tile. Each tile is filtered on the Arrow path against the sorted unique IDs (`searchsorted`). Synthetic benchmark (1000 tiles, 2M IDs, 8 workers): 18.8 s → 2.5 s, identical rows. Non-integer link columns keep the DuckDB filter. `--output-dir` workers also reuse one DuckDB connection per thread for `--where` and queue at most `4 × workers` tiles.
- **`CutoutAccessor` single-ID lookup with a catalog** (`get_cutout`, `get_cutout_at` callers) returned the tile's last stamp for sources with `_cutout_index = -1`; it now raises `KeyError` (or tile-scans under `tile_scan="always"`).
- **ID-file selection** (`dl-gather --ids`, `dl-homogenize --ids`) no longer runs one full catalog scan per 10,000 IDs with the IDs inlined as SQL literals. IDs are deduplicated and semi-joined against a registered Arrow table, one scan per million IDs, and results are fetched as NumPy arrays. CSV ID files read only the ID column. Synthetic benchmark (200 tiles × 20k rows, 500k IDs): 17.7 s → 1.7 s, identical selection.
- **Zarr tile enumeration** no longer uses a recursive glob that descends into every Zarr store (one directory per array, one file per chunk or shard). A layout-aware walk (`data_lake.tile_walk.iter_tile_paths`) lists only `Norder=` / `Dir=` / `Npix=` entries and returns the same tiles in the same order. Used by `SpectrumAccessor` / `CutoutAccessor.available_tiles` (preview, tile scans, ML tile datasets), tile-index builds (`dl-refresh-lake-registry`, crossmatch footprints without an index), lake registry row counts, `dl-rebuild-catalog-indices`, `dl-validate-spectra-ingest`, `dl-validate-cutout-ingest`, `dl-validate-catalog-spectra-link`, `dl-widen-spectrum-tiles` and catalog metadata repair. Synthetic benchmark (2,000 sharded tiles, 280k tree entries): 0.87 s → 0.002 s.
- **`dl-gather` modality extract** (spectra/cutouts) attaches the base survey catalog when present, so IDs are resolved via its index columns instead of scanning every Zarr tile.
- **`dl-homogenize` catalog engine** (`homogenize_catalog`, `homogenize_product`) held every output tile in memory until the whole product was done. Each tile is now written as soon as it is ready, with at most `2 × n_workers` tiles in flight, so peak memory no longer grows with the product size. Tiles are processed in Npix order, so the recorded lineage is deterministic.
- **`dl-homogenize --ids`** rebuilt a Python list and hash set of the whole ID selection for every tile. The IDs are now sorted once and each tile is filtered on Arrow with a binary search before conversion to Polars. Synthetic benchmark (1M IDs, 20k-row tile): 72 ms → 0.6 ms per tile.
- **`dl-extract-catalog --target-list … --target-id-col`** (single-file output) loaded the whole extract into memory to attach the target-list identity columns. Parquet and CSV extracts are now joined in DuckDB straight from the file to a sibling file that then replaces the original, so only the target-list bridge is held in memory. FITS / VOTable keep the in-memory join, bounded by the row budget.
- **Spectrum / cutout subset extracts** (`dl-extract-spectra-subset`, `dl-extract-cutout-subset`, `extract_subset_to_*`) built a Python dict entry per extracted ID for catalog redshifts and embedded link-id columns. They now use a sorted Arrow lookup aligned with `searchsorted`. Synthetic benchmark (1M IDs, two link-id columns): 1.9 s → 0.8 s, Python heap 347 MB → 57 MB. `redshifts_for_source_ids` returns `nan` for null catalog redshifts instead of raising `TypeError`.
- **`dl-extract-catalog --target-list` early exit** (tile engine, `--output-dir`) tracked not-yet-seen targets as a Python `set` updated from `to_pylist()` per tile. It now uses the sorted ID array with a seen mask. 2M targets: 181 MB → 32 MB tracking memory, slightly faster.
- **Shard catalog ingest reduce** (`dl-ingest-from-shard`) de-duplicated `_source_id` with a per-row Python loop. Integer IDs now use `np.unique` with the same keep-first / keep-last / error semantics and row order (about 0.4 s → 0.11 s per million rows per tile).
- **Catalog tile append** (`--tile-mode append`, batch and shard ingest) normalised every object ID of the existing and incoming tile in Python to find overlaps. Integer ID columns now use sorted-array membership with the same `skip` / `last` / `error` semantics (1M existing + 100k incoming rows: 570 ms → 45 ms). String IDs keep per-value normalisation.
- **Shard reduce deduplication collapsed all null `_source_id` rows to one** (rows ingested with `--allow-incomplete-link-id`). Every null-ID row is now kept regardless of `--on-duplicate-id` mode; `error` mode no longer raises on repeated nulls, only on repeated non-null IDs. The reduce driver now counts unlinked rows across all tiles, emits one `WARNING` with the total count, and includes `n_unlinked_rows` in its return dict. A second one-time warning is emitted in `--tile-mode append` when both the existing tile and the incoming rows contain null-ID entries, since re-runs accumulate duplicates without a stable key; use `--tile-mode overwrite` in that case.

### Changed

- **CSV catalog output is written by DuckDB `COPY` from streamed Arrow batches** instead of a Python `csv` writer looping over every cell (`dl-extract-catalog -o *.csv` on the tile engine, Parquet → CSV conversion, `write_catalog_extract`). It now matches the DuckDB-engine CSV exactly. Booleans are written as `true` / `false` (was `True` / `False`); nulls stay empty fields, the header stays unquoted, and values are quoted only when needed. Synthetic benchmark (1M rows × 10 float columns): 9.5 s → 0.6 s.
- **Single-file FITS / VOTable catalog extracts are capped at `TABLE_EXPORT_MAX_ROWS` (10M rows, env `DATA_LAKE_TABLE_EXPORT_MAX_ROWS`).** Astropy builds these formats fully in memory, so a large selection used to exhaust node memory near the end of a long run. `dl-extract-catalog` now stops as soon as the running row count passes the budget (the DuckDB engine reads at most budget + 1 rows) and exits with an error pointing to Parquet or CSV. The Python API raises `TableExportBudgetError` (a `ValueError`). Parquet, CSV and `--output-dir` are unaffected.
- **Spectrum/cutout ID resolution no longer silently scans every Zarr tile when a catalog is attached.** New `tile_scan` policy on `SpectrumAccessor` / `CutoutAccessor` and `--tile-scan {auto,always,never}` on `dl-extract-spectra-subset` / `dl-extract-cutout-subset`. Under the default `auto`, a catalog with `_spectrum_index` / `_cutout_index` is authoritative: unlinked IDs are reported as missing with a warning pointing to `dl-rebuild-catalog-indices` or `--tile-scan always`. Tiles are scanned only without a catalog (or without index columns), with a warning giving the tile count. Use `--tile-scan always` (`tile_scan="always"`) for the previous behaviour on stale catalogs. Catalog lookup errors now raise instead of falling back to a scan.

- **Catalog index rebuild internals**: the Zarr index map is held as sorted int64 arrays (`IndexLookup`, 24 bytes per spectrum) instead of a dict of tuples; each catalog tile is matched with one vectorised lookup instead of per-row Python loops. With `--n-workers > 1` the map is memory-mapped by workers instead of pickled into each one, and at most `4 × n_workers` tiles are queued at a time. `_metadata` regeneration reads tile footers on a 16-thread pool. Logs report time per phase (`zarr-scan`, `catalog-patch`, `metadata`) and warn about source IDs present in more than one Zarr tile.

### Added

- **`CatalogAccessor.columns_for_source_ids(ids, columns)`** returns a `SourceIdColumns` lookup: sorted unique IDs plus an Arrow table, with `.take(column, ids)` / `.take_columns(...)` to align values with any ID order (null when absent). `values_for_source_ids` / `redshifts_for_source_ids` keep their dict API on top of it.
- **LEGA-C / ESO Phase-3 spectra reader** (`--fmt legac`): auto-detects `legac_*.fits` with a
  `PHASE3SPECTRA` BinTable (`WAVE`/`FLUX`/`ERR`/`QUAL`); filename-hash link ID; IVAR from `ERR`;
  mask from non-finite flux/wave, bad `ERR`, or `QUAL != 0`.

## [0.10.1] - 2026-12-04

### Added

- **Docs bundled in the wheel** as `data_lake/bundled_docs/` (symlink to repo `docs/` in a checkout) so `dl-mcp-docs` search and `docs://` resources work after `pip install "astro-data-lake[mcp]"`.
- Wheel smoke test that a clean install sees non-empty doc paths and `dl-*` console scripts.

### Changed

- `list_cli_commands` / MCP `list_dl_commands` read installed `console_scripts` metadata (with a `pyproject.toml` fallback in a source tree).
- MCP install docs cover PyPI + venv binary Cursor config as well as `uv sync --extra mcp`.

## [0.10.0] - 2026-11-18

### Changed

- **Breaking: `norder` renamed to `healpix_order` everywhere.** Python kwargs (`norder=` → `healpix_order=`), MCP parameters and output keys (`recommended_norder` → `recommended_healpix_order`), the CLI flag (`--norder` → `--healpix-order`; the hidden alias is removed), `dl-recommend-catalog-norder` → `dl-recommend-catalog-healpix-order`, the module `recommend_norder` → `recommend_healpix_order`, and the classes `NorderCandidate`/`NorderRecommendation` → `HealpixOrderCandidate`/`HealpixOrderRecommendation`.
- **Breaking: on-disk keys renamed.** Parquet tile columns `_healpix_norder{N}` → `_healpix_order{N}`; JSON keys `norder`, `survey_a_norder`/`survey_b_norder` and `source_norder` → `healpix_order`-based names; MOC provenance `hatsord` → `healpix_order`. Existing lakes do not open: **reingest them** (no migration tool). Directory names `Norder=N` (HATS layout) and MOC filenames `Norder<N>` are unchanged.

- **Distribution renamed `data-lake` → `astro-data-lake`.** Install with
  `pip install astro-data-lake` (or `uv sync` in a checkout). The import name
  `data_lake`, the `dl-*` commands and the config format are unchanged. The
  repository moved to `github.com/SFotopoulou/astro-data-lake`; GitHub redirects
  the old URL.
- **Modality names (breaking):** `--modality` and `preview_sources(modality=...)` accept only `catalog`, `spectra` and `cutout`, matching the schema registry. `spectrum` and `cutouts` are removed. On-disk folder names (`spectra/`, `cutouts/`) are unchanged.
- **Notebooks:** all use the `python3` kernel (start Jupyter with `uv run jupyter lab`); the kernel-registration step is gone. Cells have ids (nbformat 4.5).
- **Notebooks 11–13** run on the synthetic demo lake by default (`USE_DEMO = True`). Cells that need real surveys (multi-survey join, crossmatch, W3/W4) are skipped with a message on the demo.
- **Wording:** "HATS order" is now "HEALPix order" in `dl-export-moc` messages, `dl-init` help and docs. The verbose `dl-describe-lake` column `hats` is now `order`. The `hatsord` provenance key is unchanged (pending the naming-scope decision).
- **PyTorch is optional:** `torch` moved from the core dependencies to the new `ml` extra (`uv sync --extra ml`). The ML datasets still import without it. Installs that relied on `torch` coming with the package need the extra.
- **Package metadata:** SPDX `license = "MIT"`, PyPI classifiers, keywords and project URLs. Building now needs `setuptools>=77`.

### Added

- **GitHub Actions CI**: lint (ruff `E9,F811,F821`), tests on Ubuntu with Python 3.12, and a wheel/sdist build with `twine check`.
- **`SECURITY.md`** (private vulnerability reporting) and **`CITATION.cff`**.

### Fixed

- Plain `pytest` now imports the shared test helpers (`pythonpath = ["."]`).
- `scripts/slurm_batch_ingest_spectra.py` was a Bash script with a `.py` extension; it is now `scripts/slurm_batch_ingest_spectra.sh`.
- Undefined-name annotations, a duplicate import in `catalog_extract`, and redundant test imports cleaned up.

## [0.9.0] - 2026-11-18

Upgrade notes (breaking changes, details under **Changed**):

- The HEALPix order is stored as `healpix_order` everywhere (was `hats_order`).
  Existing catalog, spectrum, and cutout metadata must be updated or reingested.
  Readers raise `HealpixOrderError` when the key is missing; they never fall back
  to order 5. Check each `*_info.json` before querying.
- `[partitioning] hats_order` in `lake_config.toml` is now `healpix_order`. The old key
  is rejected at load time.
- Commands take `--healpix-order` (was `--norder`). `--norder` still works as a hidden alias.
- Python: `DEFAULT_HATS_ORDER` is now `DEFAULT_HEALPIX_ORDER`.

### Added

- **`mocpy[plots]` as a core dependency** — MOC export/import and plotting
  extras (`cdshealpix`, matplotlib) install with plain `uv sync`; `--extra moc`
  remains as a no-op alias for older docs/scripts.
- **`dl-export-moc --from-tiles` / `--from-rows`** — the build method is chosen
  explicitly instead of switching on `--moc-order`. `--from-tiles` (default)
  uses the populated tiles and errors when `--moc-order` is finer than the
  survey HATS order; `--from-rows` builds from catalog RA/Dec (streamed per
  tile) at any order, catalog modality only. Works with `--all-surveys`.
  Python: `export_survey_moc(..., source="tiles"|"rows")` and the same
  `source` on `export_survey_mocs_from_registry`.
- **`dl-export-moc` canonical paths + bulk** — omit `-o` to write
  `shared/registry/mocs/<survey>.<modality>.Norder<N>.moc.{fits,json,txt}`
  (`N` = `--moc-order`); `--all-surveys` exports every registry survey for
  `--modality` / `--kind` (default ingested catalog) with continue-on-error.
- **Plan-run crossmatch report** — after `--plan` / `--from-area`,
  `dl-crossmatch` writes markdown+JSON under `crossmatch/reports/` (override
  with `--report`, suppress with `--no-report`) listing ok / skipped_complete /
  error per partner. Default `--continue-on-error` keeps going after a partner
  failure so the report shows every error location; `--fail-fast` stops early.
  Non-zero exit when any partner failed.
- **Registry bulk crossmatch plans** — `dl-crossmatch --suggest-plan
  --partners-from-registry` fills partners from `surveys.parquet` (catalog
  modality; `--kind ingested|product|all`, repeatable `--exclude`), ordered by
  `total_rows` ascending. Plan execution logs partner `i/N` and, by default,
  `--skip-complete-partners` skips trees with no pending in-scope tiles.
- **Notebook `17_region_extract_samp`** — EDFN bbox area → `dl-extract-catalog
  --from-area` on `DESI_DR1` → optional `dl-samp-send-catalog` to TOPCAT.
- **`dl-samp-send-catalog`** — extract a lake catalog subset (or `--input` an
  existing table) to a temp VOTable and load it in a running TOPCAT via SAMP
  (`table.load.votable`). Start TOPCAT first so a hub is available.
- **Region clips on `dl-extract-catalog`** — lake extracts accept `--from-area`,
  `--cone` (+ `--radius-arcsec`), `--bbox`, `--npix`, or `--moc` (tile prune at
  catalog HEALPix order; compatible with `--where` / `--limit` / `--target-list`).
- **`dl-export-ds9-region`** — write a DS9 `.reg` for a catalog survey: HEALPix
  footprint polygons and/or source circles (default 0.5″). Supports `--mode
  sources|footprint|both`, `--where` / `--limit` on sources, and optional region
  clips (`--from-area`, `--cone`, `--bbox`, `--npix`, `--moc`).

- **Readers raise when `healpix_order` is missing** — catalog, spectrum, and cutout
  accessors, the tile index, registry and manifest builders, crossmatch, and
  `dl-refresh-lake-registry` now raise `HealpixOrderError` (naming the file) instead
  of falling back to order 5. Repair with `dl-repair-catalog-metadata --healpix-order N`.
- **ML datasets and `update_index_column`** take `norder=None` and resolve the order
  from the stored metadata. Pass `norder=` only to override it.
- **Link validator** (`dl-validate-catalog-spectra-link`) resolves the order from the
  stored catalog layer.

### Changed

- **HEALPix order renamed `hats_order` → `healpix_order`** (breaking; reingest or
  rewrite existing lakes). The stored key in `catalog_info.json`,
  `spectrum_info.json`, `cutout_info.json`, `crossmatch_info.json`, tile
  indexes, schema manifests, and the registry column is now `healpix_order`.
  Readers no longer accept the old `hats_order` key. The `[partitioning]`
  key in `lake_config.toml` is now `healpix_order`; a leftover `hats_order`
  raises `LakeConfigInvalid`. The Python constant `DEFAULT_HATS_ORDER` is now
  `DEFAULT_HEALPIX_ORDER`.
- **CLI `--norder` → `--healpix-order`** on every command that took
  `--norder`. `--norder` still works as a hidden alias. `--norder-b` is
  unchanged.
- **`scipy>=1.11` is a declared dependency** — spectra readers and the Zarr
  spectra ingest already imported it but did not declare it.

### Fixed

- **`dl-export-moc` / `dl-region --export-moc` ASCII and JSON** — no longer pass
  FITS-only `fits_keywords` into mocpy (which raised
  ``fits_keyword argument is only valid when fits is the output format``).

## [0.8.0] - 2026-11-10

### Added

- **`--log-file` on all `dl-*` helpers** — unified logging setup via `cli_utils`; pair with `-v`/`-q` for file-backed operator runs.
- **`docs/security.md`** — trusted-operator boundary for DuckDB `--where` / SQL and related CLI surfaces.
- **`data_lake.mp_context.safe_mp_context`** — shared `forkserver`/`spawn` context for `ProcessPoolExecutor` sites outside crossmatch (ingest pools and similar).
- **Lake-wide `knobs`** — central defaults for caches, DuckDB limits, and related tunables (`knobs.CATALOG_PARQUET_METADATA_CACHE` and peers).
- **`--where` / `--limit` on all `dl-extract-*` commands** — `dl-extract-catalog` (lake or raw files), `dl-extract-spectra-subset`, `dl-extract-cutout-subset`, and `dl-extract-spplate-catalog` accept a DuckDB boolean expression over catalog/plugmap columns and an optional row cap (input/tile order, no `ORDER BY`). Spectra/cutouts take `--target-list` or `--where`, not both; `--limit` also truncates a target list. Rows with `_spectrum_index` / `_cutout_index` `< 0` are dropped so the limit counts objects that can be read.
- **`dl-ingest-catalog-mef`** — horizontal join of row-aligned FITS table extensions that share columns (FastSpec-style `METADATA` + `SPECPHOT` + `FASTSPEC`, and any similar MEF). Shared keys are kept from the first HDU; remaining columns are appended. One file or `--file-list` (sequential, default `--tile-mode append`). Provenance is `fits_hdu: "join:EXT+EXT+…"`. `--hdu all` remains the vertical stack for identical schemas.
- **`scripts/flatten_fits_mef.py`** — same join, written to Parquet (one file, several paths, or `--file-list`). Use when you want a flat table without ingesting.
- **`--hdu` for multi-extension FITS catalogs** — `dl-ingest-catalog` (including `--streaming` / `--streaming-parallel`), `dl-ingest-catalog-batch`, `dl-ingest-catalog-from-list`, `dl-ingest-from-shard` (map), `dl-check-fits-table-format` and `dl-recommend-catalog-norder` select the table extension(s) to read: an index, `EXTNAME` or `EXTNAME,EXTVER` (case-insensitive), or `all` (every non-empty table HDU concatenated; column names must match). Also `$DATA_LAKE_FITS_HDU`. Default unchanged: first table HDU. Bad selections fail the file with a list of its HDUs. A non-default selection is recorded as `fits_hdu` in `catalog_info.json` / `shard_info.json`; a later ingest with a different `--hdu` warns.
- **`dl-check-fits-table-format` flags multi-extension files** — reports `table HDU: 2 (of 3 table HDUs)` with a hint to use `--hdu`; counts are summed over the selected extensions. When table HDUs share columns and `NAXIS2` but not the same schema, the hint is `dl-ingest-catalog-mef` instead of `--hdu all`.
- **`dl-check-fits-table-format` reports truncated FITS** — Astropy's "file may have been truncated" warning is recorded on that file's report (with the path) instead of printed without a name. A header-only size check catches the same case when Astropy does not seek past EOF. The command exits 1 when any file warns.

- **`dl-crossmatch --verbose` reports survey-B tile sizes** — one DEBUG line per fetched B tile (rows, MiB on disk, MiB in RAM, cache fill vs `--b-cache-tiles` / `--b-cache-mib`), per evicted tile, per A tile (B tiles and on-disk MiB it needs, rows left after the bbox, read/load/match seconds), and a cache summary per worker strip (hits, misses, evictions, largest tile).

- **`dl-crossmatch --strips-per-worker N` (default 4)** — with `--n-workers > 1`, pending tiles are cut into `n_workers × N` contiguous strips of about equal estimated cost (A rows plus B rows in covering tiles) and dispatched heaviest first, instead of one equal-count strip per worker. Dense regions previously left the other workers idle for about a third of the run. Workers keep their catalog accessors and B-cache across strips. Also on `build_crossmatch`, `build_column_crossmatch`, and `execute_crossmatch_plan`.

- **`_common_metadata` for catalogs** — finalize writes the schema-only `_common_metadata` file (HATS convention, a few KiB) next to `_metadata`. `CatalogAccessor`, `read_catalog_arrow_schema`, and the schema manifest read the schema from it (then one tile, then `_metadata`), so opening a catalog no longer parses the aggregate footer: about 0.78 s → 0.09 s for a 2000-tile × 406-column catalog. Re-run `dl-finalize-catalog` to add it to existing catalogs; they keep working without it.
- **`CutoutAccessor.locate` / `SpectrumAccessor.locate`** — resolve many source IDs to `(npix, local_index)` arrays in one pass (`-1` when absent), with `get_image_at`, `get_cutout_at`, and `get_spectrum_at` to read a known position.
- **DuckDB footer cache for interactive catalog queries** — `CatalogAccessor` enables DuckDB's `parquet_metadata_cache` so repeated queries on the `catalog` view stop re-parsing every tile footer (about 1.2 s → 0.33 s per point lookup in the benchmark). Memory grows with the tiles read, roughly up to the size of `_metadata` per accessor. `CatalogAccessor(..., metadata_cache=False)`, `$DATA_LAKE_PARQUET_METADATA_CACHE=0`, or `knobs.CATALOG_PARQUET_METADATA_CACHE` turn it off; crossmatch and gather already do.

### Fixed

- **ML datasets queried the whole catalog for every sample** — `CutoutDataset` and `SpectrumDataset` with a `catalog_accessor` ran one SQL query over every catalog tile per `__getitem__` (about 1.2 s per sample on a 2000-tile catalog). Both now resolve all IDs once at construction (16 bytes per sample) and read the stored tile position. The catalog accessor is no longer kept, so DataLoader workers do not share its DuckDB connection, and the dataset pickles for `spawn` workers. Missing IDs log one warning at construction and still raise `KeyError` on access.
- **`CutoutDataset` tile sort never ran** — it queried a `source_id` column (the lake uses `_source_id`), failed, and logged at DEBUG, so `tile_sorted_indices` was the identity. It now sorts by the resolved tile. `TileSequentialSampler` groups indices by real tile instead of one run.
- **Batched source-ID lookups re-scanned the catalog per 10 000 IDs** — `bulk_tile_index`, `values_for_source_ids`, `redshifts_for_source_ids`, and `get_sources_by_id_in_healpix_pixels` sent literal `IN (...)` lists of 10 000 IDs, one full scan each. They now semi-join a registered ID table, one scan per million IDs: 100 000 IDs went from 34 s to 0.4 s. `export_cutouts_batch`, `export_spectra_batch`, and `dl-gather` cutout extraction use the bulk lookup instead of one lookup per source.
- **Catalog finalize read every tile footer about 10 times** — validity check, row count, dtype check, `_metadata`, and the schema manifest each walked the tree again. Finalize now reads each footer once (25 s → 6.8 s for 2000 wide tiles on local disk; more on Lustre). Affects the end of every catalog ingest, `dl-finalize-catalog`, and index updates.
- **`dl-gather` re-read partner tiles for every base tile** — the partner cache stored only the rows fetched for one base tile, so neighbouring base tiles re-read the same partner Parquet files. It now caches whole partner tiles (requested columns only) within `PARTNER_TILE_CACHE_MAX_TILES` / `PARTNER_TILE_CACHE_MAX_BYTES`; empty tiles are remembered without a slot. `--verbose` prints hits and misses.
- **`dl-gather --where-joined`** opened a new uncapped DuckDB connection per tile; it now uses one connection with the per-process limits. The selection ID list is built once instead of per tile.
- **`dl-refresh-lake-registry`** walked each crossmatch tree twice and read tile footers one at a time; it now walks once and reads footers with 16 threads.
- **`redshifts_for_source_ids` on a catalog without a redshift column** raised `NameError` instead of the intended `ValueError`.
- **Parallel crossmatch could hang after earlier DuckDB/Polars work in the same process** — workers were forked from a parent whose thread pools were already running (for example a second crossmatch in one Python session), which can deadlock the child. Crossmatch pools now start workers with `forkserver` (`spawn` where unavailable). Scripts calling `build_crossmatch(n_workers > 1)` need an `if __name__ == "__main__":` guard.
- **Catalog column lookups re-read `_metadata` every time** — `CatalogAccessor.schema` (behind `columns` / `resolve_column`) parsed the aggregate `_metadata` footer on every call, several times per tile read. For wide catalogs with many tiles that is seconds per call: a Legacy DR11 south × DESI crossmatch went from about 28 s to about 0.17 s per tile once the schema is cached (re-read only when `_metadata` changes). Also speeds up `dl-gather`, extracts, and column crossmatch.
- **Crossmatch B-cache: empty tiles no longer use cache slots** — B tiles absent on disk or without rows are remembered separately, so they are not re-queried and do not count against `--b-cache-tiles` (sky and column mode).
- **Crossmatch B-cache: one copy per miss** — missing B tiles are read one query per tile instead of one combined query split per tile, which held the fetched rows twice.
- **`--limit` with a target list or `--where` on the DuckDB extract engine** — the cap now keeps the first rows in tile order (`ORDER BY file_index, file_row_number`); a parallel semi-join previously made the selected rows arbitrary.
- **Parallel `dl-crossmatch` workers logged nothing** — workers used the ingest initializer, which removes stderr handlers and sets WARNING unless a worker log file is configured (crossmatch never sets one), so heartbeats and `--verbose` output from `--n-workers > 1` were dropped. Workers now log to stderr at the parent's level, and no longer import desispec on start.
- **Catalog `_metadata` and vector columns** — float32 vs float64 inside list columns (FITS vectors such as `COEFF`) is promoted to float64 before `FileMetaData.append_row_groups`. Scalar columns were already promoted; list values were not, so finalize raised `AppendRowGroups requires equal schemas` on `COEFF.list.element`.
- **One-row tractor catalogs are not packed-vector** — `NAXIS2=1` with short per-object vectors (`5E`, `8E`) and `nA` strings (a Legacy Survey brick with a single source) was read as a GALEX/colfits column-store. The packed reader then raised `TypeError: len() of unsized object` on a scalar column. Packed layout is now only when every numeric column shares one repeat greater than 1.
- **`BrokenProcessPool` during shard map/reduce** — a killed worker (usually out of memory, or a native crash in cfitsio) no longer aborts the whole run with `BrokenProcessPool`. In-flight tasks are retried one at a time; the input that kills its worker is recorded and the rest continue. `--streaming-parallel` names the file and row range instead of raising the raw pool error.
- **`dl-crossmatch --n-workers > 1` oversubscribed the node** — every DuckDB connection (two per worker) defaulted to all cores and 80 % of physical RAM, so parallel crossmatch of large catalogs ran `2 × n_workers × cores` scan threads and could get workers killed (`BrokenProcessPool`). Each worker now gets `available CPUs / n_workers` threads and a share of the memory budget (smallest of RAM, cgroup limit, Slurm allocation; or `--memory-budget-gb`). `$DATA_LAKE_DUCKDB_THREADS` / `$DATA_LAKE_DUCKDB_MEMORY_LIMIT_MIB` override, and also apply to every `CatalogAccessor` outside crossmatch.

- **`dl-ingest-cutouts-from-list --n-workers > 1` failed after ingest** — the catalog patch step called `update_index_column` with arguments it does not accept (`TypeError`). It now rebuilds `_cutout_index` from the written Zarr tiles, like the parallel spectrum path.
- **`CatalogAccessor.get_sources_by_id` built one literal `IN (...)` list** — large ID lists are now semi-joined in chunks of `batch_size` (default 1,000,000), like the other ID lookups; an empty list returns an empty result instead of a SQL error.
- **Help-text fixes** — `lake_health` (MCP) now suggests `dl-refresh-lake-registry` (there is no `dl-refresh-tile-index`); `dl-area set-gather --materialize-as` says products go under `products/`.
- **Parquet ID / homogenize loads projected columns** — homogenize engine and discovery selection no longer read full tile schemas when only a few columns are needed.
- **Preview, plot, and subset CLIs close accessors** — `CatalogAccessor` (and peers) use `with` / `close` so DuckDB connections do not leak across CLI invocations.
- **Silent exception swallows logged at DEBUG** — hot-path `except Exception: pass` sites in crossmatch, file-list, and lake-registry paths now record the failure.

### Changed

- **Documentation aligned with the code** — every page in `docs/` was checked against the current commands, flags and defaults and reorganised so that it opens with what the page is for and a working example. Corrected examples that failed (`--overwrite` → `--tile-mode overwrite`, missing `--link-id-col`, `--link-id-mode` → `--link-id-col`, generated-cutout ingest IDs) and wrong defaults (`dl-ingest-catalog --tile-mode` is `skip`). Removed the stale "mega-strip" crossmatch description and fixed broken anchors and the dead sprint link. New material covers `_common_metadata`, the catalog footer cache, `locate()` / `get_*_at()`, cost-balanced crossmatch strips, ML construction-time ID resolve, and the `dl-gather` partner tile cache. README / quickstart / troubleshooting / notebooks index / validate-and-repair point newcomers at these paths; prefer `uv run --extra dev python -m pytest`.
- **Catalog-then-modalities examples** — docs and notebooks (`02`, `03`, `14`) show `dl-extract-catalog --survey` then spectra/cutouts via `_source_id` or a positional partner match (`source_id_b`).
- **Streaming catalog ingest reads the same table HDU as the in-memory path** — previously `--streaming` took the first `BINTABLE` while the in-memory reader took the first table HDU of any kind (including ASCII tables); both now use the shared selector.
- **Thin Click CLI modules** — catalog ingest, spectra ingest, and crossmatch entry points live in `*_cli.py` with lazy re-exports from the library modules.
- **`scripts/` helpers use Click** — argparse CLIs under `scripts/` migrated to Click for consistent `--help` / logging flags.
- **`dl-describe-lake --verbose` vs logging `-v`** — docs and help distinguish lake-content verbosity from log level.
- **ML sampler guidance** — docs and notebook `02` prefer `TileSequentialSampler`; notebook `11` no longer hardcodes `/data/lake`.

## [0.7.0] - 2026-10-23

Upgrade notes (breaking changes, details under **Changed**):

- Python **3.12+** is required.
- DESI coadd spectra now default to `--link-id-col TARGETID,SURVEY,PROGRAM`; ingest the matching catalog with the same spec, or pass `--link-id-col TARGETID` to keep the old key.
- `dl-describe-lake --from-area` is gone; use `dl-region --from-area`.

### Added

- **`dl-ingest-from-shard`** — two-phase map-reduce catalog ingest for many input files that share lake tiles (Legacy Survey bricks, RA/Dec patches, unsorted run folders). `--phase map` decodes FITS into immutable per-HEALPix Parquet parts (embarrassingly parallel; one Slurm array task per folder or file-list chunk, resumable through a JSONL checkpoint); `--phase reduce` builds each lake tile once and finalizes the survey. Writes every row twice regardless of how many files feed a tile, versus ~(k+1)/2× for batch append with k files per tile. Reduce merges into existing tiles (`--tile-mode append|skip|overwrite`) and aborts before writing when `--norder` or the link-id spec disagrees with the shard tree or the existing survey. `--staging-dir` (`$DATA_LAKE_STAGING_DIR`) buffers writes on a small local SSD and publishes atomically to the final area. Same conventions as other `dl-ingest-*` commands: optional positional `OUTPUT_ROOT` (config `lake.root` fallback), `--config`, ingest token, `-q/-v`, `--log-file`, `--failures-log`, bounded `--n-workers` / `--max-in-flight`.
- **`dl-extract-cutout-subset`** — export a curated cutout ID list to flat Zarr, per-source FITS (full WCS), or HDF5; `--target-id-col` accepts composite specs.
- **Link-id columns embedded in subset exports** — `dl-extract-spectra-subset` and `dl-extract-cutout-subset` Zarr/HDF5 outputs carry the native ID columns behind `_source_id` (e.g. `TARGETID`, `SURVEY`, `PROGRAM`) as peer arrays, with `link_id_columns` / `link_id_mode` attrs, so extracts join in TOPCAT without the lake.
- **`dl-extract-spectra-subset` catalog FITS beyond 100k sources** — large catalog-layout FITS extracts are written as temporary parts and merged: `--fits-chunk-rows`, `--keep-part-files`, `--yes/-y` (skip the multi-part prompt), and `--force-many-fits-parts` to exceed 100 parts (hard cap 10 000).
- **`dl-describe-crossmatch`** — list or describe sky and column crossmatch trees (`--name`, `--radius-arcsec`, `--match-mode column --match-col-a/b`, `--recount`, `--json`).
- **`dl-preview-sources`** — peek at the first N sources of a catalog, spectra, or cutout survey (`-n`, `-c COL`, `-o`, `--format`).
- **`dl-plot-spectrum`** — 1D spectrum figure for one source (`--extra viz`), with `--clip-sigma` (default 10; median ± N×MAD-σ y-limits, `0` disables).
- **`dl-describe-survey` shows the native ID column** behind `_source_id` (e.g. `join: '_source_id' (from TARGETID)`).
- **Ingest advisor picks the catalog helper from the file layout** — `recommend_ingest` (Python and MCP) accepts `layout` (`spatial`, `unsorted`, `partitioned`) or `file_area_deg2` with `norder`, estimates files per tile, and recommends `dl-ingest-from-shard` above the break-even (~3 files per tile) with a map-array Slurm script plus a dependent reduce script in the new `extra_slurm_scripts` field. Without layout information the batch recommendation is unchanged and a warning explains what to pass.
- **`dl-mcp-lake` inventory tools** — `describe_lake`, `describe_survey`, `list_products`, `list_homogenize_recipes` now also served by the lake explorer, so it no longer needs `dl-mcp-docs` running. Deployment guide in `docs/mcp-deploy.md`.
- **Scripts** (no install needed):
  - `scripts/read_zarr_subset.py` — read a spectra or cutout Zarr subset (auto-detects modality), print a summary, export an ID catalog to Parquet/FITS, plot a spectrum or show a cutout.
  - `scripts/concatenate_fits.py` and `scripts/concatenate_fits_folders.sh` — merge row-normal catalog FITS shards per folder (`--dry-run`, `--summary`, skips existing outputs). For moderate inputs only; use `dl-ingest-from-shard` for large brick-style surveys.
  - `scripts/list_legacy_tractor_urls.py` — list Legacy Survey tractor FITS URLs from the NERSC portal tree.
- **`dl-ingest-catalog --set-column NAME=VALUE`** — inject a constant column into every row *before* identity resolution, so composite `--link-id-col` specs can reference values that are not present in the source file (e.g. `VISIT`). Repeatable; auto-infers int64/float64/string, or use `NAME:TYPE=VALUE` to force a type (`int`, `float`, `str`, `bool`). Provenance is stored in `catalog_info.json` as `set_columns: {NAME: VALUE}`. `--tile-mode append` raises a clear error when the on-disk tile schema does not match (all runs for a survey must use the same injected columns from the first write).

### Changed

- **Breaking: DESI coadd `_source_id` defaults to `TARGETID|SURVEY|PROGRAM`** — `TARGETID` alone is not unique in DESI DR1. Coadd ingest reads `TARGETID` from the fibermap and `SURVEY`/`PROGRAM` from the PRIMARY (HDU 0) header (whitespace stripped), then hashes the composite. Catalog ingest must use `--link-id-col TARGETID,SURVEY,PROGRAM`. Pass `--link-id-col TARGETID` on spectrum ingest for the previous native-int behaviour.
- **Breaking: minimum Python version is 3.12** — `requires-python = ">=3.12"`; install docs use `uv venv --python 3.12`.
- **Breaking: `dl-describe-lake --from-area` removed** — describe-lake is lake-wide only. Use `dl-region --from-area AREA --modalities …,crossmatch` (optionally `--count`) for area-scoped inventory including crossmatch trees.
- **`dl-region` crossmatch discovery** — `crossmatch` is a discoverable modality (`--modalities catalog,spectra,crossmatch`); tile indices include `*.crossmatch.json`; `--count` sums Parquet footers for catalog and crossmatch overlap tiles. Default modalities remain catalog-only.
- **One composite link-id rule across all `dl-*` helpers** — cutout ingest (`--link-id-col`), `dl-generate-cutout-fits` (`--id-col`), header-based spectra ingest, and subset extracts (`--target-id-col`) accept comma-separated composite specs such as `TARGETID,SURVEY,PROGRAM` and hash them exactly like catalog and DESI ingest. Header keywords are matched case-insensitively. Single-column IDs hash as before.
- **Parallel catalog ingest error messages** name the failing input file.
- **Docs: choosing a catalog ingest command** — `docs/ingest/catalog.md` opens with a decision table based on how input files are laid out on disk (files per tile), with worked examples; batch, logging, quickstart and MCP guides link to it.

### Fixed

- **"Too many open files" in long extracts, gathers and DESI ingest** — Zarr stores are now closed after each tile (`data_lake.io.zarr_close.close_zarr_group`) in spectra/cutout readers, `dl-extract-spectra-subset`, FITS export, `dl-gather`, and DESI parallel ingest.

- **`dl-region` spectra row estimates always `~0`** — `spectrum_info.json` from ingest often omits `total_rows` / `total_spectra`, so estimates fell through to 0 even when overlap tiles existed. Discovery now accepts `total_spectra` (and cutout equivalents), falls back to the same Zarr `_source_id` length sum used by `dl-describe-lake`, and `--count` sums those lengths over overlap tiles. New spectrum ingest writes `total_rows` into the sidecar when known.
- **`dl-describe-lake --kind ingested` omitted spectra/cutouts** — registry rows for those modalities now set provenance `kind` (default `ingested`; homogenized products keep `product`). Stale `surveys.parquet` with null `kind` on spectra/cutouts is coalesced to `ingested` at filter/display time, so `--kind ingested` lists catalogs and spectra without requiring a refresh (refresh still rewrites the on-disk column).
- **`dl-crossmatch --from-area` sidecar shrink** — `crossmatch_info.json` `total_rows` / `n_tiles` are always rewritten from a full on-disk Parquet recount after every run (sky and column), so a region-bounded gap-fill cannot make `dl-describe-lake` look like full-sky matches vanished. `--overwrite` is rejected with `--from-area` (gap-fill only; existing tiles outside the area are left untouched).
- **`dl-describe-lake` crossmatch counts** — registry / describe prefer on-disk Parquet footers over the sidecar (lake-wide totals).
- **`dl-gather` unmatched partner padding** — null-padded partner columns now use the partner catalog's real Arrow/Polars dtypes (string, int, float, …) instead of hard-coded `Float64`. Fixes schema conflicts such as `SDSS_DR17_CLASS` (`large_string` on matched tiles vs float on unmatched).
- **`dl-homogenize --from-product` float vs string** — product schema union prefers string/binary over float when tiles disagree, so already-gathered products with legacy float64 null pads can homogenize without re-gathering.
- **`dl-extract-catalog` FITS string columns** — nullable Arrow strings are written as fixed-width unicode (null → `""`) so Astropy no longer raises `unsupported object types or mixed types`. Schema unify also prefers string over float for legacy gather pads.
- **Homogenize transform chains** — catalog recipe `transform` / `uncertainty_transform` may be a single object (unchanged) or a non-empty list of steps applied left-to-right (e.g. `scale` then `flux_to_ab`).
- **`inverse` catalog transform** — `target = 1 / source` (null when source is 0); no auto uncertainty propagation (optional `uncertainty_transform: {type: inverse}` for `1/err`).

## [0.6.1] - 2026-07-20

### Added

- **Per-source wavelength support in `dl-extract-spectra-subset`** — surveys ingested with `wavelength_mode="per_source"` (2dF, 6dF, SDSS spPlate) can now be subset-extracted to Zarr, Parquet, HDF5, and FITS (per-file layout). Zarr output stores `wavelength` as `(N_written, N_pix) float32` with `wavelength_mode="per_source"` in attrs; Parquet adds a per-row `wavelength` list column. Cross-tile width differences are handled by padding shorter tiles to the maximum `N_pix` with `nan`/`0`. FITS catalog layout raises a `ValueError` with a clear message directing users to `--fits-layout per-file`.

### Fixed

- `SpectrumAccessor._iter_subset_tile_batches` now delegates to `SpectrumTileStore.get_spectra` for both shared and per-source reads, removing duplicate orthogonal-selection code and the hard-coded shared-only path.

## [0.6.0] - 2026-07-20

### Changed

- **Breaking on-disk layout: derived products move to `products/`** — `dl-gather` and `dl-homogenize` now write catalog products to `<lake_root>/products/<name>/` instead of `catalogs/<name>/`. No migration is provided; re-run `dl-gather` and `dl-homogenize --overwrite` to regenerate under the new location. Ingested surveys stay in `catalogs/` and are unaffected.
- **Name resolver** — all read-side code (`CatalogAccessor`, `CatalogExtractor`, tile index, homogenize engine, crossmatch, MCP server, pack-tile, query-from-master, validate-homogenization) now calls `resolve_catalog_root(lake_root, name)`, which checks `catalogs/<name>` first and falls back to `products/<name>`. References by name continue to work transparently.
- **Collision guard** — `dl-gather` and `dl-homogenize` refuse to write a product if a same-named ingested survey already exists under `catalogs/`, preventing resolver ambiguity.
- **Lake registry scans both trees** — `dl-describe-lake --refresh` and `build_lake_registry_table` now iterate both `catalogs/` and `products/`, so products appear with `kind=product` and `path` starting with `products/`.
- **`dl-init` creates `products/`** — new lake deployments include a `products/` subdirectory alongside `catalogs/`, `spectra/`, `cutouts/`, and `shared/`.
- `[paths]` section of `lake_config.toml` now includes a `products` key (default: `"products"`); existing configs without the key continue to work via the default.

### Added

- **`resolve_catalog_root` / `catalog_write_root`** in `data_lake/schema_registry.py` — central path-resolution helpers; use these instead of hard-coding `lake_root / "catalogs" / name` in any new code.
- **`CATALOGS_LAYER` / `PRODUCTS_LAYER`** constants in `schema_registry.py`.

### Fixed

- **`dl-homogenize --from-product` schema mismatch** — tiles with missing partner photometry (or null-typed partner columns) no longer fail finalize with `AppendRowGroups requires equal schemas`. Output tiles are aligned to a canonical schema before write.
- **`dl-describe-lake` / lake registry** — crossmatch fields (`match_mode`, `match_col_a`, …) are no longer dropped when catalogs are present (PyArrow `from_pylist` takes the first-row schema). Column trees show `detail=col:<col_a>:<col_b>`; survey column width adapts for long `__col_` names.

### Added (carried forward from Unreleased)

- **`uncertainty_transform` on catalog homogenize rules** — optional per-rule transform for uncertainty columns (same types as value transforms: `scale`, `mag_offset`, `identity`, `null_if_sentinel`, `flux_to_ab`). When omitted, auto-propagation from the value `transform` type is unchanged.
- **Column crossmatch tree naming simplified** — tree directories are now `{A}_x_{B}__col_{col_a}__{col_b}` (column names embedded, `__` separator). The previous `--match-id` label and Blake2 hex token are dropped. `dl-crossmatch` no longer requires `--match-id`; partner specs change from `SURVEY:col:MATCH_ID:COL_A:COL_B` to `SURVEY:col:COL_A:COL_B`. `dl-describe-lake` detail now shows `col:COL_A:COL_B` — paste directly into a partner spec. No backwards compatibility with `__col_<id>_<hex>` trees; re-run crossmatch.

## [0.5.0] - 2026-07-07

### Added

- **`dl-plot-source`** — two-panel SED + 1D spectrum figure for any source identified by its lake `_source_id`.  Reads photometry from a homogenized product catalog and the spectrum from a Zarr spectra store; shares a log-wavelength x-axis in micron.  Requires `pip install "data-lake[viz]"` (new `viz` optional extra that pulls in `matplotlib>=3.7`).
- **`BandpassRegistry`** (`data_lake/homogenize/bandpass.py`) — resolves per-band effective wavelength, FWHM, and optional transmission-curve files with lake-override semantics (lake `shared/registry/bandpasses/` beats bundled defaults).
- **`bandpass.json` extended** — all 13 `phot_ab_*` bands now carry `lambda_eff_um`, `fwhm_um`, and (where available) a `"curve"` filename: WISE W1–W4, Gaia G/BP/RP, VISTA Z/Y/Ks, 2MASS/VISTA J/H, 2MASS K.
- **`data_lake/homogenize/bandpasses/`** — new folder for per-band transmission-curve ECSV files (`wavelength` Å, `throughput`).  Bundled illustrative curves for WISE W1 and Gaia G; see `bandpasses/README.md` for the format and SVO fetch instructions.
- **`data_lake/plot/sed.py`** — `assemble_sed()` dynamically discovers `phot_ab_*` columns in a product catalog row, intersects with `BandpassRegistry`, skips NaN/unknown bands, returns `SEDPoints` sorted by wavelength.
- **`data_lake/plot/source_figure.py`** — `plot_source_sed_spectrum()` renders the two-panel figure; lazy `import matplotlib` with a helpful error when the `viz` extra is missing; optional bandpass shading on a twin axis.

### Documentation

- **`docs/plotting.md`** — usage, ID semantics, bandpass registry, Python API, follow-up roadmap.
- `docs/cli-reference.md` — new Visualisation section with `dl-plot-source`.
- `docs/layout/data-on-disk.md` — `shared/registry/bandpasses/` lake-override directory added to layout diagram.
- `docs/layout/repository.md` — `homogenize/bandpasses/`, `homogenize/bandpass.py`, and `plot/` subpackage listed.
- `docs/homogenization.md` — cross-link to plotting guide.
- `README.md` — SED + spectrum plot row in discovery table; `viz` extra in dependencies note.

## [0.4.3] - 2026-06-19

### Added

- **`dl-area`** — manage `areas/<id>.json`: `set-crossmatch`, `set-gather`, `set-homogenize`, `import`, `validate` (no hand-editing of plan blocks).
- **MOC export** — `dl-region --export-moc` and **`dl-export-moc`** write IVOA Multi-Order Coverage maps at a user-chosen HEALPix order (`uv sync --extra moc`).
- **Reference workflow** — `notebooks/14_discovery_workflow.ipynb`, `examples/areas/multi_survey_cone.example.json`, and `docs/discovery/workflow.md`.

### Documentation

- **`docs/discovery/areas-cli.md`** — full `dl-area` command reference; cross-links from workflow, regions, gather, and homogenization guides.
- MOC export section in regions-and-areas guide.

## [0.4.2] - 2026-06-18

### Added

- **Extract-time spectrum flux calibration** — `dl-extract-spectra-subset` accepts `--flux-scale` and `--apply-survey-calibration`; scales flux and ivar at export and writes a `*.calibration.json` sidecar.
- **Bundled SDSS/DESI calibration** — `spectra.flux_calibration` in `homogenize/surveys/SDSS_DR17.json` and `DESI_DR1.json` (native 10⁻¹⁷ → cgs erg/s/cm²/Å).

### Documentation

- Export guide: flux calibration flags and provenance sidecars.
- TODO: extract calibration is the primary path for SDSS/DESI flux units (not `dl-homogenize --modality spectra`).

## [0.4.1] - 2026-06-19

### Added

- **`flux_to_ab` catalog transform** — convert native flux (Jy) columns to AB magnitudes (`UNWISE_W1`, `UNWISE_W2`).
- **Ready `phot_ab_v1` recipes** for `VHS_DR3`, `VIDEO_DR5`, `VIKING_DR4`, `ultraVISTA_DR6` (VISTA Vega → AB offsets; VIDEO uses `Z_MAG_AUTO` … `KS_MAG_AUTO` column names).

### Documentation

- Homogenization guide: catalog rule types and `flux_to_ab` zero points.

## [0.4.0] - 2026-06-18

### Added

- **Discovery model** — `Region` selectors (npix, cone, bbox, MOC), metadata-only **areas** (`areas/<id>.json`), cached **tile index**, and **base-source selection** for spatial queries.
- **`dl-region`** — save sky selections as reusable areas; **`dl-gather`** — materialise derived multi-survey product catalogs from crossmatch trees; **`dl-gather --extract-modalities`** — portable spectra/cutout bundles alongside gathered catalogs.
- **`dl-crossmatch --from-area` / `--plan`** — region-bounded crossmatch execution with gap-fill reuse.
- **`dl-homogenize`** — opt-in homogenized **product catalogs** (`phot_ab_v1`), **spectra**, and **cutouts** via per-survey recipes under `data_lake/homogenize/surveys/` and lake overrides in `shared/registry/homogenize/`.
- **`dl-validate-homogenization`** — golden tests, product lint, and `--ab-coverage` reporting for missing photometry recipes.
- **`dl-mcp-lake`** — read-only MCP explorer (region discovery, provenance, ingest recommendations); **`ingest_advisor`** module for batch sizing hints.
- **MOC region support** and **deferred-finalize live catalog ingest** (`lifecycle=live`).
- **`dl-extract-catalog --from-product`** with homogenization provenance sidecars for ML export.
- **`DATA_LAKE` environment variable** — alternate lake-root discovery alongside `$DATA_LAKE_CONFIG`.

### Performance

- Gather and crossmatch tile iteration optimisations; partner tile cache for repeated region overlap.
- Parallel catalog index rebuild improvements.

### Fixed

- Arrow type handling in `dl-extract-catalog`; env-based lake root resolution.
- Area naming resolution and gather product naming edge cases.
- FITS column names: strip leading/trailing whitespace during catalog ingest and repair.

### Documentation

- Areas, regions, gather, crossmatch, homogenization, and MCP lake guides.
- On-disk layout updates for crossmatch trees, areas, and product catalogs.

## [0.3.0] - 2026-06-05

### Added

- **`dl-check-fits-table-format`** — header-only FITS layout probe (`standard-bintable` vs packed-vector / STILTS colfits) with estimated source counts; use before large catalog ingests.
- **`dl-widen-spectrum-tiles`** — pad narrower spectrum Zarr tiles to the survey `n_pix` in `spectrum_info.json`.
- **`dl-mcp-docs`** — stdio MCP server for agent access to lake docs and inventory (optional `[mcp]` extra).
- **RAPIDS GPU crossmatch** — `--match-backend rapids --gpu-id N` on `dl-crossmatch` (optional `[rapids]` extra).
- **GAMA 1-D spectra loader**.
- **`--allow-incomplete-link-id`** — keep catalog rows with missing composite/label link parts (`_source_id` null, `_spectrum_index` -1).
- **Catalog parallel tuning** — `--files-per-worker`, `--partition-by-dir`, `--streaming-parallel N`, and `--columns` projection on streaming ingest.
- **Cutout parallel file-list ingest** — `dl-ingest-cutouts-from-list --n-workers N`.
- **Validation `--all`** — run validate commands across every survey in the lake.
- **Parallel validate/rebuild** — `--n-workers` on `dl-rebuild-catalog-indices` and `dl-validate-catalog-spectra-link`.
- **Benchmark harness** — `python -m data_lake.bench` for ingest/lookup/crossmatch timing records.
- **`dl-describe-lake`** — `--modality`, summary row counts; richer `dl-describe-survey` metadata.
- **Package version** — `data_lake.__version__` and `--version` on describe commands.

### Performance

- Bulk HEALPix tile index lookup for spectra/cutout `get_batch()` (replaces per-ID tile resolution hot loops).
- Contiguous Zarr slice reads in spectrum and cutout tile stores.
- FITS reader and memmap policy optimizations.
- Crossmatch `--tiles-per-worker` batching and cached catalog ID column resolution.
- Vectorized spPlate ingest; parallel catalog/spectrum file-list decode improvements.

### Fixed

- **`--streaming-parallel` schema mismatch** on finalize (resume/append could fail or produce wrong schema).
- Catalog streaming logic and `--streaming` option handling.
- Index rebuild bug in `dl-rebuild-catalog-indices`.
- Validation failures on null link IDs.
- Survey ID resolution for 2dF, 6dF, and WiggleZ.
- spPlate parallel ingest length-mismatch errors.
- Spectrum tile Npix size validation edge cases.

### Changed

- **Stricter ingest validation** — `--link-id-col` required; invalid RA/Dec rows abort before HEALPix assignment.
- **Decoupled catalog vs spectrum HEALPix order** — linkage uses `_source_id`; catalog tiles store modality-specific pixel indices.

### Documentation

- Refactored `docs/` tree (ingest, discovery, performance, troubleshooting, MCP).
- Pre-ingest FITS check workflow (`dl-check-fits-table-format`) in catalog and batch guides.
- Performance tuning guide and colfits / row-count troubleshooting notes.

## [0.2.0] - 2026-05-31

### Changed

- **Breaking:** Renamed `--source-id-col` to `--link-id-col`; dropped legacy join-column migration paths.
- Require `_source_id` on all catalog tiles; simplified ingest and repair APIs.

## [0.1.0] - Initial release

- Multi-survey catalog (Parquet/HATS), cutout, and 1-D spectrum (Zarr v3) ingest.
- Lake registry, crossmatch, validation, and export tooling.

[Unreleased]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.6.0...v0.7.0
[0.4.1]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/SFotopoulou/astro-data-lake/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/SFotopoulou/astro-data-lake/releases/tag/v0.1.0
