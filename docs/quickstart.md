# Quick-start: Day-1 journey

This guide takes you from a fresh clone to a working lake with your first catalog ingested and queried. Steps are sequential — each one builds on the last.

---

## Step 1 — Install

### From PyPI (recommended)

The package is published as [`astro-data-lake`](https://pypi.org/project/astro-data-lake/) on PyPI.

```bash
pip install astro-data-lake                      # core only
pip install "astro-data-lake[fitsio]"            # + fast FITS reading (recommended)
pip install "astro-data-lake[fitsio,mcp]"        # + MCP servers for AI agents
pip install "astro-data-lake[dev,fitsio]"        # + tests, Jupyter, matplotlib, ...
```

Or with [`uv`](https://docs.astral.sh/uv/) (faster, reproducible):

```bash
uv pip install "astro-data-lake[fitsio]"
```

### From source (development / edge)

Use [`uv`](https://docs.astral.sh/uv/) for all Python environments.

```bash
# Install uv (one-time, per machine)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"   # add to your shell rc

# Clone and create a Python 3.12 venv
git clone https://github.com/SFotopoulou/astro-data-lake.git
cd astro-data-lake
uv venv --python 3.12 .venv

# Install from the lockfile (editable, with extras):
#   dev      — pytest, Jupyter, matplotlib, napari, ...
#   fitsio   — fast FITS reading (recommended for large catalogs)
#   desi     — DESI coadd ingest (pulls in desispec); add when needed
uv sync --extra dev --extra fitsio

# Activate (optional if you prefer `uv run …`)
source .venv/bin/activate
```

Extras are listed under [Dependencies](#dependencies). Day-to-day `uv` commands are in the [uv primer](#uv-primer) below.

---

## uv primer

[`uv`](https://docs.astral.sh/uv/) manages the project venv (`.venv`) and the lockfile (`uv.lock`). Prefer it over bare `pip` / `venv` in this repo.

| Goal | Command |
|------|---------|
| Install / refresh env from the lockfile | `uv sync` |
| Include optional extras | `uv sync --extra dev --extra fitsio` (repeat `--extra`) |
| Install every optional extra | `uv sync --all-extras` |
| Run a command in the project env (no activate) | `uv run pytest -q` · `uv run dl-init …` · `uv run jupyter lab` |
| Activate the venv in your shell | `source .venv/bin/activate` |
| Re-resolve after editing `pyproject.toml` | `uv lock && uv sync` |
| Bump all locked packages (within constraints) | `uv lock --upgrade && uv sync` |
| Bump one package | `uv lock --upgrade-package PACKAGE && uv sync` |
| Exact lockfile install (CI / reproducible) | `uv sync --locked` |

Notes:

- `uv sync` creates `.venv` if it is missing; pin the interpreter with `uv venv --python 3.12` (as in Step 1) when you need a specific version.
- Extras are **not** installed unless you pass `--extra` / `--all-extras`.
- `rapids` and `ml` can be heavy or platform-specific; add them only when you need them (see [Dependencies](#dependencies)).

---

## Step 2 — Zero-data smoke test

Verify the installation without any external files:

```bash
# Unit tests (no external data required). Prefer uv so the project env is used:
uv run --extra dev python -m pytest -q
# or, with the venv already activated:  python -m pytest -q

# Self-contained cross-survey demo (synthetic lake, runs in seconds)
python examples/cross_survey_lsst_desi_euclid/demo.py

# Or scaffold a tiny lake you can query with dl-* commands:
# dl-demo-lake ./_demo_lake && export DATA_LAKE_CONFIG=./_demo_lake/lake_config.toml
```

Both should finish without errors. If they pass you are ready to create a real lake.

**Jupyter / notebooks:** start Jupyter from the project environment and select the **Python 3** kernel:

```bash
uv run jupyter lab
```

Then open `notebooks/01_catalog_ingest.ipynb` for a guided walk-through of catalog ingest with synthetic data. See [notebooks.md](notebooks.md) for which notebooks need a real lake.

---

## Step 3 — Initialise your lake (`dl-init`)

A **deployment** is your private lake instance. `dl-init` scaffolds the directory layout and writes a `lake_config.toml`:

```bash
dl-init /data/lake \
    --description "My multi-survey lake" \
    --healpix-order 5 \
    --ingest-token 'your-ingest-secret'
```

This creates:

```
/data/lake/
  lake_config.toml      # name, root, defaults — single source of truth
  .ingest_token_hash    # SHA-256 of the token (mode 0600, never commit)
  .gitignore
  catalogs/ spectra/ cutouts/ shared/
```

Point all subsequent `dl-*` commands at the deployment:

```bash
export DATA_LAKE_CONFIG=/data/lake/lake_config.toml
export LAKE_INGEST_TOKEN='your-ingest-secret'   # operators only
```

You can have multiple deployments (`prod`, `staging`, `personal`) and switch between them by exporting a different `DATA_LAKE_CONFIG`.

---

## Step 4 — First catalog ingest

**Required flags** for `dl-ingest-catalog`:

| Flag | Purpose |
|------|---------|
| `--survey` | Short name used for all lake paths (`catalogs/<SURVEY>/`) — case-sensitive |
| `--link-id-col` | Object ID column, or comma-separated composite (e.g. `SPECOBJID`, or DESI `TARGETID,SURVEY,PROGRAM`) |
| `--ra-col` | Right ascension column name (default `ra`) |
| `--dec-col` | Declination column name (default `dec`) |

```bash
dl-ingest-catalog survey.fits \
  --survey MY_SURVEY \
  --link-id-col TARGETID \
  --ra-col RA \
  --dec-col DEC
```

`--link-id-col` defines the stable `_source_id` that links catalog rows to spectra and cutout tiles. A single integer column is copied as `_source_id` (e.g. SDSS `SPECOBJID`). A comma-separated composite (e.g. DESI `TARGETID,SURVEY,PROGRAM`) is hashed to `_source_id`; use the same spec on spectrum and cutout ingest. See [Spectrum ingest](ingest/spectra.md) for DESI defaults.

For many input files, pick the command from how the files are laid out on disk: files covering about one lake tile each use `dl-ingest-catalog-batch`, while bricks, RA/Dec patches or unsorted files use `dl-ingest-from-shard`. See [Choosing a catalog ingest command](ingest/catalog.md#choosing-a-catalog-ingest-command) and [ingest/batch-and-checkpoints.md](ingest/batch-and-checkpoints.md).

---

## Step 5 — First query

After ingest, verify the lake and run a positional query:

```bash
# Inspect what is in the lake
dl-describe-lake --count-total

# Show columns for a survey
dl-describe-survey MY_SURVEY --modality catalog

# Peek first sources (catalog / spectra / cutout)
dl-preview-sources MY_SURVEY --modality catalog -n 5
dl-preview-sources MY_SURVEY --modality spectra -n 5
```

Python one-liner (DuckDB-backed):

```python
from data_lake.io.catalog import CatalogAccessor

cat = CatalogAccessor("/data/lake", "MY_SURVEY")
df = cat.query("SELECT _source_id, ra, dec FROM catalog LIMIT 10")
print(df)
```

Unified peek across modalities:

```python
from data_lake.io.preview import preview_sources

preview_sources("/data/lake", "MY_SURVEY", modality="catalog", n=5)
preview_sources("/data/lake", "MY_SURVEY", modality="spectra", n=5)
preview_sources("/data/lake", "MY_SURVEY", modality="cutout", n=5)
```

---

## Step 6 — Next steps

| You want to… | Go to… |
|-------------|--------|
| Ingest spectra (DESI, SDSS, generic FITS) | [ingest/spectra.md](ingest/spectra.md) |
| Ingest image cutouts | [ingest/cutouts.md](ingest/cutouts.md) |
| Join row-aligned FITS table extensions (MEF) | [ingest/catalog.md](ingest/catalog.md#joined-extension-catalogs-dl-ingest-catalog-mef) |
| Add a second survey and crossmatch | [discovery/crossmatch.md](discovery/crossmatch.md) |
| Build a joined product catalog (≥2 surveys) | [discovery/workflow.md](discovery/workflow.md) · [notebook 14](../notebooks/14_discovery_workflow.ipynb) |
| Homogenize photometry to AB magnitudes | [homogenization.md](homogenization.md) |
| Export a source subset (spectra → Zarr/FITS) | [export-and-sharing.md](export-and-sharing.md) |
| Train on cutouts or spectra with PyTorch (`uv sync --extra ml`) | [performance.md](performance.md#machine-learning-datasets) · [notebook 13](../notebooks/13_pytorch_training_loop.ipynb) |
| Speed up workers, caches or ID lookups | [performance.md](performance.md) |
| Plot SED + spectrum for one source | [plotting.md](plotting.md) |
| All `dl-*` commands | [cli-reference.md](cli-reference.md) |
| Troubleshoot | [troubleshooting.md](troubleshooting.md) |

---

## Roles: analysts vs ingest operators

| Role | Install | `DATA_LAKE_CONFIG` | `LAKE_INGEST_TOKEN` | Data path |
|------|---------|-------------------|---------------------|-----------|
| **Analyst** | `uv sync --extra dev` | Shared deployment config | **Not used** | Read-only mount |
| **Ingest operator** | Same package | Same or writable deployment | **Required** for `dl-ingest-*` | Read-write |

Installing the package grants no ingest rights. Production lakes should rely on **filesystem permissions** (analysts cannot write Zarr tiles) as the primary control.

**Rotate the ingest token:**

```bash
dl-set-ingest-token --ingest-token 'new-secret'
```

---

## Dependencies

Core: `pyarrow`, `zarr>=3`, `numcodecs`, `duckdb`, `polars`, `astropy`, `scipy`,
`healpy`, `mocpy[plots]`, `numpy`, `h5py`, `tqdm`, `click`.

Optional extras:

| Extra | When to add | How to install |
|-------|-------------|----------------|
| `dev` | Development, notebooks, matplotlib | `uv sync --extra dev` |
| `fitsio` | Fast FITS reading (large catalogs) | `uv sync --extra fitsio` |
| `desi` | DESI coadd ingest (adds `desispec`) | `uv sync --extra desi` |
| `mcp` | MCP servers for AI agents (`dl-mcp-docs`, `dl-mcp-lake`) | `uv sync --extra mcp` or `pip install "astro-data-lake[mcp]"` |
| `viz` | SED + spectrum plots (`dl-plot-source`) | `uv sync --extra viz` |
| `ml` | PyTorch datasets (`data_lake.ml`, adds `torch`) | `uv sync --extra ml` |
| `moc` | No-op alias (mocpy is already core) | `uv sync --extra moc` |

Catalog queries (`CatalogAccessor.query`) return **Polars** DataFrames by default (`fmt="polars"`). Use `fmt="arrow"` or `fmt="astropy"` when needed.
