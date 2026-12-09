"""Enumerate HEALPix tiles by the lake layout instead of a recursive glob.

Tiles live at ``<survey_root>/Norder=N/Dir=D/Npix=P.<ext>``. ``Path.rglob`` also
descends into every Zarr store (one directory per array, one file per chunk or
shard), so on a survey with thousands of tiles it lists millions of entries; on
Lustre/NFS each listing is a metadata round trip.  :func:`iter_tile_paths` lists
only the three layout levels and never enters a tile.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

_NORDER = "Norder="
_DIR = "Dir="
_NPIX = "Npix="


def _sorted_entries(path: str) -> list[os.DirEntry]:
    try:
        with os.scandir(path) as it:
            return sorted(it, key=lambda e: e.name)
    except (FileNotFoundError, NotADirectoryError):
        return []


def _is_tile(entry: os.DirEntry, suffix: str) -> bool:
    return entry.name.startswith(_NPIX) and entry.name.endswith(suffix)


def iter_tile_paths(survey_root: Path | str, suffix: str) -> Iterator[Path]:
    """Yield ``Npix=*<suffix>`` tile paths under *survey_root* in sorted path order.

    *suffix* is ``".zarr"`` or ``".parquet"``.  Tiles directly under the survey
    root or a ``Norder=`` directory (no ``Dir=`` level) are also yielded.
    The order matches ``sorted(survey_root.rglob(f"Npix=*{suffix}"))``.
    """
    for top in _sorted_entries(str(survey_root)):
        if _is_tile(top, suffix):
            yield Path(top.path)
        elif top.name.startswith(_NORDER) and top.is_dir():
            for mid in _sorted_entries(top.path):
                if _is_tile(mid, suffix):
                    yield Path(mid.path)
                elif mid.name.startswith(_DIR) and mid.is_dir():
                    for leaf in _sorted_entries(mid.path):
                        if _is_tile(leaf, suffix):
                            yield Path(leaf.path)


def tile_npix(path: Path | str) -> int | None:
    """HEALPix pixel of a tile path (``Npix=123.zarr`` → 123), or ``None``."""
    name = Path(path).name
    if not name.startswith(_NPIX):
        return None
    stem = name[len(_NPIX):].split(".", 1)[0]
    return int(stem) if stem.isdigit() else None
