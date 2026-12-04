"""Smoke-test that a built wheel ships docs and exposes dl-* console scripts."""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.slow
def test_wheel_install_has_docs_and_dl_commands(tmp_path: Path) -> None:
    """Build is assumed present under dist/, or we build once here."""
    dist = ROOT / "dist"
    wheels = sorted(dist.glob("astro_data_lake-*-py3-none-any.whl"))
    if not wheels:
        subprocess.run(
            ["uv", "build"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
        wheels = sorted(dist.glob("astro_data_lake-*-py3-none-any.whl"))
    assert wheels, "uv build did not produce a wheel"
    wheel = wheels[-1]

    venv_dir = tmp_path / "venv"
    venv.create(venv_dir, with_pip=True)
    pip = venv_dir / "bin" / "pip"
    py = venv_dir / "bin" / "python"
    subprocess.run(
        [str(pip), "install", "--quiet", str(wheel)],
        check=True,
        cwd=tmp_path,  # not the repo: avoid accidental editable imports
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
    )

    probe = r"""
from data_lake.doc_index import list_cli_commands, list_doc_paths
paths = list_doc_paths()
assert paths, "list_doc_paths() empty after wheel install"
assert "quickstart.md" in paths
cmds = {c["name"] for c in list_cli_commands()}
assert "dl-mcp-docs" in cmds
assert "dl-ingest-catalog" in cmds
print("ok", len(paths), len(cmds))
"""
    # Run with cwd outside the repo so pythonpath=["."] in pytest cannot leak.
    result = subprocess.run(
        [str(py), "-c", probe],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": "",
        },
    )
    assert "ok" in result.stdout
