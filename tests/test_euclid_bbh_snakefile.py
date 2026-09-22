"""Checks for the Euclid x BBH Snakemake workflow."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config" / "euclid-bbh-sweep"


def _metadata_paths() -> list[Path]:
    paths: list[Path] = []
    for config_path in sorted(CONFIG_DIR.glob("*.toml")):
        with config_path.open("rb") as handle:
            output_dir = tomllib.load(handle)["output_dir"]
        paths.append(Path(output_dir) / "metadata.json")
    return paths


def test_dry_run_targets_one_metadata_file_per_config() -> None:
    """Each sweep config is one job, and the shell exports INPUT/OUTPUT."""
    expected = _metadata_paths()
    assert expected, "expected TOML configs in config/euclid-bbh-sweep"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "-n",
            "--forceall",
            "--printshellcmds",
        ],
        cwd=REPO_ROOT,
        text=True,
        check=False,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    for path in expected:
        assert str(path) in output
    assert output.count("rule run_euclid_bbh:") == len(expected)
    assert 'export INPUT="*"' in output
    assert 'export OUTPUT="*"' in output
    assert "NANNY=job-nanny" in output
    assert (
        "$NANNY uv run --active --no-sync --group notebooks python "
        "notebooks/run_euclid_bbh_analysis.py --config "
    ) in output
