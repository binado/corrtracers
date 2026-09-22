# One SLURM job per config in config/euclid-bbh-sweep.
#
# Submit from the repo root:
#     uv run snakemake --workflow-profile profiles/slurm
#
# Local dry-run (does not submit):
#     uv run snakemake -n

from pathlib import Path
import tomllib

CONFIG_DIR = Path("config/euclid-bbh-sweep")
OUTPUT_ROOT = Path("outputs/euclid_bbh_sweep")


def output_metadata(config_path: Path) -> str:
    """Completion marker written at the end of run_euclid_bbh_analysis.py.

    Snakemake 9 only allows functions for input files, so the rule output is
    the wildcard path below. Each config's ``output_dir`` has to match that
    path or two jobs could write the same file.
    """
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    try:
        output_dir = data["output_dir"]
    except KeyError as exc:
        raise SystemExit(f"{config_path} has no output_dir") from exc
    metadata = Path(output_dir) / "metadata.json"
    expected = OUTPUT_ROOT / config_path.stem / "metadata.json"
    if metadata != expected:
        raise SystemExit(
            f"{config_path} output_dir is {output_dir!r}; "
            f"expected {OUTPUT_ROOT / config_path.stem}"
        )
    return str(metadata)


CONFIGS = sorted(CONFIG_DIR.glob("*.toml"))
if not CONFIGS:
    raise SystemExit(f"No TOML configs found in {CONFIG_DIR}")

OUTPUTS = {cfg.stem: output_metadata(cfg) for cfg in CONFIGS}


rule all:
    input:
        list(OUTPUTS.values()),


rule run_euclid_bbh:
    input:
        "config/euclid-bbh-sweep/{name}.toml",
    output:
        "outputs/euclid_bbh_sweep/{name}/metadata.json",
    threads: 1
    resources:
        # 16G and 12h, same request as scripts/submit_euclid_bbh_array.sh.
        mem_mb=16000,
        runtime=720,
    shell:
        """
        export INPUT="*"
        export OUTPUT="*"
        export OMP_NUM_THREADS={threads}
        export OPENBLAS_NUM_THREADS={threads}
        export MKL_NUM_THREADS={threads}
        export BLAS_NUM_THREADS={threads}
        export NUMBA_NUM_THREADS={threads}
        export NUMBA_THREADING_LAYER=workqueue
        export UV_LINK_MODE=copy
        NANNY=
        if command -v job-nanny >/dev/null 2>&1; then
            NANNY=job-nanny
        fi
        # --active --no-sync: use the already-synced shared venv. With
        # storage-local-copies the cwd is a node-local copy of this job's
        # inputs and has no pyproject.toml, so plain `uv run` cannot resolve
        # a project and ignores VIRTUAL_ENV. --group notebooks is the group
        # this analysis imports (pandas and the rest). Under --no-sync it is
        # not installed on the fly, so the venv must already include it
        # (`uv sync --group notebooks`).
        $NANNY uv run --active --no-sync --group notebooks python notebooks/run_euclid_bbh_analysis.py --config {input:q}
        """
