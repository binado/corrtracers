# One SLURM job per config in config/euclid-bbh-sweep.
#
# Submit from the repo root:
#     uv run snakemake --profile profiles/slurm
#
# Local dry-run (does not submit):
#     uv run snakemake -n
#
# After the SLURM jobs, `fisher_netcdf` and `corner_cosmo` run on the submit
# host: they convert each config's Fisher matrix to a fimx NetCDF and overlay
# all configs in one corner plot of the cosmological parameters
# (outputs/euclid_bbh_sweep_v1/corner_cosmo.png).

from pathlib import Path
import tomllib

CONFIG_DIR = Path("config/euclid-bbh-sweep")
OUTPUT_ROOT = Path("outputs/euclid_bbh_sweep_v1")

# Fisher matrix in results.h5 that goes into the corner plot: joint, AA or BB.
FISHER_MATRIX = "joint"
# The corner plot shows the cosmological parameters (`cosmo.<name>`) that every
# config varies, since fimx-plot needs each plotted parameter in every file. The
# bias parameters are marginalized over.


def output_metadata(config_path: Path) -> str:
    """Completion marker written last by notebooks/euclid_bbh.py.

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


def cosmo_parameters() -> list[str]:
    active = []
    for config_path in CONFIGS:
        with config_path.open("rb") as handle:
            active.append(tomllib.load(handle)["active_cosmology_parameters"])
    shared = [name for name in active[0] if all(name in other for other in active)]
    if not shared:
        raise SystemExit("The configs share no active cosmological parameter")
    return [f"cosmo.{name}" for name in shared]


COSMO_PARAMETERS = cosmo_parameters()
FISHER_FILES = [str(OUTPUT_ROOT / "fisher" / f"{name}.nc") for name in OUTPUTS]
CORNER_FIGURE = OUTPUT_ROOT / "corner_cosmo.png"

# Cheap steps that need no SLURM allocation.
localrules:
    all,
    fisher_netcdf,
    corner_cosmo,


rule all:
    input:
        list(OUTPUTS.values()),
        str(CORNER_FIGURE),


rule run_euclid_bbh:
    input:
        "config/euclid-bbh-sweep/{name}.toml",
    output:
        "outputs/euclid_bbh_sweep_v1/{name}/metadata.json",
    threads: 1
    shell:
        """
        export INPUT="*"
        export OUTPUT="*"
        export OMP_NUM_THREADS={threads}
        export OPENBLAS_NUM_THREADS={threads}
        export MKL_NUM_THREADS={threads}
        export BLAS_NUM_THREADS={threads}
        export UV_LINK_MODE=copy
        NANNY=
        if command -v job-nanny >/dev/null 2>&1; then
            NANNY=job-nanny
        fi
        # --active --no-sync: use the already-synced shared venv. With
        # storage-local-copies the cwd is a node-local copy of this job's
        # inputs and has no pyproject.toml, so plain `uv run` cannot resolve
        # a project and ignores VIRTUAL_ENV. --group notebooks is the group
        # this analysis imports (camb, h5py, pandas, pydantic-settings). Under --no-sync it is
        # not installed on the fly, so the venv must already include it
        # (`uv sync --group notebooks`).
        $NANNY uv run --active --no-sync --group notebooks python notebooks/euclid_bbh.py --config {input:q}
        """


rule fisher_netcdf:
    """One fimx Dataset per config.

    The file stem is the legend label in the corner plot, and fimx-plot
    needs the stems to be unique, hence ``fisher/{name}.nc``.
    """
    input:
        "outputs/euclid_bbh_sweep_v1/{name}/metadata.json",
    output:
        "outputs/euclid_bbh_sweep_v1/fisher/{name}.nc",
    params:
        results=lambda wildcards: OUTPUT_ROOT / wildcards.name / "results.h5",
        matrix=FISHER_MATRIX,
    shell:
        """
        uv run --active --no-sync python scripts/fisher_to_netcdf.py \
            {params.results:q} {output:q} --matrix {params.matrix}
        """


rule corner_cosmo:
    """Overlay every config's cosmological constraints in one corner plot."""
    input:
        FISHER_FILES,
    output:
        str(CORNER_FIGURE),
    params:
        files=lambda wildcards, input: " ".join(f"--file {f}" for f in input),
        parameters=" ".join(COSMO_PARAMETERS),
    shell:
        """
        uv run --active --no-sync fimx-plot {params.files} \
            --figure-file {output:q} --parameters {params.parameters}
        """
