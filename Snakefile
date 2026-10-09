# One SLURM job per config in config/euclid-bbh-sweep.
#
# Submit from the repo root:
#     uv run snakemake --profile profiles/slurm --cores N
# Replace N with the number of CPU cores to allocate to each analysis job.
#
# Local dry-run (does not submit):
#     uv run snakemake -n
#
# After the SLURM jobs, corner plots run on the submit host: for each config
# other than the baseline, `corner_cosmo` overlays its joint Fisher matrix on
# the baseline's; `corner_aa_joint` compares that config's AA and joint matrices.

from pathlib import Path
import tomllib

CONFIG_DIR = Path("config/euclid-bbh-sweep")
OUTPUT_ROOT = Path("outputs/euclid_bbh_sweep_v1")

# Config every other config is compared against in the corner plots.
BASELINE = "baseline"
# Corner plots show these cosmological parameters and the sixth galaxy and GW
# bin biases; the other bias parameters are marginalized over. fimx plot needs
# each plotted parameter in both files, so a config that fixes one (no-as fixes
# A_s) overrides the list.
CORNER_PARAMETERS = [
    "cosmo.H0",
    "cosmo.Omega_m",
    "cosmo.omega_b",
    "cosmo.A_s",
    "cosmo.n_s",
    "b_g[5]",
    "b_bbh[5]",
]
CORNER_PARAMETERS_OVERRIDE = {
    "no-as": [
        "cosmo.H0",
        "cosmo.Omega_m",
        "cosmo.omega_b",
        "cosmo.n_s",
        "b_g[5]",
        "b_bbh[5]",
    ],
}
# The AA Fisher matrices contain galaxy biases but no BBH biases.
AA_JOINT_PARAMETERS = [
    parameter for parameter in CORNER_PARAMETERS if parameter != "b_bbh[5]"
]
AA_JOINT_PARAMETERS_OVERRIDE = {
    name: [parameter for parameter in parameters if parameter != "b_bbh[5]"]
    for name, parameters in CORNER_PARAMETERS_OVERRIDE.items()
}
# PNG runs fit fNL in both AA and joint; baseline fixes it, so it is absent
# from the baseline overlay's shared parameter list above.
for name in ("fnl-positive", "fnl-negative", "fnl-p16"):
    AA_JOINT_PARAMETERS_OVERRIDE[name] = [
        *AA_JOINT_PARAMETERS[:5], "cosmo.fNL", *AA_JOINT_PARAMETERS[5:]
    ]
# Fisher matrix that goes into the corner plot: joint, AA or BB.
FISHER_MATRIX = "joint"
# Vector output for the corner plots. Keep the rule targets and outputs tied
# to the same extension so Snakemake requests the format fimx writes.
CORNER_FORMAT = ".pdf"
CORNER_DPI = 300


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


def fisher_file(name: str, matrix: str = FISHER_MATRIX) -> str:
    return str(OUTPUT_ROOT / name / f"{name}_{matrix}.nc")


if BASELINE not in OUTPUTS:
    raise SystemExit(f"No {BASELINE}.toml in {CONFIG_DIR}")

VARIATIONS = [name for name in OUTPUTS if name != BASELINE]
CORNER_FIGURES = [
    str(
        OUTPUT_ROOT
        / name
        / f"comparison_baseline_{FISHER_MATRIX}{CORNER_FORMAT}"
    )
    for name in VARIATIONS
]
AA_JOINT_CORNER_FIGURES = [
    str(OUTPUT_ROOT / name / f"corner_AA_vs_joint{CORNER_FORMAT}") for name in OUTPUTS
]

# Cheap steps that need no SLURM allocation.
localrules:
    all,
    corner_cosmo,


rule all:
    input:
        list(OUTPUTS.values()),
        CORNER_FIGURES,
        AA_JOINT_CORNER_FIGURES,


rule run_euclid_bbh:
    input:
        "config/euclid-bbh-sweep/{name}.toml",
    output:
        "outputs/euclid_bbh_sweep_v1/{name}/metadata.json",
        # The Fisher matrix in fimx's NetCDF format, for fimx plot.
        f"outputs/euclid_bbh_sweep_v1/{{name}}/{{name}}_{FISHER_MATRIX}.nc",
        "outputs/euclid_bbh_sweep_v1/{name}/{name}_AA.nc",
    # Each analysis job takes the full core allotment, so these jobs run one
    # at a time and use all cores requested with --cores.
    threads: workflow.cores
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


rule corner_cosmo:
    """Corner plot of one config's cosmological constraints over the baseline's."""
    input:
        baseline=fisher_file(BASELINE),
        variation=lambda wildcards: fisher_file(wildcards.name),
    output:
        str(
            OUTPUT_ROOT
            / "{name}"
            / f"comparison_baseline_{FISHER_MATRIX}{CORNER_FORMAT}"
        ),
    params:
        parameters=lambda wildcards: " ".join(
            f"--parameters {p}"
            for p in CORNER_PARAMETERS_OVERRIDE.get(wildcards.name, CORNER_PARAMETERS)
        ),
    shell:
        """
        uv run --active --no-sync fimx plot \
            --file {input.baseline:q} --file {input.variation:q} \
            --analysis-label {BASELINE:q} --analysis-label {wildcards.name:q} \
            --figure-file {output:q} --figure-dpi {CORNER_DPI} {params.parameters}
        """


rule corner_aa_joint:
    """Corner plot comparing each config's AA and joint constraints."""
    input:
        aa=lambda wildcards: fisher_file(wildcards.name, "AA"),
        joint=lambda wildcards: fisher_file(wildcards.name, "joint"),
    output:
        str(OUTPUT_ROOT / "{name}" / f"corner_AA_vs_joint{CORNER_FORMAT}"),
    params:
        parameters=lambda wildcards: " ".join(
            f"--parameters {p}"
            for p in AA_JOINT_PARAMETERS_OVERRIDE.get(
                wildcards.name, AA_JOINT_PARAMETERS
            )
        ),
    shell:
        """
        uv run --active --no-sync fimx plot \
            --file {input.aa:q} --file {input.joint:q} \
            --analysis-label gg --analysis-label joint \
            --figure-file {output:q} --figure-dpi {CORNER_DPI} {params.parameters}
        """
