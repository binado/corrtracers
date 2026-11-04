# One SLURM job per config in config/euclid-bbh-sweep, and one per config in
# config/euclid-bbh-fnl-sweep (the f_NL sensitivity sweep, run by
# notebooks/euclid_bbh_fnl.py; `snakemake fnl_sweep` runs only that one).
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
# `fnl_summary` collects sigma(f_NL) from every f_NL sweep run into a CSV and one
# figure per fiducial f_NL.

from pathlib import Path
import tomllib

CONFIG_DIR = Path("config/euclid-bbh-sweep")
OUTPUT_ROOT = Path("outputs/euclid_bbh_sweep_v1")
FNL_CONFIG_DIR = Path("config/euclid-bbh-fnl-sweep")
FNL_OUTPUT_ROOT = Path("outputs/euclid_bbh_fnl_sweep_v2")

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

# LSST 3x2pt + BBH: run independently with `snakemake lsst_bbh`.
# Override the TOML with --config lsst_bbh_config=path/to/config.toml.
LSST_BBH_CONFIG = Path(config.get("lsst_bbh_config", "config/fisher_3x2pt_bbh_fnl_v1.toml"))
with LSST_BBH_CONFIG.open("rb") as handle:
    LSST_BBH_SETTINGS = tomllib.load(handle)
LSST_BBH_OUTPUT = Path(LSST_BBH_SETTINGS["output_dir"])
LSST_BBH_TREATMENTS = ["bias_marginalized", "bias_fixed"]
LSST_BBH_PARAMETERS = [
    "cosmo.h", "cosmo.Omega_b", "cosmo.Omega_c", "cosmo.ln1e9As",
    "cosmo.n_s", "cosmo.fNL",
]


def lsst_bbh_fisher(matrix: str) -> str:
    return str(LSST_BBH_OUTPUT / f"{LSST_BBH_OUTPUT.name}_{matrix}.nc")


LSST_BBH_MATRICES = [
    lsst_bbh_fisher(f"{survey}_{suffix}")
    for survey in ("gg", "LSST", "GW", "joint")
    for suffix in [*LSST_BBH_TREATMENTS, "full_response"]
]
LSST_BBH_CORNERS = [
    str(LSST_BBH_OUTPUT / f"corner_gg_vs_joint_{treatment}{CORNER_FORMAT}")
    for treatment in LSST_BBH_TREATMENTS
]


def output_metadata(config_path: Path, output_root: Path) -> str:
    """Completion marker written last by the analysis notebook.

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
    expected = output_root / config_path.stem / "metadata.json"
    if metadata != expected:
        raise SystemExit(
            f"{config_path} output_dir is {output_dir!r}; "
            f"expected {output_root / config_path.stem}"
        )
    return str(metadata)


CONFIGS = sorted(CONFIG_DIR.glob("*.toml"))
if not CONFIGS:
    raise SystemExit(f"No TOML configs found in {CONFIG_DIR}")

OUTPUTS = {cfg.stem: output_metadata(cfg, OUTPUT_ROOT) for cfg in CONFIGS}

FNL_CONFIGS = sorted(FNL_CONFIG_DIR.glob("*.toml"))
if not FNL_CONFIGS:
    raise SystemExit(f"No TOML configs found in {FNL_CONFIG_DIR}")
FNL_OUTPUTS = {cfg.stem: output_metadata(cfg, FNL_OUTPUT_ROOT) for cfg in FNL_CONFIGS}
FNL_SUMMARIES = [
    str(FNL_OUTPUT_ROOT / name / "fnl_summary.json") for name in FNL_OUTPUTS
]

def fiducial_tag(f_nl: float) -> str:
    """Matches scripts/summarize_fnl_sweep.py: m50 for -50, 0, p50 for +50."""
    return f"{f_nl:g}".replace("-", "m") if f_nl <= 0 else f"p{f_nl:g}"


def fiducial_fnl(config_path: Path) -> float:
    with config_path.open("rb") as handle:
        return float(tomllib.load(handle).get("f_nl_fiducial", 0.0))


FNL_SIGMA_PREFIX = str(FNL_OUTPUT_ROOT / "fnl_sigma_summary")
FNL_SIGMA_CSV = f"{FNL_SIGMA_PREFIX}.csv"
# One figure per fiducial f_NL found in the configs.
FNL_SIGMA_FIGURES = [
    f"{FNL_SIGMA_PREFIX}_fnl{fiducial_tag(f)}.pdf"
    for f in sorted({fiducial_fnl(cfg) for cfg in FNL_CONFIGS})
]
FNL_SIGMA_SUMMARY = [FNL_SIGMA_CSV, *FNL_SIGMA_FIGURES]

# Thread and uv environment shared by the analysis rules. Each analysis job takes
# the full core allotment.
ANALYSIS_ENV = """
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
"""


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
    fnl_summary,
    fnl_sweep,
    lsst_bbh,
    lsst_bbh_corners,
    corner_lsst_bbh,


rule all:
    input:
        list(OUTPUTS.values()),
        CORNER_FIGURES,
        AA_JOINT_CORNER_FIGURES,
        list(FNL_OUTPUTS.values()),
        FNL_SIGMA_SUMMARY,
        LSST_BBH_CORNERS,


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
        ANALYSIS_ENV + """
        # --active --no-sync: use the already-synced shared venv. With
        # storage-local-copies the cwd is a node-local copy of this job's
        # inputs and has no pyproject.toml, so plain `uv run` cannot resolve
        # a project and ignores VIRTUAL_ENV. --group notebooks is the group
        # this analysis imports (camb, h5py, pandas, pydantic-settings). Under --no-sync it is
        # not installed on the fly, so the venv must already include it
        # (`uv sync --group notebooks`).
        $NANNY uv run --active --no-sync --group notebooks python notebooks/euclid_bbh.py --config {input:q}
        """


rule run_euclid_bbh_fnl:
    input:
        "config/euclid-bbh-fnl-sweep/{name}.toml",
    output:
        "outputs/euclid_bbh_fnl_sweep_v2/{name}/metadata.json",
        "outputs/euclid_bbh_fnl_sweep_v2/{name}/fnl_summary.json",
    threads: workflow.cores
    shell:
        ANALYSIS_ENV + """
        $NANNY uv run --active --no-sync --group notebooks python notebooks/euclid_bbh_fnl.py --config {input:q}
        """


rule run_lsst_bbh:
    """Run the v1 LSST/BBH notebook, including the separate gg-only forecast."""
    input:
        config=str(LSST_BBH_CONFIG),
        notebook="notebooks/fisher_3x2pt_bbh_fnl.py",
    output:
        metadata=str(LSST_BBH_OUTPUT / "metadata.json"),
        spectra=str(LSST_BBH_OUTPUT / "results.h5"),
        matrices=LSST_BBH_MATRICES,
    threads: workflow.cores
    shell:
        ANALYSIS_ENV + """
        $NANNY uv run --active --no-sync --group notebooks python {input.notebook:q} --config {input.config:q}
        """


rule corner_lsst_bbh:
    """Overlay galaxy-count clustering alone with LSST 3x2pt + BBH joint."""
    input:
        gg=lambda wildcards: lsst_bbh_fisher(f"gg_{wildcards.treatment}"),
        joint=lambda wildcards: lsst_bbh_fisher(f"joint_{wildcards.treatment}"),
    output:
        str(LSST_BBH_OUTPUT / f"corner_gg_vs_joint_{{treatment}}{CORNER_FORMAT}"),
    wildcard_constraints:
        treatment="bias_marginalized|bias_fixed",
    params:
        parameters=" ".join(f"--parameters {p}" for p in LSST_BBH_PARAMETERS),
    shell:
        """
        uv run --active --no-sync fimx plot \
            --file {input.gg:q} --file {input.joint:q} \
            --analysis-label 'gg only' --analysis-label 'joint (LSST 3x2pt + BBH)' \
            --missing-params marginalize --inversion-method cholesky \
            --figure-file {output:q} --figure-dpi {CORNER_DPI} {params.parameters}
        """


rule lsst_bbh_corners:
    """Generate gg-only versus joint cosmology corners for both bias treatments."""
    input:
        LSST_BBH_CORNERS,


rule lsst_bbh:
    """Run only the LSST/BBH forecast and its gg-only versus joint corners."""
    input:
        str(LSST_BBH_OUTPUT / "metadata.json"),
        LSST_BBH_CORNERS,


rule fnl_summary:
    """sigma(f_NL) of every f_NL sweep run, as a CSV and a figure."""
    input:
        FNL_SUMMARIES,
    output:
        csv=FNL_SIGMA_CSV,
        figures=FNL_SIGMA_FIGURES,
    params:
        summaries=" ".join(f"--summary {p}" for p in FNL_SUMMARIES),
    shell:
        """
        uv run --active --no-sync python scripts/summarize_fnl_sweep.py \
            {params.summaries} \
            --output-csv {output.csv:q} --output-figure-prefix {FNL_SIGMA_PREFIX:q}
        """


rule fnl_sweep:
    """Run only the f_NL sweep and its summary."""
    input:
        FNL_SIGMA_SUMMARY,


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
