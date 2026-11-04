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

CONFIGS = sorted(CONFIG_DIR.glob("*.toml"))
if not CONFIGS:
    raise SystemExit(f"No TOML configs found in {CONFIG_DIR}")

OUTPUTS = {cfg.stem: output_metadata(cfg, OUTPUT_ROOT) for cfg in CONFIGS}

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
