# LSST 3x2pt + BBH: run independently with `snakemake lsst_bbh`.
#
# One run per config/lsst_bbh/{run}.toml, varying the BBH setup or the PNG
# response treatment. Select runs with --config lsst_bbh_runs=setup-1,setup-2
# (all runs are selected by default). The workflow passes outputs/lsst_bbh/{run}
# to the notebook via --output-dir.
LSST_BBH_CONFIG_DIR = Path("config/lsst_bbh")
LSST_BBH_ROOT = Path("outputs/lsst_bbh")
_runs = config.get("lsst_bbh_runs") or sorted(
    path.stem for path in LSST_BBH_CONFIG_DIR.glob("*.toml")
)
LSST_BBH_RUNS = _runs.split(",") if isinstance(_runs, str) else list(_runs)
LSST_BBH_TREATMENTS = ["bias_marginalized", "bias_fixed"]
LSST_BBH_SURVEYS = ("gg", "LSST", "GW", "joint")
LSST_BBH_PLOT_CONFIG = "config/plotting/lsst_bbh.toml"
LSST_BBH_PLOT_SCRIPT = "workflow/scripts/plot_lsst_bbh.py"

LSST_BBH_PLOT_RUNS = []
for _run in LSST_BBH_RUNS:
    with (LSST_BBH_CONFIG_DIR / f"{_run}.toml").open("rb") as handle:
        _settings = tomllib.load(handle)
    # A flat bphi prior is exactly degenerate with fNL, so no covariance is
    # stored and the covariance-based plots cannot be made.
    if _settings.get("bphi_treatment", "fixed") != "marginalized":
        LSST_BBH_PLOT_RUNS.append(_run)
LSST_BBH_RUN_CONSTRAINT = "|".join(LSST_BBH_RUNS)

# Full-response matrices are saved without inversion.
LSST_BBH_MATRICES = [
    str(LSST_BBH_ROOT / "{run}" / f"{{run}}_{survey}_{suffix}.h5")
    for survey in LSST_BBH_SURVEYS
    for suffix in [*LSST_BBH_TREATMENTS, "full_response"]
]
LSST_BBH_COVARIANCE_MATRICES = [
    f"{survey}_{treatment}"
    for survey in LSST_BBH_SURVEYS
    for treatment in LSST_BBH_TREATMENTS
]
LSST_BBH_MATRIX_PLOTS = [
    str(LSST_BBH_ROOT / run / f"correlation_{matrix}{CORNER_FORMAT}")
    for run in LSST_BBH_PLOT_RUNS
    for matrix in LSST_BBH_COVARIANCE_MATRICES
]
LSST_BBH_TABLES = [
    str(LSST_BBH_ROOT / run / f"errors_{matrix}.tex")
    for run in LSST_BBH_PLOT_RUNS
    for matrix in LSST_BBH_COVARIANCE_MATRICES
]
LSST_BBH_CORNERS = [
    str(LSST_BBH_ROOT / run / f"corner_lsst_vs_joint_{treatment}{CORNER_FORMAT}")
    for run in LSST_BBH_PLOT_RUNS
    for treatment in LSST_BBH_TREATMENTS
]


def lsst_bbh_fisher(run: str, matrix: str) -> str:
    return str(LSST_BBH_ROOT / run / f"{run}_{matrix}.h5")


rule run_lsst_bbh:
    """Run the v1 LSST/BBH notebook for one config and export its Fisher matrices."""
    input:
        config=str(LSST_BBH_CONFIG_DIR / "{run}.toml"),
        notebook="notebooks/fisher_3x2pt_bbh_fnl.py",
    output:
        metadata=str(LSST_BBH_ROOT / "{run}" / "metadata.json"),
        spectra=str(LSST_BBH_ROOT / "{run}" / "results.h5"),
        matrices=LSST_BBH_MATRICES,
    params:
        output_dir=lambda wildcards: str(LSST_BBH_ROOT / wildcards.run),
    wildcard_constraints:
        run=LSST_BBH_RUN_CONSTRAINT,
    threads: workflow.cores
    shell:
        ANALYSIS_ENV + """
        export MPLBACKEND=Agg
        $NANNY uv run --active --no-sync --group notebooks python {input.notebook:q} --config {input.config:q} \
            --output-dir {params.output_dir:q}
        """


rule corner_lsst_bbh:
    """Overlay LSST 3x2pt alone with the LSST 3x2pt + BBH joint forecast."""
    input:
        lsst=lambda wildcards: lsst_bbh_fisher(wildcards.run, f"LSST_{wildcards.treatment}"),
        joint=lambda wildcards: lsst_bbh_fisher(wildcards.run, f"joint_{wildcards.treatment}"),
        config=LSST_BBH_PLOT_CONFIG,
        script=LSST_BBH_PLOT_SCRIPT,
    output:
        str(LSST_BBH_ROOT / "{run}" / f"corner_lsst_vs_joint_{{treatment}}{CORNER_FORMAT}"),
    wildcard_constraints:
        run=LSST_BBH_RUN_CONSTRAINT,
        treatment="bias_marginalized|bias_fixed",
    shell:
        """
        export MPLBACKEND=Agg
        uv run --active --no-sync python {input.script:q} --config {input.config:q} \
            corner {input.lsst:q} {input.joint:q} --output-file {output:q}
        """


rule correlation_lsst_bbh:
    """Correlation heatmap (fNL, cosmology, then biases) from one stored covariance."""
    input:
        matrix=lambda wildcards: lsst_bbh_fisher(wildcards.run, wildcards.matrix),
        config=LSST_BBH_PLOT_CONFIG,
        script=LSST_BBH_PLOT_SCRIPT,
    output:
        str(LSST_BBH_ROOT / "{run}" / f"correlation_{{matrix}}{CORNER_FORMAT}"),
    wildcard_constraints:
        run=LSST_BBH_RUN_CONSTRAINT,
        matrix="|".join(LSST_BBH_COVARIANCE_MATRICES),
    shell:
        """
        export MPLBACKEND=Agg
        uv run --active --no-sync python {input.script:q} --config {input.config:q} \
            correlation {input.matrix:q} --output-file {output:q}
        """


rule table_lsst_bbh:
    """LaTeX table of marginalized errors from one stored covariance."""
    input:
        matrix=lambda wildcards: lsst_bbh_fisher(wildcards.run, wildcards.matrix),
        config=LSST_BBH_PLOT_CONFIG,
        script=LSST_BBH_PLOT_SCRIPT,
    output:
        str(LSST_BBH_ROOT / "{run}" / "errors_{matrix}.tex"),
    wildcard_constraints:
        run=LSST_BBH_RUN_CONSTRAINT,
        matrix="|".join(LSST_BBH_COVARIANCE_MATRICES),
    shell:
        """
        uv run --active --no-sync python {input.script:q} --config {input.config:q} \
            table {input.matrix:q} --output-file {output:q}
        """


rule lsst_bbh_corners:
    """Generate corners, correlation heatmaps and error tables for every run with a covariance."""
    input:
        LSST_BBH_CORNERS,
        LSST_BBH_MATRIX_PLOTS,
        LSST_BBH_TABLES,


rule lsst_bbh:
    """Run the LSST/BBH forecast for every selected config, plus its plots."""
    input:
        expand(str(LSST_BBH_ROOT / "{run}" / "metadata.json"), run=LSST_BBH_RUNS),
        LSST_BBH_CORNERS,
        LSST_BBH_MATRIX_PLOTS,
        LSST_BBH_TABLES,
