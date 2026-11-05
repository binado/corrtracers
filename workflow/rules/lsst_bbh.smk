# LSST 3x2pt + BBH: run independently with `snakemake lsst_bbh`.
# Override the TOML with --config lsst_bbh_config=path/to/config.toml.
LSST_BBH_CONFIG = Path(config.get("lsst_bbh_config", "config/fisher_3x2pt_bbh_fnl_v1.toml"))
with LSST_BBH_CONFIG.open("rb") as handle:
    LSST_BBH_SETTINGS = tomllib.load(handle)
LSST_BBH_OUTPUT = Path(LSST_BBH_SETTINGS["output_dir"])
LSST_BBH_TREATMENTS = ["bias_marginalized", "bias_fixed"]
LSST_BBH_PLOT_CONFIG = "config/plotting/lsst_bbh.toml"
LSST_BBH_PLOT_SCRIPT = "workflow/scripts/plot_lsst_bbh.py"


def lsst_bbh_fisher(matrix: str) -> str:
    return str(LSST_BBH_OUTPUT / f"{LSST_BBH_OUTPUT.name}_{matrix}.h5")


LSST_BBH_MATRICES = [
    lsst_bbh_fisher(f"{survey}_{suffix}")
    for survey in ("gg", "LSST", "GW", "joint")
    for suffix in [*LSST_BBH_TREATMENTS, "full_response"]
]
# Correlation heatmaps need a stored covariance, so the full-response matrices
# (saved without inversion) are left out.
LSST_BBH_COVARIANCE_MATRICES = [
    f"{survey}_{treatment}"
    for survey in ("gg", "LSST", "GW", "joint")
    for treatment in LSST_BBH_TREATMENTS
]
LSST_BBH_MATRIX_PLOTS = [
    str(LSST_BBH_OUTPUT / f"correlation_{matrix}{CORNER_FORMAT}")
    for matrix in LSST_BBH_COVARIANCE_MATRICES
]
LSST_BBH_CORNERS = [
    str(LSST_BBH_OUTPUT / f"corner_lsst_vs_joint_{treatment}{CORNER_FORMAT}")
    for treatment in LSST_BBH_TREATMENTS
]


rule run_lsst_bbh:
    """Run the v1 LSST/BBH notebook and export its Fisher matrices."""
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
        export MPLBACKEND=Agg
        $NANNY uv run --active --no-sync --group notebooks python {input.notebook:q} --config {input.config:q}
        """


rule corner_lsst_bbh:
    """Overlay LSST 3x2pt alone with the LSST 3x2pt + BBH joint forecast."""
    input:
        lsst=lambda wildcards: lsst_bbh_fisher(f"LSST_{wildcards.treatment}"),
        joint=lambda wildcards: lsst_bbh_fisher(f"joint_{wildcards.treatment}"),
        config=LSST_BBH_PLOT_CONFIG,
        script=LSST_BBH_PLOT_SCRIPT,
    output:
        str(LSST_BBH_OUTPUT / f"corner_lsst_vs_joint_{{treatment}}{CORNER_FORMAT}"),
    wildcard_constraints:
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
        matrix=lambda wildcards: lsst_bbh_fisher(wildcards.matrix),
        config=LSST_BBH_PLOT_CONFIG,
        script=LSST_BBH_PLOT_SCRIPT,
    output:
        str(LSST_BBH_OUTPUT / f"correlation_{{matrix}}{CORNER_FORMAT}"),
    wildcard_constraints:
        matrix="|".join(LSST_BBH_COVARIANCE_MATRICES),
    shell:
        """
        export MPLBACKEND=Agg
        uv run --active --no-sync python {input.script:q} --config {input.config:q} \
            correlation {input.matrix:q} --output-file {output:q}
        """


rule lsst_bbh_corners:
    """Generate LSST 3x2pt versus joint cosmology corners for both bias treatments."""
    input:
        LSST_BBH_CORNERS,
        LSST_BBH_MATRIX_PLOTS,


rule lsst_bbh:
    """Run only the LSST/BBH forecast, its corners and correlation heatmaps."""
    input:
        str(LSST_BBH_OUTPUT / "metadata.json"),
        LSST_BBH_CORNERS,
        LSST_BBH_MATRIX_PLOTS,
