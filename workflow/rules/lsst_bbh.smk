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
    output:
        str(LSST_BBH_OUTPUT / f"corner_lsst_vs_joint_{{treatment}}{CORNER_FORMAT}"),
    wildcard_constraints:
        treatment="bias_marginalized|bias_fixed",
    params:
        parameters=" ".join(f"--parameters {p}" for p in LSST_BBH_PARAMETERS),
    shell:
        """
        export MPLBACKEND=Agg
        uv run --active --no-sync fimx plot corner \
            {input.lsst:q} {input.joint:q} \
            --analysis-label 'LSST 3x2pt only' --analysis-label 'joint (LSST 3x2pt + BBH)' \
            --missing-params marginalize --inversion-method cholesky \
            --output-file {output:q} --figure-dpi {CORNER_DPI} {params.parameters}
        """


rule correlation_lsst_bbh:
    """Correlation heatmap of the cosmological parameters from one stored covariance."""
    input:
        lambda wildcards: lsst_bbh_fisher(wildcards.matrix),
    output:
        str(LSST_BBH_OUTPUT / f"correlation_{{matrix}}{CORNER_FORMAT}"),
    wildcard_constraints:
        matrix="|".join(LSST_BBH_COVARIANCE_MATRICES),
    params:
        cosmo=" ".join(LSST_BBH_PARAMETERS),
    shell:
        """
        export MPLBACKEND=Agg
        # fNL first, then the other cosmological parameters, then any stored biases
        # (their number depends on the bins, so the list is read from the file).
        parameters=()
        while IFS= read -r line; do parameters+=("$line"); done < <(
            uv run --active --no-sync python workflow/scripts/parameter_args.py \
                {input:q} --cosmo {params.cosmo}
        )
        uv run --active --no-sync fimx plot matrix {input:q} \
            --output-file {output:q} --figure-dpi {CORNER_DPI} "${{parameters[@]}}"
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
