OUTPUT_ROOT = Path("outputs/euclid_bbh_sweep_v1")
BASELINE = "baseline"
FISHER_MATRIX = "joint"

BASELINE_OUTPUT = output_metadata(
    Path("config/euclid-bbh-sweep/baseline.toml"), OUTPUT_ROOT
)
BASELINE_CORNER = str(OUTPUT_ROOT / BASELINE / f"corner_AA_vs_joint{CORNER_FORMAT}")
AA_JOINT_PARAMETERS = [
    "cosmo.H0", "cosmo.Omega_m", "cosmo.omega_b", "cosmo.A_s", "cosmo.n_s", "b_g[5]",
]


rule run_euclid_bbh:
    input:
        "config/euclid-bbh-sweep/baseline.toml",
    output:
        "outputs/euclid_bbh_sweep_v1/baseline/metadata.json",
        # The Fisher matrix in fimx HDF5 format, for fimx plot.
        f"outputs/euclid_bbh_sweep_v1/baseline/baseline_{FISHER_MATRIX}.h5",
        "outputs/euclid_bbh_sweep_v1/baseline/baseline_AA.h5",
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



rule euclid_bbh:
    """Run the Euclid x BBH baseline and its AA-vs-joint corner."""
    input:
        BASELINE_OUTPUT,
        BASELINE_CORNER,


rule corner_aa_joint:
    """Compare the baseline AA and joint constraints."""
    input:
        aa=str(OUTPUT_ROOT / BASELINE / "baseline_AA.h5"),
        joint=str(OUTPUT_ROOT / BASELINE / "baseline_joint.h5"),
    output:
        BASELINE_CORNER,
    params:
        parameters=" ".join(f"--parameters {p}" for p in AA_JOINT_PARAMETERS),
    shell:
        """
        uv run --active --no-sync fimx plot corner \
            {input.aa:q} {input.joint:q} \
            --analysis-label gg --analysis-label joint \
            --output-file {output:q} --figure-dpi {CORNER_DPI} {params.parameters}
        """
