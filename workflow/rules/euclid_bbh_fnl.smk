FNL_CONFIG_DIR = Path("config/euclid-bbh-fnl-sweep")
FNL_OUTPUT_ROOT = Path("outputs/euclid_bbh_fnl_sweep_v2")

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


rule euclid_bbh_fnl:
    """Run the full Euclid x BBH f_NL sweep and its summary."""
    input:
        list(FNL_OUTPUTS.values()),
        FNL_SIGMA_SUMMARY,


rule fnl_sweep:
    """Run only the f_NL sweep and its summary."""
    input:
        FNL_SIGMA_SUMMARY,
