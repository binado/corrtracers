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


# Vector output for the corner plots. Keep the rule targets and outputs tied
# to the same extension so Snakemake requests the format fimx writes.
CORNER_FORMAT = ".pdf"
CORNER_DPI = 300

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


# Cheap steps that need no SLURM allocation.
localrules:
    all,
    corner_cosmo,
    fnl_summary,
    fnl_sweep,
    lsst_bbh,
    lsst_bbh_corners,
    corner_lsst_bbh,
    correlation_lsst_bbh,


include: "workflow/rules/euclid_bbh.smk"
include: "workflow/rules/euclid_bbh_fnl.smk"
include: "workflow/rules/lsst_bbh.smk"


rule all:
    default_target: True
    input:
        list(OUTPUTS.values()),
        CORNER_FIGURES,
        AA_JOINT_CORNER_FIGURES,
        list(FNL_OUTPUTS.values()),
        FNL_SIGMA_SUMMARY,
        LSST_BBH_CORNERS,
        LSST_BBH_MATRIX_PLOTS,
