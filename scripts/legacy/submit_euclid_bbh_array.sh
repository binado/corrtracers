#!/usr/bin/env bash
#
# Submit run_euclid_bbh_analysis.py as a SLURM job array, one task per TOML
# config found in a directory.
#
# Each array task picks one config from a frozen manifest (so adding/removing
# configs after submission cannot reshuffle a running array) and runs:
#
#     uv run python notebooks/legacy/run_euclid_bbh_analysis.py --config <that.toml>
#
# The output location of each run is controlled by `output_dir` *inside* the
# TOML, so make sure your configs write to distinct directories.
#
# Resource requests (time, memory, cpus, partition, ...) are hardcoded as
# #SBATCH directives in the job body below — edit them there for your cluster.
#
# Usage:
#     scripts/legacy/submit_euclid_bbh_array.sh [CONFIG_DIR] [options]
#
# Options:
#     -d, --config-dir DIR   Directory to scan for *.toml configs (default: config/euclid_bbh)
#     -l, --log-dir DIR      Where SLURM logs + the manifest go (default: logs/euclid_bbh)
#     -n, --dry-run          Print the sbatch invocation and job body, submit nothing
#     -h, --help             Show this help
#
# Examples:
#     scripts/legacy/submit_euclid_bbh_array.sh config/euclid_bbh
#     scripts/legacy/submit_euclid_bbh_array.sh -d config/scan --dry-run

set -euo pipefail

# --- Resolve repo root from this script's location -------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../experiment" && pwd)"

# --- Defaults --------------------------------------------------------------
CONFIG_DIR="config/euclid_bbh"
LOG_DIR="logs/euclid_bbh"
MAX_CONCURRENT=100   # cap simultaneously running array tasks (array "%" throttle)
DRY_RUN=0

usage() { sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--config-dir) CONFIG_DIR="$2"; shift 2 ;;
        -l|--log-dir)    LOG_DIR="$2"; shift 2 ;;
        -n|--dry-run)    DRY_RUN=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        -*)              echo "Unknown option: $1" >&2; usage; exit 1 ;;
        *)               CONFIG_DIR="$1"; shift ;;  # bare positional = config dir
    esac
done

# --- Collect configs into a frozen manifest --------------------------------
# Resolve dirs relative to the repo root if they are not absolute.
[[ "$CONFIG_DIR" = /* ]] || CONFIG_DIR="${REPO_ROOT}/${CONFIG_DIR}"
[[ "$LOG_DIR"    = /* ]] || LOG_DIR="${REPO_ROOT}/${LOG_DIR}"

if [[ ! -d "$CONFIG_DIR" ]]; then
    echo "Config dir not found: $CONFIG_DIR" >&2
    exit 1
fi

# Portable read into array (avoids `mapfile`, absent on macOS' bash 3.2).
CONFIGS=()
while IFS= read -r _cfg; do
    CONFIGS+=("$_cfg")
done < <(find "$CONFIG_DIR" -maxdepth 1 -type f -name '*.toml' | sort)
N=${#CONFIGS[@]}
if [[ "$N" -eq 0 ]]; then
    echo "No *.toml configs found in: $CONFIG_DIR" >&2
    exit 1
fi

mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%dT%H%M%S)"
MANIFEST="${LOG_DIR}/configs_${STAMP}.txt"
printf '%s\n' "${CONFIGS[@]}" > "$MANIFEST"

# Array spec is inherently dynamic (depends on config count), so it is the one
# value passed on the sbatch command line rather than a fixed #SBATCH directive.
ARRAY_SPEC="0-$((N - 1))%${MAX_CONCURRENT}"

echo "Repo root      : $REPO_ROOT"
echo "Config dir     : $CONFIG_DIR"
echo "Configs found  : $N"
echo "Manifest       : $MANIFEST"
echo "Array spec     : $ARRAY_SPEC"
echo "Log dir        : $LOG_DIR"

# --- The per-task job body (heredoc piped to sbatch via stdin) --------------
# NOTE: the heredoc delimiter is UNQUOTED so $MANIFEST / $REPO_ROOT etc. are
# expanded *now* (at submit time) and baked into the script SLURM stores.
# $SLURM_ARRAY_TASK_ID stays literal (escaped) so it is read at run time.
#
# Edit the #SBATCH lines below to match your cluster (time, mem, partition...).
read -r -d '' JOB_BODY <<EOF || true
#!/usr/bin/env bash
#SBATCH --job-name=euclid_bbh
#SBATCH --output=${LOG_DIR}/%x_%A_%a.out
#SBATCH --error=${LOG_DIR}/%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
set -euo pipefail

cd "${REPO_ROOT}"

# Keep BLAS/OpenMP single-threaded to match the script's own defaults and
# avoid oversubscribing the cores SLURM allocated.
export OMP_NUM_THREADS=\${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=\${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=\${SLURM_CPUS_PER_TASK:-1}
export BLAS_NUM_THREADS=\${SLURM_CPUS_PER_TASK:-1}
export NUMBA_NUM_THREADS=\${SLURM_CPUS_PER_TASK:-1}
export NUMBA_THREADING_LAYER=workqueue
export UV_LINK_MODE=copy
export INPUT="*"
export OUTPUT="*"

CONFIG=\$(sed -n "\$((SLURM_ARRAY_TASK_ID + 1))p" "${MANIFEST}")
if [[ -z "\$CONFIG" ]]; then
    echo "No config at array index \$SLURM_ARRAY_TASK_ID in ${MANIFEST}" >&2
    exit 1
fi

echo "[\$(date -Is)] task \$SLURM_ARRAY_TASK_ID -> \$CONFIG"
job-nanny uv run --group notebooks python notebooks/legacy/run_euclid_bbh_analysis.py --config "\$CONFIG"
echo "[\$(date -Is)] task \$SLURM_ARRAY_TASK_ID done"
EOF

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo
    echo "=== DRY RUN: would run ==="
    echo "sbatch --array=${ARRAY_SPEC} <job-body>"
    echo
    echo "=== job body ==="
    printf '%s\n' "$JOB_BODY"
    exit 0
fi

# Submit the whole array as a single job.
sbatch --array="${ARRAY_SPEC}" <<<"$JOB_BODY"
