#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: run-notebook.sh [--clear] [--dry-run] [--notebook-dir DIR] [NOTEBOOK_PATH]"
    exit 0
}

check_jupyter() {
    if ! command -v jupyter &> /dev/null; then
        echo "Error: jupyter not found. Please install jupyter."
        return 1
    fi
    return 0
}

validate_notebook() {
    local notebook="$1"
    if [ ! -f "$notebook" ]; then
        echo "Error: Notebook file not found: $notebook"
        return 1
    fi
    if [[ "$notebook" != *.ipynb ]]; then
        echo "Error: File does not have .ipynb extension: $notebook"
        return 1
    fi
    if ! python3 -c "import json; json.load(open('$notebook'))" &> /dev/null; then
        echo "Error: Invalid notebook JSON: $notebook"
        return 1
    fi
    return 0
}

run_notebook() {
    local notebook="$1"
    if ! check_jupyter; then
        return 1
    fi
    if ! validate_notebook "$notebook"; then
        return 1
    fi
    if [ $dry_run -eq 1 ]; then
        echo "[DRY RUN] Would execute notebook: $notebook"
        return 0
    fi
    jupyter nbconvert --execute --inplace "$notebook"
    return $?
}

clear_notebook() {
    local notebook="$1"
    if ! check_jupyter; then
        return 1
    fi
    if ! validate_notebook "$notebook"; then
        return 1
    fi
    if [ $dry_run -eq 1 ]; then
        echo "[DRY RUN] Would clear outputs from: $notebook"
        return 0
    fi
    jupyter nbconvert --clear-output "$notebook"
    return $?
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
clear=0
dry_run=0
notebook_path=""
notebook_dir="notebooks/"

while [ $# -gt 0 ]; do
    case "$1" in
        --notebook-dir)
            notebook_dir="${2:-notebooks/}"
            shift 2
            ;;
        --clear)
            clear=1
            shift
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        -h|--help)
            usage
            ;;
        -*)
            echo "Unknown argument: $1"
            exit 1
            ;;
        *)
            if [ -z "$notebook_path" ]; then
                notebook_path="$1"
                shift
            else
                echo "Error: Multiple notebook paths provided"
                exit 1
            fi
            ;;
    esac
done

dir="$(cd "$SCRIPT_DIR/../${notebook_dir:-notebooks/}" && pwd)"

if [ -n "$notebook_path" ]; then
    if [ $clear -eq 1 ]; then
        clear_notebook "$notebook_path" || exit 1
    else
        echo "Running notebook: $notebook_path"
        run_notebook "$notebook_path" || exit 1
    fi
else
    has_fzf=1
    if ! command -v fzf &> /dev/null; then
        has_fzf=0
    fi

    if [ $has_fzf -eq 1 ]; then
        selected_notebook=$(find "$dir" -name "*.ipynb" | fzf --height 40% --prompt="Select notebook:")
        if [ ! -f "$selected_notebook" ]; then
            echo "No notebook selected. Exiting."
            exit 1
        fi
        if [ $clear -eq 1 ]; then
            clear_notebook "$selected_notebook" || exit 1
        else
            echo "Running notebook: $selected_notebook"
            run_notebook "$selected_notebook" || exit 1
        fi
    else
        echo "Error: fzf not found. Please install fzf or specify a notebook path as a positional argument."
        exit 1
    fi
fi
