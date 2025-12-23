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
    if [ $DRY_RUN -eq 1 ]; then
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
    if [ $DRY_RUN -eq 1 ]; then
        echo "[DRY RUN] Would clear outputs from: $notebook"
        return 0
    fi
    jupyter nbconvert --clear-output "$notebook"
    return $?
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEAR=0
DRY_RUN=0
NOTEBOOK_PATH=""

while [ $# -gt 0 ]; do
    case "$1" in
        --notebook-dir)
            NOTEBOOK_DIR=${2:-"notebooks/"}
            shift 2
            ;;
        --clear)
            CLEAR=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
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
            if [ -z "$NOTEBOOK_PATH" ]; then
                NOTEBOOK_PATH="$1"
                shift
            else
                echo "Error: Multiple notebook paths provided"
                exit 1
            fi
            ;;
    esac
done

DIR="$(cd "$SCRIPT_DIR/../${NOTEBOOK_DIR:-notebooks/}" && pwd)"

if [ -n "$NOTEBOOK_PATH" ]; then
    if [ ! -f "$NOTEBOOK_PATH" ]; then
        echo "Error: Notebook file not found: $NOTEBOOK_PATH"
        exit 1
    fi
    if [[ "$NOTEBOOK_PATH" != *.ipynb ]]; then
        echo "Error: File does not have .ipynb extension: $NOTEBOOK_PATH"
        exit 1
    fi
    if ! validate_notebook "$NOTEBOOK_PATH"; then
        exit 1
    fi
    SELECTED_NOTEBOOK="$NOTEBOOK_PATH"
    if [ $CLEAR -eq 1 ]; then
        clear_notebook "$SELECTED_NOTEBOOK" || exit 1
    else
        echo "Running notebook: $SELECTED_NOTEBOOK"
        run_notebook "$SELECTED_NOTEBOOK" || exit 1
    fi
else
    HAS_FZF=1
    if ! command -v fzf &> /dev/null; then
        HAS_FZF=0
    fi

    if [ $HAS_FZF -eq 1 ]; then
        SELECTED_NOTEBOOK=$(find "$DIR" -name "*.ipynb" | fzf --prompt="Select notebook:")
        if [ ! -f "$SELECTED_NOTEBOOK" ]; then
            echo "No notebook selected. Exiting."
            exit 1
        fi
        if ! validate_notebook "$SELECTED_NOTEBOOK"; then
            exit 1
        fi
        if [ $CLEAR -eq 1 ]; then
            clear_notebook "$SELECTED_NOTEBOOK" || exit 1
        else
            echo "Running notebook: $SELECTED_NOTEBOOK"
            run_notebook "$SELECTED_NOTEBOOK" || exit 1
        fi
    else
        echo "Error: fzf not found. Please install fzf or specify a notebook path as a positional argument."
        exit 1
    fi
fi
