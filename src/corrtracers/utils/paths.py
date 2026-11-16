"""Path conventions shared by project notebooks."""

from pathlib import Path


def get_project_root(notebook_file: str | Path | None = None) -> Path:
    """Return the root for a notebook in the project root or ``notebooks/``.

    Parameters
    ----------
    notebook_file
        Pass ``globals().get("__file__")`` from a notebook/script. Without a
        filename, use the kernel's working directory. Both root and
        ``notebooks/`` working directories are supported.

    Returns
    -------
    pathlib.Path
        Absolute project directory. No filesystem markers are required.
    """
    directory = Path(notebook_file).resolve().parent if notebook_file else Path.cwd()
    return directory.parent if directory.name == "notebooks" else directory
