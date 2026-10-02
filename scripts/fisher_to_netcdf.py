"""Convert one Fisher matrix in ``results.h5`` to a fimx NetCDF Dataset.

``notebooks/euclid_bbh.py`` stores one group per Fisher matrix (``joint``,
``AA``, ``BB``) with ``names``, ``fisher`` and ``fiducials``. ``fimx-plot``
reads a NetCDF Dataset with ``fisher`` and ``fiducials`` on the parameter
coordinates, so this builds that Dataset.

Example
-------
    uv run --active --no-sync python scripts/fisher_to_netcdf.py \
        outputs/euclid_bbh_sweep_v1/baseline/results.h5 baseline.nc --matrix joint
"""

import argparse
from pathlib import Path

import fimx
import h5py
import xarray as xr


def convert(results: Path, matrix: str, output: Path) -> None:
    """Write ``results[matrix]`` as a fimx Dataset to ``output``."""
    with h5py.File(results) as f:
        if matrix not in f:
            raise SystemExit(f"{results} has no Fisher matrix {matrix!r}")
        group = f[matrix]
        if "fiducials" not in group:
            raise SystemExit(
                f"{results}[{matrix!r}] has no fiducials; rerun "
                "notebooks/euclid_bbh.py to regenerate it"
            )
        names = [name.decode() for name in group["names"][:]]
        fisher = fimx.matrix(group["fisher"][:], names)
        fiducials = xr.DataArray(
            group["fiducials"][:], dims="row", coords={"row": names}
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    fimx.dataset(fisher, {"fiducials": fiducials}).to_netcdf(output, engine="h5netcdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="results.h5 from euclid_bbh.py")
    parser.add_argument("output", type=Path, help="NetCDF file to write")
    parser.add_argument("--matrix", default="joint", help="HDF5 group (default: joint)")
    args = parser.parse_args()
    convert(args.results, args.matrix, args.output)


if __name__ == "__main__":
    main()
