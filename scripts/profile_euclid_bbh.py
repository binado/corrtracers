"""Memory and time of the Euclid x BBH Fisher Jacobian, to size the SLURM jobs.

Builds the model of ``notebooks/euclid_bbh.py`` (its cells up to the C_ell
section, with the default settings) for each ``n_chi`` and ``ell_batch_size``,
and compiles the same ``jacfwd`` that :func:`corrtracers.jacobian` runs:

* at full size, compile only: XLA's ``memory_analysis()`` gives the peak
  temporary buffers without running the forecast;
* at a reduced ``lmax``, compile and run, timing one evaluation; the runtime
  scales linearly with the number of multipoles (``lax.map`` over ell).

Run from the repository root::

    uv run --group notebooks python scripts/profile_euclid_bbh.py
    uv run --group notebooks python scripts/profile_euclid_bbh.py --png --run-lmax 100
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import jax
from jax.flatten_util import ravel_pytree

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "euclid_bbh.py"
# The setup cells end where the notebook starts computing spectra.
SETUP_END = "# %% [markdown]\n# ## Angular power spectra"


def build(overrides: dict[str, Any]) -> types.ModuleType:
    """Run the notebook's setup cells with ``overrides`` of its default settings."""
    source = NOTEBOOK.read_text()
    setup, found, _ = source.partition(SETUP_END)
    if not found:
        raise RuntimeError(f"{NOTEBOOK} has no {SETUP_END!r} cell")
    env = {f"EUCLID_BBH_{key.upper()}": str(value) for key, value in overrides.items()}
    old_env, old_argv = dict(os.environ), sys.argv
    os.environ.update(env)
    sys.argv = [str(NOTEBOOK)]  # no --config: defaults plus the environment
    # A registered module, so pydantic can resolve the notebook's annotations.
    module = types.ModuleType("euclid_bbh")
    module.__file__ = str(NOTEBOOK)
    sys.modules[module.__name__] = module
    try:
        exec(compile(setup, str(NOTEBOOK), "exec"), module.__dict__)
    finally:
        os.environ.clear()
        os.environ.update(old_env)
        sys.argv = old_argv
        del sys.modules[module.__name__]
    return module


def compile_jacobian(nb: types.ModuleType) -> tuple[Any, Any, float]:
    """Compile ``jacfwd`` of the total spectra, as in :func:`corrtracers.jacobian`."""
    flat, unravel = ravel_pytree(nb.theta)

    def total(x: jax.Array) -> jax.Array:
        return nb.model.cl(nb.reparam(unravel(x))).total

    t0 = time.perf_counter()
    compiled = jax.jit(jax.jacfwd(total)).lower(flat).compile()
    return compiled, flat, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n-chi", type=int, nargs="+", default=[1024, 2048])
    parser.add_argument("--ell-batch-size", type=int, nargs="+", default=[8, 32])
    parser.add_argument(
        "--run-lmax", type=int, default=100, help="lmax of the timed run"
    )
    parser.add_argument("--png", action="store_true", help="include PNG terms and fNL")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)

    out = Path(tempfile.mkdtemp(prefix="profile_euclid_bbh_"))
    common = {
        "output_dir": out,
        "make_plots": "false",
        "include_fnl_png": str(args.png).lower(),
    }
    gb = 1024.0**3
    rows = []
    for n_chi, batch in itertools.product(args.n_chi, args.ell_batch_size):
        sizes = {**common, "n_chi": n_chi, "ell_batch_size": batch}
        full = build(sizes)
        compiled, _, compile_full = compile_jacobian(full)
        mem = compiled.memory_analysis()
        n_ell_full = len(full.ells)

        small = build({**sizes, "lmax": args.run_lmax})
        compiled_small, flat, _ = compile_jacobian(small)
        jax.block_until_ready(compiled_small(flat))  # warm-up
        t0 = time.perf_counter()
        jax.block_until_ready(compiled_small(flat))
        per_ell = (time.perf_counter() - t0) / len(small.ells)

        rows.append(
            {
                "n_chi": n_chi,
                "batch": batch,
                "slots": len(full.model.slot_labels),
                "params": flat.size,
                "compile_s": compile_full,
                "temp_GB": mem.temp_size_in_bytes / gb,
                "out_GB": mem.output_size_in_bytes / gb,
                "run_s_est": per_ell * n_ell_full,
            }
        )
        print(rows[-1], flush=True)

    header = f"{'n_chi':>6} {'batch':>6} {'slots':>6} {'params':>7} {'compile [s]':>12} {'temp [GB]':>10} {'output [GB]':>12} {'run [s]':>9}"
    print(
        "\nFull size (ell = %d multipoles); run time extrapolated from lmax = %d\n"
        % (n_ell_full, args.run_lmax)
    )
    print(header)
    for r in rows:
        print(
            f"{r['n_chi']:>6} {r['batch']:>6} {r['slots']:>6} {r['params']:>7} "
            f"{r['compile_s']:>12.1f} {r['temp_GB']:>10.2f} {r['out_GB']:>12.3f} {r['run_s_est']:>9.0f}"
        )


if __name__ == "__main__":
    main()
