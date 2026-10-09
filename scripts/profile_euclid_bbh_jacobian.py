"""Time ``Model.cl`` and its ``jacfwd`` for the Limber and FFTLog paths of euclid_bbh.

Runs the setup cells of ``notebooks/euclid_bbh.py`` (up to the angular power
spectra), then reports compile time, run time and XLA cost analysis for the
forward pass and the Jacobian. Optionally dumps a ``jax.profiler`` trace.

Usage::

    uv run --group notebooks python scripts/profile_euclid_bbh_jacobian.py limber
    uv run --group notebooks python scripts/profile_euclid_bbh_jacobian.py fftlog --trace /tmp/trace
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "euclid_bbh.py"
STOP_AT = "# ## Angular power spectra"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("integrator", choices=["limber", "fftlog"])
    parser.add_argument("--n-repeat", type=int, default=3)
    parser.add_argument("--trace", type=Path, default=None)
    parser.add_argument("--ell-batch-size", type=int, default=None)
    args = parser.parse_args()

    os.environ["EUCLID_BBH_INTEGRATOR"] = args.integrator
    os.environ["EUCLID_BBH_MAKE_PLOTS"] = "false"
    os.environ["EUCLID_BBH_FISHER"] = "false"
    os.environ["EUCLID_BBH_OUTPUT_DIR"] = str(ROOT / "outputs" / "_profile_tmp")
    if args.ell_batch_size is not None:
        os.environ["EUCLID_BBH_ELL_BATCH_SIZE"] = str(args.ell_batch_size)

    source = NOTEBOOK.read_text().split(STOP_AT)[0]
    sys.argv = [str(NOTEBOOK)]
    # pydantic resolves string annotations through sys.modules[__name__].
    module = types.ModuleType("euclid_bbh_profile")
    module.__file__ = str(NOTEBOOK)
    sys.modules[module.__name__] = module
    ns = module.__dict__
    exec(compile(source, str(NOTEBOOK), "exec"), ns)  # noqa: S102

    import jax

    ct = ns["ct"]
    model, reparam, theta = ns["model"], ns["reparam"], ns["theta"]
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(theta))
    print(f"\n=== {args.integrator}: {n_params} parameters, {len(ns['ells'])} ells ===")

    def cl_fn(th):
        return model.cl(reparam(th))

    def report(name: str, fn, *fn_args) -> None:
        jitted = jax.jit(fn)
        t0 = time.perf_counter()
        lowered = jitted.lower(*fn_args)
        t_lower = time.perf_counter() - t0
        t0 = time.perf_counter()
        compiled = lowered.compile()
        t_compile = time.perf_counter() - t0
        cost = compiled.cost_analysis()
        cost = cost[0] if isinstance(cost, list) else cost
        mem = compiled.memory_analysis()
        runs = []
        for _ in range(args.n_repeat):
            t0 = time.perf_counter()
            jax.block_until_ready(compiled(*fn_args))
            runs.append(time.perf_counter() - t0)
        hlo = compiled.as_text()
        print(
            f"[{name}] lower {t_lower:.1f}s compile {t_compile:.1f}s "
            f"run {min(runs):.2f}s (all: {', '.join(f'{r:.2f}' for r in runs)})\n"
            f"    flops {cost.get('flops', float('nan')):.3e}  "
            f"bytes accessed {cost.get('bytes accessed', float('nan')):.3e}  "
            f"temp {mem.temp_size_in_bytes / 1e9:.2f} GB  "
            f"HLO lines {hlo.count(chr(10))}  "
            f"while {hlo.count(' while(')}  sort {hlo.count(' sort(')}  "
            f"gather {hlo.count(' gather(')}  scatter {hlo.count(' scatter(')}  "
            f"fft {hlo.count(' fft(')}"
        )
        (ROOT / "outputs" / f"_profile_{args.integrator}_{name}.hlo.txt").write_text(
            hlo
        )

    report("cl", lambda th: cl_fn(th).signal, theta)

    def jac_fn(th):
        flat_jac = jax.jacfwd(lambda t: cl_fn(t).signal)(th)
        return flat_jac

    report("jacfwd", jac_fn, theta)

    if args.trace is not None:
        jitted = jax.jit(jac_fn)
        jax.block_until_ready(jitted(theta))
        with jax.profiler.trace(str(args.trace)):
            jax.block_until_ready(jitted(theta))
        print(f"trace written to {args.trace}")

    del ct


if __name__ == "__main__":
    main()
