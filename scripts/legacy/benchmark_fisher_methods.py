"""Benchmark trace- and covariance-space Fisher matrix calculations.

Run with:

    uv run python scripts/benchmark_fisher_methods.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence, cast

METHODS_BY_SURFACE = {
    "end_to_end": ("trace", "cl_covariance"),
    "core": ("trace", "cl_covariance"),
    "multitracer": ("specialized",),
}
SURFACES = tuple(METHODS_BY_SURFACE)
Method = Literal["trace", "cl_covariance", "specialized"]
Surface = Literal["end_to_end", "core", "multitracer"]


@dataclass(frozen=True)
class BenchmarkCase:
    n_obs: int
    n_ell: int
    n_params: int
    seed: int


@dataclass(frozen=True)
class BenchmarkResult:
    surface: str
    method: str
    n_obs: int
    n_cls: int
    n_ell: int
    n_params: int
    repeats: int
    median_seconds: float
    min_seconds: float
    peak_rss_mib: float
    time_ratio_vs_trace: float = 1.0


class _FullSkyObservable:
    ell_min = None
    ell_max = None
    f_sky = 1.0


@dataclass(frozen=True)
class _BenchmarkObservable:
    ell_min: float
    ell_max: float
    f_sky: float


def configure_threads(threads: int) -> None:
    """Set thread limits before importing NumPy or Numba."""
    value = str(threads)
    for variable in (
        "NUMBA_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLAS_NUM_THREADS",
    ):
        os.environ[variable] = value


def make_inputs(case: BenchmarkCase):
    """Create deterministic positive-definite C_ells and symmetric derivatives."""
    import numpy as np

    rng = np.random.default_rng(case.seed)
    ells = np.arange(2, case.n_ell + 2, dtype=np.float64)

    factors = rng.normal(size=(case.n_ell, case.n_obs, case.n_obs))
    cl_matrix = np.einsum("eik,ejk->eij", factors, factors, optimize=True)
    cl_matrix += case.n_obs * np.eye(case.n_obs)[None]

    derivatives = rng.normal(size=(case.n_params, case.n_ell, case.n_obs, case.n_obs))
    derivatives = 0.5 * (derivatives + derivatives.swapaxes(-1, -2))
    return cl_matrix, derivatives, ells


def make_callable(case: BenchmarkCase, surface: Surface, method: Method):
    """Prepare a zero-argument Fisher call for one benchmark row."""
    from corrtracers.covariance import cl_matrix_to_vector

    from corrtracers.fisher import (
        compute_fisher_matrix,
        compute_fisher_matrix_cl_covariance,
        fisher_matrix,
        parameter_multitracer_fisher_matrices,
    )

    cl_matrix, derivatives, ells = make_inputs(case)

    if surface == "multitracer":
        if method != "specialized":
            raise ValueError(f"Unknown multitracer method {method!r}.")
        group_a = tuple(range(0, case.n_obs, 2))
        group_b = tuple(range(1, case.n_obs, 2))
        if not group_b:
            raise ValueError(
                "The multitracer benchmark requires at least two observables."
            )
        cut_span = max(ells.size // 4, 1)
        observables = tuple(
            _BenchmarkObservable(
                ell_min=float(ells[i % cut_span]),
                ell_max=float(ells[-1 - (i // 2) % cut_span]),
                f_sky=max(0.2, 0.9 - 0.05 * i),
            )
            for i in range(case.n_obs)
        )

        def run():
            return parameter_multitracer_fisher_matrices(
                cl_matrix,
                derivatives,
                ells,
                group_a,
                group_b,
                cast(Any, observables),
            )

        return run

    if surface == "end_to_end":
        observables: Sequence[Any] = [_FullSkyObservable() for _ in range(case.n_obs)]

        def run():
            return fisher_matrix(
                cl_matrix,
                derivatives,
                ells,
                cast(Any, observables),
                method=cast(Literal["trace", "cl_covariance"], method),
            )

        return run

    if surface == "core":
        if method == "trace":

            def run():
                return compute_fisher_matrix(derivatives, cl_matrix, ells)

            return run

        cl_vector = cl_matrix_to_vector(cl_matrix)
        derivative_vector = cl_matrix_to_vector(derivatives)

        def run():
            return compute_fisher_matrix_cl_covariance(
                cl_vector, derivative_vector, ells
            )

        return run

    raise ValueError(f"Unknown surface {surface!r}.")


def peak_rss_mib() -> float:
    """Return peak resident set size in MiB for the current process."""
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux and other common Unix platforms report KiB.
    divisor = 1024.0**2 if sys.platform == "darwin" else 1024.0
    return peak / divisor


def run_worker(
    case: BenchmarkCase, surface: Surface, method: Method, repeats: int
) -> None:
    """Warm, time, and report one isolated benchmark row."""
    run = make_callable(case, surface, method)
    run()  # Exclude Numba compilation and one-time library initialization.

    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        run()
        samples.append((time.perf_counter_ns() - start) * 1.0e-9)

    result = BenchmarkResult(
        surface=surface,
        method=method,
        n_obs=case.n_obs,
        n_cls=case.n_obs * (case.n_obs + 1) // 2,
        n_ell=case.n_ell,
        n_params=case.n_params,
        repeats=repeats,
        median_seconds=statistics.median(samples),
        min_seconds=min(samples),
        peak_rss_mib=peak_rss_mib(),
    )
    print(json.dumps(asdict(result)))


def validate_case(case: BenchmarkCase) -> None:
    """Check that corresponding methods agree before benchmarking a case."""
    import numpy as np

    for surface in ("end_to_end", "core"):
        trace = make_callable(case, surface, "trace")()
        covariance = make_callable(case, surface, "cl_covariance")()
        np.testing.assert_allclose(covariance, trace, rtol=1.0e-9, atol=1.0e-9)
    make_callable(case, "multitracer", "specialized")()


def run_isolated(
    case: BenchmarkCase,
    surface: str,
    method: str,
    repeats: int,
    threads: int,
) -> BenchmarkResult:
    """Run one benchmark row in an isolated subprocess."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--worker-case",
        json.dumps(asdict(case)),
        "--worker-surface",
        surface,
        "--worker-method",
        method,
        "--repeats",
        str(repeats),
        "--threads",
        str(threads),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Benchmark worker failed for {surface}/{method}:\n{completed.stderr}"
        )
    return BenchmarkResult(**json.loads(completed.stdout))


def add_time_ratios(results: Sequence[BenchmarkResult]) -> list[BenchmarkResult]:
    """Add covariance/trace median-time ratios for each surface and case."""
    trace_times = {
        (result.surface, result.n_obs, result.n_ell, result.n_params): (
            result.median_seconds
        )
        for result in results
        if result.method == "trace"
    }
    with_ratios = []
    for result in results:
        key = (result.surface, result.n_obs, result.n_ell, result.n_params)
        values = asdict(result)
        values["time_ratio_vs_trace"] = (
            result.median_seconds / trace_times[key] if key in trace_times else 1.0
        )
        with_ratios.append(BenchmarkResult(**values))
    return with_ratios


def print_results(results: Sequence[BenchmarkResult]) -> None:
    """Print a compact standard-library benchmark table."""
    headers = (
        "surface",
        "method",
        "n_obs",
        "n_cls",
        "n_ell",
        "n_par",
        "median_s",
        "min_s",
        "peak_MiB",
        "vs_trace",
    )
    rows = [
        (
            result.surface,
            result.method,
            str(result.n_obs),
            str(result.n_cls),
            str(result.n_ell),
            str(result.n_params),
            f"{result.median_seconds:.6f}",
            f"{result.min_seconds:.6f}",
            f"{result.peak_rss_mib:.1f}",
            f"{result.time_ratio_vs_trace:.2f}x",
        )
        for result in results
    ]
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    print("  ".join(header.ljust(width) for header, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))


def write_csv(path: Path, results: Sequence[BenchmarkResult]) -> None:
    """Write benchmark rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-obs", type=int, nargs="+", default=[2, 4, 8, 12])
    parser.add_argument("--n-ell", type=int, default=500)
    parser.add_argument("--n-params", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-case", help=argparse.SUPPRESS)
    parser.add_argument("--worker-surface", choices=SURFACES, help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-method",
        choices=tuple(
            {method for methods in METHODS_BY_SURFACE.values() for method in methods}
        ),
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in ("n_ell", "n_params", "repeats", "threads"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1.")
    if any(n_obs < 2 for n_obs in args.n_obs):
        raise ValueError("--n-obs values must be at least 2.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    configure_threads(args.threads)

    if args.worker:
        if not args.worker_case or not args.worker_surface or not args.worker_method:
            raise ValueError("Worker invocation is missing required arguments.")
        run_worker(
            BenchmarkCase(**json.loads(args.worker_case)),
            cast(Surface, args.worker_surface),
            cast(Method, args.worker_method),
            args.repeats,
        )
        return

    print(
        f"Python {platform.python_version()}, threads={args.threads}, "
        f"repeats={args.repeats}"
    )
    results = []
    for index, n_obs in enumerate(args.n_obs):
        case = BenchmarkCase(
            n_obs=n_obs,
            n_ell=args.n_ell,
            n_params=args.n_params,
            seed=args.seed + index,
        )
        print(f"Validating n_obs={n_obs} ...", flush=True)
        validate_case(case)
        for surface in SURFACES:
            for method in METHODS_BY_SURFACE[surface]:
                results.append(
                    run_isolated(case, surface, method, args.repeats, args.threads)
                )

    results = add_time_ratios(results)
    print()
    print_results(results)
    if args.csv is not None:
        write_csv(args.csv, results)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
