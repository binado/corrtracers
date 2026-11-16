"""Compare v1 (JAX autodiff) and v0 (CAMB finite differences) Fisher forecasts.

A 3x2pt + BBH + f_NL forecast with one shared, analytic survey configuration
(no data files). Both versions run the Limber approximation with density-only
clustering and the same ell ranges, sky fractions and noise. The parameters are
``b_g.i, b_bbh.i, h, Omega_b, Omega_c, ln(1e9 A_s), n_s, f_NL`` with
``Omega_x`` held fixed while ``h`` varies (v0's basis).

Run v1 in the project environment and v0 from the ``v0-final`` tag in a
separate environment, then compare::

    uv run python scripts/compare_v0_v1_fisher.py v1 --out /tmp/fisher_v1.npz
    uv run --no-project --python 3.13 \\
        --with "corrtracers @ git+file://$PWD@v0-final" \\
        python scripts/compare_v0_v1_fisher.py v0 --out /tmp/fisher_v0.npz
    uv run python scripts/compare_v0_v1_fisher.py compare /tmp/fisher_v0.npz /tmp/fisher_v1.npz

Expected differences (v1 follows the standard conventions, see CHANGELOG):

* **PNG**: v0 uses a Weyl-potential proxy for the scale-dependent bias; v1 uses
  the curvature window ``(3/5) f_NL bphi selection``. The f_NL row and
  its degeneracies can therefore differ.
* **Magnification and RSD** are not included here; in the full analysis v1 uses
  the CCL/CAMB conventions (``-(5s-2) ℓ(ℓ+1)`` magnification, ``f(z)`` in the
  RSD velocity transfer), which v0 did not.
* Linear P(k): v0 takes it from CAMB, v1 from Eisenstein-Hu here (swap in
  native cosmograd ``CosmoPower`` for supported low-redshift windows).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.special import erf

# -- shared configuration ---------------------------------------------------
H, N_S, A_S = 0.7, 0.96, 2.145e-9
OMEGA_C_H2, OMEGA_B_H2, N_EFF = 0.11662, 0.02352, 3.046
ELLS = np.arange(2, 501)
F_SKY_LSST, SHAPE_NOISE = 0.3466, 0.26
ARCMIN2_TO_SR = (np.pi / 180 / 60) ** 2
Z = np.linspace(1e-3, 4.0, 1024)

CANONICAL = (
    *(f"b_g.{i}" for i in range(3)),
    *(f"b_bbh.{i}" for i in range(3)),
    "h",
    "Omega_b",
    "Omega_c",
    "ln1e9As",
    "n_s",
    "fNL",
)


@dataclass(frozen=True)
class BinSpec:
    """One tomographic bin: selected ``dN/dz`` (sources per sr), bias, ell range."""

    dn_dz: npt.NDArray  # sources per steradian per unit redshift on ``Z``
    bias: float
    ell_range: tuple[int, int]

    @property
    def n_bar(self) -> float:
        return float(np.trapezoid(self.dn_dz, Z))


def _erf_bin(z: npt.NDArray, lo: float, hi: float, sigma: npt.NDArray) -> npt.NDArray:
    s = np.sqrt(2.0) * sigma
    return 0.5 * (erf((hi - z) / s) - erf((lo - z) / s))


def _lsst_nz(z0: float, alpha: float) -> npt.NDArray:
    pdf = Z**2 * np.exp(-((Z / z0) ** alpha))
    return pdf / np.trapezoid(pdf, Z)


def build_bins() -> dict[str, list[BinSpec]]:
    sigma = 0.05 * (1.0 + Z)
    lens, n_lens = [], 3.0 * 1.0 / ARCMIN2_TO_SR  # 3 arcmin^-2 per bin
    for (lo, hi), b in zip([(0.2, 0.4), (0.4, 0.6), (0.6, 0.8)], [1.09, 1.15, 1.21]):
        nz = _lsst_nz(0.26, 0.9) * n_lens * _erf_bin(Z, lo, hi, sigma)
        lens.append(BinSpec(nz, b, (50, 300)))
    src = []
    for lo, hi in [(0.3, 0.6), (0.6, 1.0), (1.0, 2.0)]:
        nz = _lsst_nz(0.11, 0.68) * (5.4 / ARCMIN2_TO_SR) * _erf_bin(Z, lo, hi, sigma)
        src.append(BinSpec(nz, 1.0, (50, 500)))
    bbh = []
    sbbh = 0.03 * (1.0 + Z)
    for (lo, hi), b in zip([(0.05, 0.25), (0.25, 0.45), (0.45, 0.7)], [1.3, 1.45, 1.6]):
        pdf = Z**2 * np.exp(-Z / 0.5)
        nz = (
            pdf
            / np.trapezoid(pdf, Z)
            * (1e-4 / ARCMIN2_TO_SR)
            * _erf_bin(Z, lo, hi, sbbh)
        )
        bbh.append(BinSpec(nz, b, (2, 60)))
    return {"g": lens, "wl": src, "bbh": bbh}


# -- v1 ---------------------------------------------------------------------
def run_v1(out: Path) -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    import corrtracers as ct

    bins = build_bins()
    tracers = {
        "g": [
            ct.NumberCounts(
                Z,
                s.dn_dz,
                {
                    "density": ct.Density(),
                    "png": ct.PNG(bphi=float(ct.bias.universal_bphi(s.bias))),
                },
                ct.bias.Linear(s.bias),
                noise=ct.noise.Shot(s.n_bar),
            )
            for s in bins["g"]
        ],
        "wl": [
            ct.WeakLensing(
                Z,
                s.dn_dz,
                noise=ct.noise.Shape(SHAPE_NOISE, s.n_bar),
            )
            for s in bins["wl"]
        ],
        "bbh": [
            ct.NumberCounts(
                Z,
                s.dn_dz,
                {
                    "density": ct.Density(),
                    "png": ct.PNG(bphi=float(ct.bias.universal_bphi(s.bias))),
                },
                ct.bias.Linear(s.bias),
                noise=ct.noise.Shot(s.n_bar),
            )
            for s in bins["bbh"]
        ],
    }
    fid = {
        "omega_b": OMEGA_B_H2,
        "omega_cdm": OMEGA_C_H2,
        "h": H,
        "n_s": N_S,
        "ln10As": float(np.log(1e10 * A_S)),
    }
    from cosmograd import EisensteinHu, FlatLCDM

    def cosmology(p):
        return EisensteinHu(
            FlatLCDM(
                H0=100 * p["h"],
                omega_m=(p["omega_b"] + p["omega_cdm"]) / p["h"] ** 2,
                omega_b=p["omega_b"] / p["h"] ** 2,
                n_s=p["n_s"],
                ln10as=p["ln10As"],
                n_eff=N_EFF,
            )
        )

    model = ct.Model(
        tracers,
        ELLS,
        cosmology,
        ct.Limber(n_k=1024),
        fiducial=fid,
        k_range=(1e-5, 1e3),
    )

    theta = {
        "b_g": jnp.array([s.bias for s in bins["g"]]),
        "b_bbh": jnp.array([s.bias for s in bins["bbh"]]),
        "h": jnp.asarray(H),
        "Omega_b": jnp.asarray(OMEGA_B_H2 / H**2),
        "Omega_c": jnp.asarray(OMEGA_C_H2 / H**2),
        "ln1e9As": jnp.asarray(np.log(1e9 * A_S)),
        "n_s": jnp.asarray(N_S),
        "fNL": jnp.asarray(0.0),
    }

    def reparam(th):
        p = model.default_params()
        h = th["h"]
        p["cosmo"] = {
            "omega_b": th["Omega_b"] * h**2,
            "omega_cdm": th["Omega_c"] * h**2,
            "h": h,
            "n_s": th["n_s"],
            "ln10As": th["ln1e9As"] + np.log(10.0),
        }
        p["fNL"] = th["fNL"]
        # This comparison enforces universality through explicit composition.
        for population in ("g", "bbh"):
            for entry, b in zip(p["tracers"][population], th[f"b_{population}"]):
                entry["b"] = b
                entry["terms"]["png"]["bphi"] = ct.bias.universal_bphi(b)
        return p

    ranges = {g: bins[g][0].ell_range for g in bins}
    cov = ct.GaussianCovariance(
        f_sky={"g": F_SKY_LSST, "wl": F_SKY_LSST, "bbh": 1.0}, ell_ranges=ranges
    )
    result = ct.fisher(lambda th: model.cl(reparam(th)), theta, cov)
    names = ct.path_names(theta)
    order = [names.index(n) for n in CANONICAL]
    matrix = np.asarray(result)[np.ix_(order, order)]
    np.savez(out, matrix=matrix, names=np.array(CANONICAL))
    print(f"wrote {out}")


# -- v0 ---------------------------------------------------------------------
def run_v0(out: Path) -> None:
    from corrtracers.correlations import AngularClIntegrator
    from corrtracers.cosmology import CAMBCosmology
    from corrtracers.derivatives import angular_cl_derivatives
    from corrtracers.integrator import LimberSourceTermIntegrator
    from corrtracers.kernel import DensityKernel, DensityPNGKernel, WeakLensingKernel
    from corrtracers.observables import (
        BinaryBlackHoleClustering,
        GalaxyClustering,
        WeakLensing,
    )
    from corrtracers.surveys import NumberCountsSurvey

    from corrtracers.fisher import FisherResult
    from corrtracers.params import CosmologyParams, Parameter

    bins = build_bins()
    cp = CosmologyParams.from_dict(
        dict(
            h=H,
            n_s=N_S,
            A_s=A_S,
            Omega_c_h2=OMEGA_C_H2,
            Omega_b_h2=OMEGA_B_H2,
            Omega_k=0.0,
            m_nu=0.0,
            N_eff=N_EFF,
        )
    )
    for p in (cp.h, cp.Omega_b, cp.Omega_c, cp.A_s, cp.n_s):
        p.is_active = True
    log_as = Parameter(
        name="logA_s",
        value=float(np.log(1e9 * A_S)),
        parameter_type="cosmology",
        latex_label="\\log(10^9 A_s)",
        is_active=True,
        bounds=(
            float(np.log(1e9 * cp.A_s.bounds[0])),
            float(np.log(1e9 * cp.A_s.bounds[1])),
        ),
    )
    f_nl = Parameter(
        name="f_NL",
        value=0.0,
        parameter_type="fnl",
        latex_label="f_{NL}",
        is_active=True,
        finite_differencing_step=1e-3,
        finite_differencing_is_relative=False,
    )

    def make_cosmo(params: CosmologyParams) -> CAMBCosmology:
        return CAMBCosmology.from_params(
            params,
            zmin=1e-3,
            zmax=4.0,
            kmax=10.0,
            lmax=int(ELLS[-1]),
            npoints=1024,
            matter_power_spectrum="linear",
        )

    cosmology = make_cosmo(cp)
    sky = {"g": 4 * np.pi * F_SKY_LSST, "wl": 4 * np.pi * F_SKY_LSST, "bbh": 4 * np.pi}

    def survey(name: str, s: BinSpec, group: str) -> NumberCountsSurvey:
        # v0 takes total counts per unit redshift and divides by the sky area.
        return NumberCountsSurvey(name, Z, s.dn_dz * sky[group], sky[group])

    b_g = [
        Parameter(
            name=f"b_g_{i}",
            value=s.bias,
            parameter_type="bias",
            latex_label=f"b_g{i}",
            is_active=True,
        )
        for i, s in enumerate(bins["g"])
    ]
    b_bbh = [
        Parameter(
            name=f"b_bbh_{i}",
            value=s.bias,
            parameter_type="bias",
            latex_label=f"b_bbh{i}",
            is_active=True,
        )
        for i, s in enumerate(bins["bbh"])
    ]
    obs = []
    for i, s in enumerate(bins["wl"]):
        obs.append(
            WeakLensing(
                survey(f"wl{i}", s, "wl"),
                kernels=[WeakLensingKernel(Z, s.dn_dz)],
                shape_noise=SHAPE_NOISE,
                ell_min=s.ell_range[0],
                ell_max=s.ell_range[1],
            )
        )
    for i, s in enumerate(bins["g"]):
        dk = DensityKernel(Z, s.dn_dz, b_g[i])
        obs.append(
            GalaxyClustering(
                survey(f"g{i}", s, "g"),
                kernels=[dk, DensityPNGKernel.from_density_kernel(dk, f_nl, p=1.0)],
                ell_min=s.ell_range[0],
                ell_max=s.ell_range[1],
            )
        )
    for i, s in enumerate(bins["bbh"]):
        dk = DensityKernel(Z, s.dn_dz, b_bbh[i])
        obs.append(
            BinaryBlackHoleClustering(
                survey(f"bbh{i}", s, "bbh"),
                [dk, DensityPNGKernel.from_density_kernel(dk, f_nl, p=1.0)],
                ell_min=s.ell_range[0],
                ell_max=s.ell_range[1],
            )
        )

    k = np.geomspace(1e-4, 10.0, 1024)
    integrator = AngularClIntegrator(
        observables=obs,
        cosmology=cosmology,
        ells=ELLS,
        k=k,
        integrator=LimberSourceTermIntegrator(),
    )
    cl = integrator.angular_cl_matrix(include_noise=True)

    from contextlib import contextmanager

    @contextmanager
    def with_cosmology(name, value):
        if name == "logA_s":
            param = cp.A_s
            with param.with_value(float(np.clip(np.exp(value) / 1e9, *param.bounds))):
                yield make_cosmo(cp)
            return
        param = getattr(cp, name)
        with param.with_value(float(np.clip(value, *param.bounds))):
            yield make_cosmo(cp)

    params = [*b_g, *b_bbh, cp.h, cp.Omega_b, cp.Omega_c, log_as, cp.n_s, f_nl]
    _, derivs = angular_cl_derivatives(
        parameters=params,
        integrator=integrator,
        delta=1e-3,
        relative=True,
        include_noise=True,
        cosmology_context=with_cosmology,
    )
    fisher = FisherResult.from_derivatives(derivs, cl, params, ELLS, obs)
    np.savez(out, matrix=fisher.matrix, names=np.array(CANONICAL))
    print(f"wrote {out}")


# -- compare ----------------------------------------------------------------
def compare(path_v0: Path, path_v1: Path) -> None:
    f0, f1 = (np.load(p) for p in (path_v0, path_v1))
    names = [str(n) for n in f0["names"]]
    rows = {}
    for label, f in (("v0", f0), ("v1", f1)):
        cov = np.linalg.inv(f["matrix"])
        rows[label] = (np.sqrt(np.diag(cov)), 1.0 / np.sqrt(np.diag(f["matrix"])))
    print(
        f"{'param':10s} {'σ marg v0':>12s} {'σ marg v1':>12s} {'v1/v0':>8s}   {'σ cond v0':>12s} {'σ cond v1':>12s} {'v1/v0':>8s}"
    )
    for i, n in enumerate(names):
        a0, a1 = rows["v0"][0][i], rows["v1"][0][i]
        c0, c1 = rows["v0"][1][i], rows["v1"][1][i]
        print(
            f"{n:10s} {a0:12.4g} {a1:12.4g} {a1 / a0:8.3f}   {c0:12.4g} {c1:12.4g} {c1 / c0:8.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("v0", "v1"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("v0", type=Path)
    p.add_argument("v1", type=Path)
    args = parser.parse_args()
    if args.cmd == "v1":
        run_v1(args.out)
    elif args.cmd == "v0":
        run_v0(args.out)
    else:
        compare(args.v0, args.v1)


if __name__ == "__main__":
    main()
