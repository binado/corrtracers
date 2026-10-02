#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from corrtracers.correlations import AngularClIntegrator
from corrtracers.integrator import LimberSourceTermIntegrator
from corrtracers.observables import WeakLensing
from corrtracers.surveys import NumberCountsSurvey

from corrtracers.cosmology import CAMBCosmology
from corrtracers.params import CosmologyParams


def gaussian_dndz(
    z: npt.NDArray, z0: float, sigma_z: float, total_number: float
) -> npt.NDArray:
    """Return an unnormalized dN/dz with Gaussian shape and chosen total number."""
    profile = np.exp(-0.5 * ((z - z0) / sigma_z) ** 2)
    norm = float(np.trapezoid(profile, z))
    if norm <= 0:
        raise ValueError(
            "Gaussian normalization is non-positive; check z-grid and sigma_z."
        )
    dist = profile / norm
    dist = np.clip(dist, a_min=norm * 1e-6, a_max=None)
    return dist * total_number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot weak-lensing diagnostics: window function, Limber integrand, "
            "Limber kernel source term, and auto C_ell."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/weak_lensing_diagnostics_limber.png"),
    )
    parser.add_argument("--z-min", type=float, default=1e-3)
    parser.add_argument("--z-max", type=float, default=3.0)
    parser.add_argument("--n-z", type=int, default=1024)
    parser.add_argument(
        "--z0", type=float, default=1.5, help="Gaussian source mean redshift."
    )
    parser.add_argument(
        "--sigma-z", type=float, default=0.2, help="Gaussian source width."
    )
    parser.add_argument("--ell-min", type=int, default=10)
    parser.add_argument("--ell-max", type=int, default=2000)
    parser.add_argument("--probe-ells", type=int, nargs="+", default=[20, 100, 500])
    parser.add_argument("--k-min", type=float, default=1e-3)
    parser.add_argument("--k-max", type=float, default=10.0)
    parser.add_argument("--n-k", type=int, default=512)
    parser.add_argument("--sky-area-deg2", type=float, default=15000.0)
    parser.add_argument("--n-eff-arcmin2", type=float, default=30.0)
    parser.add_argument("--shape-noise", type=float, default=0.26)
    parser.add_argument(
        "--show", action="store_true", help="Display plot interactively."
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.ell_min < 2:
        raise ValueError("ell-min must be >= 2.")
    if args.ell_max <= args.ell_min:
        raise ValueError("ell-max must be greater than ell-min.")
    if args.k_min <= 0 or args.k_max <= args.k_min:
        raise ValueError("Require 0 < k-min < k-max.")

    ells = np.arange(args.ell_min, args.ell_max + 1)
    k = np.geomspace(args.k_min, args.k_max, args.n_k)
    z = np.linspace(args.z_min, args.z_max, args.n_z)

    # Build a realistic dN/dz normalization from effective number density.
    total_number = args.n_eff_arcmin2 * 3600.0 * args.sky_area_deg2
    dndz = gaussian_dndz(z, args.z0, args.sigma_z, total_number)
    sky_area_sr = args.sky_area_deg2 * (np.pi / 180.0) ** 2
    survey = NumberCountsSurvey(
        name="GAUSSIAN_WL",
        z=z,
        nz=dndz,
        sky_area=sky_area_sr,
    )

    cosmo_params = CosmologyParams.from_values(
        h=0.7,
        Omega_b=0.05,
        Omega_c=0.25,
        A_s=2e-9,
        n_s=0.96,
    )
    cosmology = CAMBCosmology.from_params(
        cosmo_params,
        zmin=float(z[0]),
        zmax=float(z[-1]),
        kmax=float(k[-1]),
        lmax=int(ells[-1]),
        npoints=int(z.size),
    )

    weak_lensing = WeakLensing(survey, shape_noise=args.shape_noise)
    wl_kernel = weak_lensing.weak_lensing_kernel

    chi = cosmology.comoving_radial_distance(z)
    window = wl_kernel.window_function(cosmology, chi)

    probe_ells = np.array(sorted(set(args.probe_ells)), dtype=int)
    if np.any(probe_ells < ells[0]) or np.any(probe_ells > ells[-1]):
        raise ValueError(
            f"All probe ell values must be in [{ells[0]}, {ells[-1]}]. "
            f"Got: {probe_ells.tolist()}"
        )

    limber_kernel = LimberSourceTermIntegrator()(
        [wl_kernel],
        cosmology=cosmology,
        ells=probe_ells,
        k=k,
    )[:, 0, :]

    integrator = AngularClIntegrator(
        observables=[weak_lensing],
        cosmology=cosmology,
        ells=ells,
        k=k,
        integrator="limber",
    )
    cl_signal = integrator.angular_cl_matrix(include_noise=False)[:, 0, 0]
    cl_total = integrator.angular_cl_matrix(include_noise=True)[:, 0, 0]
    cl_noise = weak_lensing.noise_spectrum(ells, cosmology)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes.ravel()

    positive_window = window > 0.0
    print(
        f"Window function has {np.sum(positive_window)} positive values out of {window.size} total."
    )
    ax[0].plot(
        z[positive_window],
        chi[positive_window] * window[positive_window],
        color="black",
        lw=2.0,
        label=r"$W^\mathrm{WL}(\chi(z))$",
    )
    # ax[0].set_yscale("log")
    ax[0].set_xlabel("z")
    ax[0].set_ylabel(r"$W(\chi)$")
    ax[0].set_title("Weak-Lensing Window Function")
    ax[0].grid(alpha=0.3)
    ax[0].legend()

    for i, ell in enumerate(probe_ells):
        ax[1].plot(
            z,
            chi * window * wl_kernel.ell_prefactor(np.asarray([ell]))[0],
            lw=1.8,
            label=rf"$\ell={ell}$",
        )
    ax[1].set_yscale("log")
    ax[1].set_xlabel("z")
    ax[1].set_ylabel(r"$\chi W(\chi)\,p_\ell$")
    ax[1].set_title("Window x ell prefactor")
    ax[1].grid(alpha=0.3)
    ax[1].legend()

    for i, ell in enumerate(probe_ells):
        ax[2].plot(k, limber_kernel[i], lw=1.8, label=rf"$\ell={ell}$")
    ax[2].set_xscale("log")
    # ax[2].set_yscale("log")
    ax[2].set_xlabel(r"$k\ [{\rm Mpc}^{-1}]$")
    ax[2].set_ylabel(r"$\Delta_\ell^{\rm Limber}(k)$")
    ax[2].set_title("Kernel Source Term (Limber)")
    ax[2].grid(alpha=0.3)
    ax[2].legend()

    ax[3].plot(
        ells,
        cl_signal,
        color="black",
        lw=2.0,
        label=r"$C_\ell^{\gamma\gamma}$ (signal)",
    )
    ax[3].plot(
        ells,
        cl_total,
        color="C0",
        ls="--",
        lw=1.7,
        label=r"$C_\ell^{\gamma\gamma}+N_\ell$",
    )
    ax[3].plot(ells, cl_noise, color="C3", ls=":", lw=1.7, label=r"$N_\ell$")
    ax[3].set_xscale("log")
    ax[3].set_yscale("log")
    ax[3].set_xlabel(r"$\ell$")
    ax[3].set_ylabel(r"$C_\ell$")
    ax[3].set_title("Weak-Lensing Auto Spectrum (Limber)")
    ax[3].grid(alpha=0.3)
    ax[3].legend()

    fig.suptitle(
        "Weak-Lensing Diagnostics with Gaussian Source Distribution", fontsize=13
    )
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"Saved diagnostic plot to {args.output}")

    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
