import matplotlib.pyplot as plt
import numpy as np

from corrtracers.correlations import (
    compute_angular_cl,
    compute_angular_cl_limber,
)
from corrtracers.cosmology import CAMBCosmology
from corrtracers.observables import CMBLensing
from corrtracers.params import CosmologyParams
from corrtracers.surveys import CMBLensingSurvey


def main():
    lmax = 2000
    npoints = 1024
    kmin = 1e-4
    kmax = 100
    zmin = 1e-3
    zmax = 2.0

    ells = np.arange(2, lmax + 1)
    k = np.geomspace(kmin, kmax, npoints)

    cosmology_params = CosmologyParams.from_values(
        h=0.7,
        Omega_b=0.05,
        Omega_c=0.25,
        A_s=2e-9,
        n_s=0.96,
    )

    cosmology = CAMBCosmology.from_params(
        cosmology_params,
        zmin=zmin,
        zmax=zmax,
        kmax=kmax,
        lmax=lmax,
        npoints=npoints,
    )

    cmb_survey = CMBLensingSurvey.from_noise_file("PLANCK")
    cmb_lensing_obs = CMBLensing(cosmology, cmb_survey)
    cmb_lensing_obs.compute_kernel(ells, k)
    cl_fftlog = compute_angular_cl(cmb_lensing_obs, cmb_lensing_obs, ells, k)
    cl_limber = compute_angular_cl_limber(
        cmb_lensing_obs,
        cmb_lensing_obs,
        cmb_lensing_obs.cosmology,
        ells,
        cmb_lensing_obs.cmb_lensing_kernel.z,
    )

    lmin = ells[0]
    cl_camb = 0.5 * np.pi * cosmology.results.get_lens_potential_cls(lmax)[lmin:, 0]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(ells, cl_fftlog, label="FFTLog", alpha=0.8, c="k")
    ax.loglog(ells, cl_limber, label="Limber", alpha=0.8, linestyle="--", c="k")
    ax.loglog(ells, cl_camb, label="CAMB", alpha=0.8, linestyle=":", c="k")
    ax.set_xlabel(r"$\ell$", fontsize=14)
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa}$", fontsize=14)
    ax.set_title("CMB Lensing Angular Power Spectra Comparison", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("compare_lensing_cls.png", dpi=300)
    print("Plot saved to compare_lensing_cls.png")


if __name__ == "__main__":
    main()
