from __future__ import annotations

import numpy as np
from corrtracers.correlations import AngularClIntegrator
from corrtracers.kernel import DensityKernel
from corrtracers.observables import GalaxyClustering
from corrtracers.surveys import NumberCountsSurvey
from numpy.testing import assert_allclose

from corrtracers.cosmology import CAMBCosmology
from corrtracers.params import CosmologyParams


def main() -> None:
    # Compact setup so this runs quickly in a synced uv environment.
    zmin, zmax = 1e-3, 2.0
    npoints = 1024
    lmax = 1000
    kmax = 10.0
    rtol = 1e-5

    ells = np.arange(10, 801)
    k = np.geomspace(1e-4, kmax, npoints)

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

    z_survey = np.linspace(zmin, zmax, npoints)
    nz = np.exp(-0.5 * ((z_survey - 0.8) / 0.2) ** 2)
    survey = NumberCountsSurvey(
        "TEST", z_survey, nz, sky_area=1000.0 * (np.pi / 180.0) ** 2
    )

    from corrtracers.params import Parameter

    density_kernel = DensityKernel.from_survey(
        survey,
        bias=Parameter(
            name="b1", value=1.5, parameter_type="bias", latex_label=r"$b_1$"
        ),
        z=z_survey,
    )
    galaxy = GalaxyClustering(survey, kernels=[density_kernel])

    cl_limber = AngularClIntegrator(
        [galaxy], ells, k, cosmology, integrator="limber"
    ).angular_cl_matrix(include_noise=False)[:, 0, 0]
    cl_fftlog = AngularClIntegrator(
        [galaxy], ells, k, cosmology, integrator="fftlog"
    ).angular_cl_matrix(include_noise=False)[:, 0, 0]

    assert_allclose(cl_fftlog, cl_limber, rtol=rtol, atol=0.0)

    rel_err = np.max(
        np.abs(cl_fftlog - cl_limber) / np.maximum(np.abs(cl_limber), 1e-30)
    )
    print("Limber and FFTLog integrators agree for this setup.")
    print(f"assertion tolerance (rtol): {rtol:.1e}")
    print(f"max relative error: {rel_err:.3e}")


if __name__ == "__main__":
    main()
