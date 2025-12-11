import pytest
import numpy as np
from corrtracers.camb import CAMBQuantities
from corrtracers.cosmology import CAMBCosmology
from corrtracers.surveys import NumberCountsSurvey, CMBLensingSurvey


@pytest.fixture(scope="session")
def cosmology():
    # Setup a lightweight cosmology for testing
    zmin, zmax = 0.01, 2.0
    kmax = 1.0
    lmax = 2000
    npoints = 50

    quantities = CAMBQuantities.from_arguments(
        zmin=zmin,
        zmax=zmax,
        kmax=kmax,
        lmax=lmax,
        npoints=npoints,
        h=0.7,
        Omega_c=0.25,
        Omega_b=0.05,
        n_s=0.96,
        A_s=2e-9,
        Neff=3.046,
        nsparse=20,  # sparse grid for fast computation
    )
    return CAMBCosmology(quantities)


@pytest.fixture(scope="session")
def survey():
    # Create a synthetic NumberCountsSurvey
    z = np.linspace(0.1, 1.0, 100)
    nz = np.exp(-0.5 * ((z - 0.5) / 0.1) ** 2)
    return NumberCountsSurvey("TEST", z, nz, sky_area=1000 * (np.pi / 180) ** 2)


@pytest.fixture(scope="session")
def cmb_survey():
    # Create a dummy CMBLensingSurvey
    ells = np.arange(2, 3000)
    noise = 1e-8 * np.ones_like(ells)
    return CMBLensingSurvey("TEST_CMB", ells, noise)
