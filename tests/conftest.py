import numpy as np
import pytest

from corrtracers.cosmology import CAMBCosmology
from corrtracers.params import CosmologyParams
from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


@pytest.fixture(scope="session")
def lmax() -> int:
    return 2000


@pytest.fixture(scope="session")
def ells(lmax: int):
    return np.arange(2, lmax)


@pytest.fixture(scope="session")
def npoints() -> int:
    return 1024


@pytest.fixture(scope="session")
def kmin() -> float:
    return 1e-3


@pytest.fixture(scope="session")
def kmax() -> int:
    return 10


@pytest.fixture(scope="session")
def k(kmin: float, kmax: float, npoints: int):
    return np.geomspace(kmin, kmax, npoints)


@pytest.fixture(scope="session")
def zmin() -> float:
    return 1e-3


@pytest.fixture(scope="session")
def zmax() -> float:
    return 2.0


@pytest.fixture(scope="session")
def z(zmin: float, zmax: float, npoints: int):
    return np.linspace(zmin, zmax, npoints)


@pytest.fixture(scope="session")
def cosmology_params() -> CosmologyParams:
    """Default cosmology parameters for testing."""
    return CosmologyParams(
        h=0.7,
        Omega_b=0.05,
        Omega_c=0.25,
        A_s=2e-9,
        n_s=0.96,
    )


@pytest.fixture(scope="session")
def cosmology(
    cosmology_params: CosmologyParams,
    ells: np.ndarray,
    z: np.ndarray,
    k: np.ndarray,
):
    """CAMB cosmology instance for testing, using CosmologyParams."""
    zmin, zmax = z[0], z[-1]
    npoints = z.shape[0]
    lmax = ells[-1]
    kmax = k[-1]

    return CAMBCosmology.from_params(
        cosmology_params,
        zmin=zmin,
        zmax=zmax,
        kmax=kmax,
        lmax=lmax,
        npoints=npoints,
    )


@pytest.fixture(scope="session")
def survey(z: np.ndarray):
    zc = 0.5 * z[-1]
    nz = np.exp(-0.5 * ((z - zc) / 0.1) ** 2)
    return NumberCountsSurvey("TEST", z, nz, sky_area=1000 * (np.pi / 180) ** 2)


@pytest.fixture(scope="session")
def cmb_survey(ells: np.ndarray):
    # Create a dummy CMBLensingSurvey
    noise = 1e-8 * np.ones_like(ells)
    return CMBLensingSurvey("TEST_CMB", ells, noise)
