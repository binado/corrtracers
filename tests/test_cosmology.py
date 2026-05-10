from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest

from corrtracers.cosmology import TransferFunction

if TYPE_CHECKING:
    from corrtracers.cosmology import CAMBCosmology


def test_transfer_function_shape(cosmology: "CAMBCosmology") -> None:
    k = np.geomspace(1e-4, 1.0, 10)
    z = np.linspace(0.0, 1.0, 5)

    # Test vector k, scalar z
    tf = cosmology.transfer_function(k, z[0], TransferFunction.DENSITY_CONTRAST)
    assert tf.shape == (len(k),)

    # Test scalar k, vector z
    tf = cosmology.transfer_function(k[0], z, TransferFunction.DENSITY_CONTRAST)
    assert tf.shape == (len(z),)

    # Test vector k, vector z (broadcast for grid)
    tf = cosmology.transfer_function(
        k[:, None], z[None, :], TransferFunction.DENSITY_CONTRAST
    )
    assert tf.shape == (len(k), len(z))


def test_transfer_function_broadcasting_error(cosmology: "CAMBCosmology") -> None:
    k = np.geomspace(1e-4, 1.0, 10)
    z = np.linspace(0.0, 1.0, 5)

    # Should raise ValueError because shapes (10,) and (5,) are incompatible
    with pytest.raises(ValueError, match="broadcast"):
        cosmology.transfer_function(k, z, TransferFunction.DENSITY_CONTRAST)


def test_newtonian_cdm_velocity_transfer_function_is_finite(
    cosmology: "CAMBCosmology",
) -> None:
    k = np.geomspace(1e-4, 1.0, 12)
    z = np.linspace(0.01, 1.5, 6)

    tf = cosmology.transfer_function(
        k[:, None],
        z[None, :],
        TransferFunction.NEWTONIAN_CDM_VELOCITY,
    )

    assert tf.shape == (len(k), len(z))
    assert np.all(np.isfinite(tf))
    assert np.max(np.abs(tf)) > 0.0


def test_growth_functions(cosmology: "CAMBCosmology") -> None:
    # Use z within the valid range of the fixture (zmin=0.01)
    z = np.linspace(0.01, 2.0, 10)

    D = cosmology.normalized_growth_factor(z)
    assert D.shape == z.shape
    # D is normalized to 1 at z=0, so at z=0.01 it should be close to 1 but slightly less
    assert np.all(np.isfinite(D))
    assert np.all(D > 0)

    f = cosmology.growth_rate(z)
    assert f.shape == z.shape
    assert np.all(np.isfinite(f))


def test_distances(cosmology: "CAMBCosmology") -> None:
    z = np.linspace(0.0, 2.0, 10)

    chi = cosmology.comoving_radial_distance(z)
    assert chi.shape == z.shape
    assert chi[0] == 0.0  # Distance to z=0 is 0

    dl = cosmology.luminosity_distance(z)
    assert dl.shape == z.shape


def test_matter_power_spectrum(cosmology: "CAMBCosmology") -> None:
    k = np.geomspace(1e-4, 1.0, 10)

    pk_lin = cosmology.matter_power_spectrum(k, z=0.0, nonlinear=False)
    assert pk_lin.shape == k.shape
    assert np.all(pk_lin > 0)

    pk_nonlin = cosmology.matter_power_spectrum(k, z=0.0, nonlinear=True)
    assert pk_nonlin.shape == k.shape


def test_hubble_parameter_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify hubble_parameter wrapper matches pure CAMB (default units)."""
    z = np.array([0.0, 0.1, 0.5, 1.0, 1.5, 2.0])
    wrapper = cosmology.hubble_parameter(z)
    pure_camb = cosmology.results.hubble_parameter(z)
    np.testing.assert_allclose(wrapper, pure_camb)


def test_hubble_parameter_inverse_mpc_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify hubble_parameter wrapper matches pure CAMB (inverse_Mpc units)."""
    z = np.array([0.0, 0.1, 0.5, 1.0, 1.5, 2.0])
    wrapper = cosmology.hubble_parameter(z, units="inverse_Mpc")
    pure_camb = cosmology.results.h_of_z(z)
    np.testing.assert_allclose(wrapper, pure_camb)


def test_comoving_radial_distance_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify comoving_radial_distance wrapper matches pure CAMB."""
    z = np.array([0.0, 0.1, 0.5, 1.0, 1.5, 2.0])
    wrapper = cosmology.comoving_radial_distance(z)
    pure_camb = cosmology.results.comoving_radial_distance(z)
    np.testing.assert_allclose(wrapper, pure_camb)


def test_comoving_radial_distance_scalar_matches_camb(
    cosmology: "CAMBCosmology",
) -> None:
    """Verify comoving_radial_distance wrapper handles scalar input correctly."""
    z_scalar = 0.5
    wrapper = cosmology.comoving_radial_distance(z_scalar)
    pure_camb = cosmology.results.comoving_radial_distance(np.array([z_scalar]))
    # Wrapper should squeeze single element to scalar
    assert wrapper.shape == ()
    np.testing.assert_allclose(wrapper, pure_camb.item())


def test_luminosity_distance_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify luminosity_distance wrapper matches pure CAMB."""
    z = np.array([0.0, 0.1, 0.5, 1.0, 1.5, 2.0])
    wrapper = cosmology.luminosity_distance(z)
    pure_camb = cosmology.results.luminosity_distance(z)
    np.testing.assert_allclose(wrapper, pure_camb)


def test_chi_star_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify chi_star property matches pure CAMB calculation."""
    wrapper = cosmology.chi_star
    pure_camb = cosmology.results.conformal_time(0) - cosmology.results.tau_maxvis
    np.testing.assert_allclose(wrapper, pure_camb)


def test_z_star_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify z_star property matches pure CAMB calculation."""
    wrapper = cosmology.z_star
    pure_camb = cosmology.results.redshift_at_conformal_time(
        cosmology.results.tau_maxvis
    )
    np.testing.assert_allclose(wrapper, pure_camb)


def test_h_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify h property matches CAMB params."""
    wrapper = cosmology.h
    pure_camb = cosmology.results.Params.h
    np.testing.assert_allclose(wrapper, pure_camb)


def test_H0_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify H0 property matches CAMB params."""
    wrapper = cosmology.H0
    pure_camb = cosmology.results.Params.H0
    np.testing.assert_allclose(wrapper, pure_camb)


def test_omega_m_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify omega_m property matches CAMB params."""
    wrapper = cosmology.omega_m
    params = cosmology.results.Params
    h = params.H0 / 100
    pure_camb = (params.ombh2 + params.omch2) / h**2
    np.testing.assert_allclose(wrapper, pure_camb)


def test_normalized_growth_factor_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify normalized_growth_factor matches sigma8-based calculation."""
    z_camb = cosmology.camb_params.Transfer.PK_redshifts[::-1]
    wrapper = cosmology.normalized_growth_factor(z_camb)

    # Compute from CAMB sigma8
    sigma8 = cosmology.results.get_sigmaR(
        8.0, var1="delta_nonu", var2="delta_nonu", hubble_units=False
    )[::-1]
    pure_camb = sigma8 / sigma8[0]

    np.testing.assert_allclose(wrapper, pure_camb)


def test_growth_rate_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify growth_rate matches f*sigma8/sigma8 calculation."""
    # Use redshifts from the CAMB transfer grid
    z_camb = cosmology.camb_params.Transfer.PK_redshifts[::-1]

    wrapper = cosmology.growth_rate(z_camb)

    # Compute from CAMB f*sigma8 and sigma8
    f_sigma8 = cosmology.results.get_fsigma8()[::-1]
    sigma8 = cosmology.results.get_sigmaR(
        8.0, var1="delta_nonu", var2="delta_nonu", hubble_units=False
    )[::-1]
    pure_camb = f_sigma8 / sigma8

    np.testing.assert_allclose(wrapper, pure_camb)


def test_linear_power_spectrum_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify linear matter power spectrum matches CAMB interpolator."""
    k = np.geomspace(1e-3, 1.0, 20)
    z_single = 0.5

    # Test single z, array k
    wrapper = cosmology.matter_power_spectrum(k, z_single, nonlinear=False)

    # Get CAMB interpolator
    pk_interp, _, _ = cosmology.results.get_matter_power_interpolator(
        nonlinear=False,
        extrap_kmax=None,
        hubble_units=False,
        k_hunit=False,
        return_z_k=True,
    )
    pure_camb = pk_interp.P(z_single, k, grid=False)

    np.testing.assert_allclose(wrapper, pure_camb)


def test_nonlinear_power_spectrum_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify nonlinear matter power spectrum matches CAMB interpolator."""
    k = np.geomspace(1e-3, 1.0, 20)
    z_single = 0.5

    # Test single z, array k
    wrapper = cosmology.matter_power_spectrum(k, z_single, nonlinear=True)

    # Get CAMB interpolator
    pk_interp, _, _ = cosmology.results.get_matter_power_interpolator(
        nonlinear=True,
        extrap_kmax=None,
        hubble_units=False,
        k_hunit=False,
        return_z_k=True,
    )
    pure_camb = pk_interp.P(z_single, k, grid=False)

    np.testing.assert_allclose(wrapper, pure_camb)


def test_primordial_power_spectrum_matches_camb(cosmology: "CAMBCosmology") -> None:
    """Verify primordial power spectrum matches CAMB params."""
    k = np.geomspace(1e-4, 1.0, 20)

    wrapper = cosmology.primordial_power_spectrum(k)
    pure_camb = cosmology.camb_params.scalar_power(k)

    np.testing.assert_allclose(wrapper, pure_camb)


@pytest.mark.parametrize("transfer_type", TransferFunction)
def test_separable_transfer_functions(
    cosmology: "CAMBCosmology",
    k: npt.NDArray,
    z: npt.NDArray,
    transfer_type: TransferFunction,
) -> None:
    """
    Test that separable transfer function approximation is accurate.

    The separable approximation :math:`T(k,z) \\approx T_k(k) x T_z(z)` is not exact due to:
    1. Interpolation artifacts when evaluating factors separately
    2. Inherent k-z coupling in the transfer functions

    We accept relative errors up to ~1e-4, which is sufficient for most
    cosmological applications while providing significant computational speedup.
    """
    tk = cosmology.get_transfer_k(k, transfer_type)
    tz = cosmology.get_transfer_z(z, transfer_type)
    tkz = cosmology.transfer_function(k, z, transfer_type)

    # Relaxed tolerance to account for separability approximation
    # Density contrast: ~1e-5, Weyl potential: ~5e-4
    np.testing.assert_allclose(tkz, tk * tz, rtol=1e-3, atol=0)
