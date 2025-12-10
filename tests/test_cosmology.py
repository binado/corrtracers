import numpy as np
import pytest
from corrtracers.cosmology import TransferFunction

def test_transfer_function_shape(cosmology):
    k = np.geomspace(1e-4, 1.0, 10)
    z = np.linspace(0.0, 1.0, 5)
    
    # Test vector k, scalar z
    tf = cosmology.transfer_function(k, z[0], TransferFunction.DENSITY_CONTRAST)
    assert tf.shape == (len(k),)
    
    # Test scalar k, vector z
    tf = cosmology.transfer_function(k[0], z, TransferFunction.DENSITY_CONTRAST)
    assert tf.shape == (len(z),)
    
    # Test vector k, vector z (broadcast for grid)
    tf = cosmology.transfer_function(k[:, None], z[None, :], TransferFunction.DENSITY_CONTRAST)
    assert tf.shape == (len(k), len(z))

def test_transfer_function_broadcasting_error(cosmology):
    k = np.geomspace(1e-4, 1.0, 10)
    z = np.linspace(0.0, 1.0, 5)
    
    # Should raise ValueError because shapes (10,) and (5,) are incompatible
    with pytest.raises(ValueError, match="broadcast"):
        cosmology.transfer_function(k, z, TransferFunction.DENSITY_CONTRAST)

def test_growth_functions(cosmology):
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

def test_distances(cosmology):
    z = np.linspace(0.0, 2.0, 10)
    
    chi = cosmology.comoving_radial_distance(z)
    assert chi.shape == z.shape
    assert chi[0] == 0.0 # Distance to z=0 is 0
    
    dl = cosmology.luminosity_distance(z)
    assert dl.shape == z.shape

def test_matter_power_spectrum(cosmology):
    k = np.geomspace(1e-4, 1.0, 10)
    
    pk_lin = cosmology.matter_power_spectrum(k, z=0.0, nonlinear=False)
    assert pk_lin.shape == k.shape
    assert np.all(pk_lin > 0)
    
    pk_nonlin = cosmology.matter_power_spectrum(k, z=0.0, nonlinear=True)
    assert pk_nonlin.shape == k.shape
