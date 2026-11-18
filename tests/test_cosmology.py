"""Native transfers, source planes, fixed tables and differentiation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import FIDUCIAL, K_RANGE, make_cosmology
from cosmograd import EisensteinHu, FlatLCDM

import corrtracers as ct
from corrtracers import physics, transfers
from corrtracers.transfers import density_transfer, linear_fields


def test_density_units_normalization_and_extrapolation():
    cosmology = make_cosmology(FIDUCIAL)
    k = jnp.geomspace(1e-4, 1.0, 20)
    t = density_transfer(cosmology, k, K_RANGE)
    np.testing.assert_allclose(
        2 * jnp.pi**2 / k**3 * cosmology.primordial_power_spectrum(k) * t**2,
        cosmology.linear_matter_power_spectrum(k, 0.0),
        rtol=1e-14,
    )
    lo, hi = 1e-3, 1.0
    low = density_transfer(cosmology, jnp.array([lo / 10, lo]), (lo, hi))
    np.testing.assert_allclose(low[0] / low[1], 0.01, rtol=1e-14)
    slope = jnp.log(
        density_transfer(cosmology, hi, (lo, hi))
        / density_transfer(cosmology, 0.9 * hi, (lo, hi))
    ) / jnp.log(1 / 0.9)
    np.testing.assert_allclose(
        density_transfer(cosmology, 10 * hi, (lo, hi)),
        density_transfer(cosmology, hi, (lo, hi)) * 10**slope,
    )


def test_transfer_signs_units_and_factorization():
    cosmology = make_cosmology(FIDUCIAL)
    bg = cosmology.background
    k = jnp.array([0.01, 0.1])[:, None]
    z = jnp.array([0.0, 0.5, 2.0])[None, :]
    fields = linear_fields(cosmology, k, K_RANGE)
    density = transfers.matter(fields, cosmology) * cosmology.growth_function(z)
    weyl = transfers.weyl(fields, cosmology) * cosmology.growth_function(z) * (1 + z)
    velocity = transfers.velocity(fields, cosmology) * physics.velocity(
        1.0,
        bg.hubble_parameter(z),
        cosmology.growth_rate(z),
        cosmology.growth_function(z),
        z,
    )
    assert np.all(density > 0) and np.all(weyl < 0) and np.all(velocity > 0)
    np.testing.assert_allclose(
        weyl,
        -1.5
        * bg.matter_density_parameter(0.0)
        * bg.hubble_constant**2
        * (1 + z)
        * density
        / k**2,
    )
    np.testing.assert_allclose(
        velocity,
        bg.hubble_parameter(z) * cosmology.growth_rate(z) * density / ((1 + z) * k),
    )
    np.testing.assert_allclose(cosmology.growth_function(0.0), 1.0)
    np.testing.assert_allclose(bg.hubble_constant, 100 * FIDUCIAL["h"] / 299792.458)


def test_png_curvature_normalization_and_previous_expression():
    cosmology = make_cosmology(FIDUCIAL)
    k = jnp.array([0.01, 0.1])
    z = jnp.array([0.5, 1.0])
    sel = jnp.array([0.1, 0.3])
    w = physics.png(sel, 4.0, 2.0)
    np.testing.assert_allclose(w, 0.6 * 4 * 2 * sel)
    np.testing.assert_array_equal(
        transfers.unity(linear_fields(cosmology, k, K_RANGE), cosmology), jnp.ones(2)
    )
    # With consistent T_delta = 2 k^2 T D_md(0)/(5 Omega_m H0^2),
    # the previous density-sourced PNG expression reduces exactly to 3/5.
    shape = jnp.array([0.8, 0.2])
    d_md0 = 0.78
    bg = cosmology.background
    omh2 = bg.matter_density_parameter(0.0) * bg.hubble_constant**2
    td = 0.4 * k**2 * shape * d_md0 / omh2
    d = cosmology.growth_function(z)
    previous = 4 * 2 * sel / (d_md0 * d) * (1.5 * omh2 / (k**2 * shape)) * td * d
    np.testing.assert_allclose(w, previous, rtol=1e-14)


@pytest.mark.parametrize("z_source", [2.0, 1090.0, 1500.0])
def test_cmb_source_plane_and_support(z_source):
    cosmology = make_cosmology(FIDUCIAL)
    tracer = ct.cmb_lensing("cmb", z_source=z_source)
    model = ct.Model(
        [tracer],
        [10],
        make_cosmology,
        ct.Limber(n_chi=64, zmax=z_source),
        FIDUCIAL,
        k_range=K_RANGE,
    )
    distance = float(cosmology.background.comoving_distance(z_source))
    assert model.chi_range[1] == distance
    assert tracer.z_source == z_source
    chi = jnp.array([distance / 2, distance, distance * 1.1])
    np.testing.assert_allclose(
        physics.cmb_efficiency(chi, distance) / chi, jnp.array([1 / distance, 0, 0])
    )
    window = tracer.windows(chi[:2], cosmology, {})["lensing"]
    assert window[0] > 0 and window[1] == 0
    assert jax.tree.map(lambda x: x, tracer).z_source == z_source


def test_table_interpolation_and_derivatives():
    k = jnp.geomspace(1e-4, 10, 20)
    pk = 100 * k**-1.5

    def table(h):
        return ct.Tabulated(make_cosmology({**FIDUCIAL, "h": h}), k, pk)

    t = table(FIDUCIAL["h"])
    query = jnp.geomspace(2e-4, 9, 31)
    np.testing.assert_allclose(
        t.linear_matter_power_spectrum(query, 0), 100 * query**-1.5, rtol=1e-14
    )
    np.testing.assert_allclose(
        t.matter_power_spectrum(query, 1),
        100 * query**-1.5 * t.growth_function(1) ** 2,
        rtol=1e-14,
    )
    assert t.background is t.perturbations.background
    np.testing.assert_allclose(
        jax.jacfwd(lambda h: jnp.log(table(h).linear_matter_power_spectrum(query, 0)))(
            FIDUCIAL["h"]
        ),
        jnp.zeros_like(query),
        atol=1e-14,
    )
    assert (
        jax.grad(lambda h: table(h).linear_matter_power_spectrum(0.1, 1))(FIDUCIAL["h"])
        != 0
    )
    assert (
        jax.grad(lambda h: table(h).background.comoving_distance(1))(FIDUCIAL["h"]) != 0
    )
    np.testing.assert_allclose(
        t.primordial_power_spectrum(query),
        t.perturbations.primordial_power_spectrum(query),
    )


def test_native_factory_passthrough_defaults_slots_and_vmap():
    fid = dict(H0=67.36, omega_m=0.3137721, omega_b=0.0493017, n_s=0.9649, ln10as=3.044)
    calls = []

    def factory(p):
        calls.append(p)
        return EisensteinHu(FlatLCDM(**p))

    z = np.linspace(0.01, 2, 200)
    tracer = ct.galaxy_clustering(
        "g", z, np.exp(-(((z - 0.8) / 0.2) ** 2)), ct.bias.Linear(1.5), png=2.0
    )
    model = ct.Model(
        [tracer],
        [10, 30],
        factory,
        ct.Limber(n_chi=128, n_k=128, zmax=2.5),
        fid,
        k_range=K_RANGE,
    )
    p = model.default_params()
    assert p["cosmo"] == fid and p["cosmo"] is not model.fiducial
    calls.clear()
    model.cl(p)
    assert len(calls) == 1 and calls[0] is p["cosmo"]

    def signal(fnl):
        return model.cl({**p, "fNL": fnl}).signal

    derivative = jax.jit(jax.jacfwd(signal))(0.0)
    assert np.all(np.isfinite(derivative)) and np.any(derivative != 0)
    batch = jax.jit(jax.vmap(signal))(jnp.array([0.0, 5.0]))
    np.testing.assert_allclose(batch[0], signal(0.0))
    slot = model.cl_slots({**p, "fNL": 5.0})
    np.testing.assert_allclose(
        slot.signal.sum(axis=(1, 2)), batch[1, :, 0, 0], rtol=1e-13
    )
