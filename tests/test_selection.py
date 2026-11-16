r"""Selections :math:`dN/d\chi` of tracers with a tabulated distribution."""

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from conftest import FIDUCIAL, make_cosmology
from cosmograd import Perturbations

import corrtracers as ct
from corrtracers.utils.windows import lognormal_bin_probability

TracerFactory = Callable[[Perturbations], ct.Tracer]


@pytest.fixture
def cosmology() -> Callable:
    return make_cosmology


@pytest.fixture
def coarse_chi() -> npt.NDArray:
    r"""Log-spaced :math:`\chi` nodes (Mpc), coarser in z than the tracers' tables."""
    return np.geomspace(10.0, 8000.0, 4096)


@pytest.fixture
def galaxy_bin() -> TracerFactory:
    """Photo-z bin on a z table finer than ``coarse_chi`` (sigma_z = 0.05 z)."""
    z = np.linspace(1e-3, 3.0, 3000)
    nz = np.exp(-0.5 * ((z - 1.0) / 0.5) ** 2) * lognormal_bin_probability(
        z, 0.9, 1.0, 0.05
    )
    return lambda state: ct.NumberCounts(
        z, nz, terms={"density": ct.Density()}, bias=ct.bias.Linear(1.5)
    )


@pytest.fixture
def distance_bin() -> TracerFactory:
    """Log-normal luminosity-distance bin on a geometric d_L table."""
    dl = np.geomspace(100.0, 3.0e4, 4000)

    def factory(state: Perturbations) -> ct.Tracer:
        dl_edges = (1.0 + np.array([0.9, 1.0])) * np.asarray(
            state.background.comoving_distance(jnp.array([0.9, 1.0]))
        )
        ndl = lognormal_bin_probability(dl, *dl_edges, 0.03)
        return ct.DistanceCounts(
            dl, ndl, terms={"density": ct.Density()}, bias=ct.bias.Linear(1.5)
        )

    return factory


@pytest.mark.parametrize("tracer_factory", ["galaxy_bin", "distance_bin"])
def test_selection_quadrature_derivative_on_coarse_grid_vanishes(
    request: pytest.FixtureRequest,
    tracer_factory: str,
    cosmology: Callable,
    coarse_chi: npt.NDArray,
) -> None:
    r""":math:`\partial_h \int (dN/d\chi)\, d\chi = 0` without aliasing between grids.

    The selection stays normalised as :math:`h` moves the bin across the
    :math:`\chi` nodes; with linear interpolation of the table its derivative
    aliases to :math:`\mathcal{O}(0.1)`.
    """
    fiducial = {k: jnp.asarray(v) for k, v in FIDUCIAL.items()}
    tracer = request.getfixturevalue(tracer_factory)(cosmology(fiducial))
    chi = jnp.asarray(coarse_chi)

    def normalisation(h: jax.Array) -> jax.Array:
        state = cosmology({**fiducial, "h": h})
        sel = tracer.selection(
            chi, state.background.redshift_at_comoving_distance(chi), state
        )
        return jnp.trapezoid(sel, chi)

    value, derivative = jax.jvp(normalisation, (fiducial["h"],), (jnp.ones(()),))
    assert float(value) == pytest.approx(1.0, abs=1e-4)
    assert abs(float(derivative)) < 1e-3
