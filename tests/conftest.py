"""Shared test configuration (corrtracers requires 64-bit JAX) and synthetic spectra."""

import importlib.util
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

jax.config.update("jax_enable_x64", True)

import corrtracers as ct  # noqa: E402

LABELS = ("g_0", "g_1", "bbh_0")
F_SKY = {"g_*": 0.4, "bbh_*": 1.0}

ClFn = Callable[[dict], ct.Cl]

#: Skip a test when pyccl (``notebooks`` group, not ``dev``) is not installed.
requires_pyccl = pytest.mark.skipif(
    importlib.util.find_spec("pyccl") is None, reason="pyccl not installed"
)


@pytest.fixture
def ells() -> npt.NDArray:
    return np.arange(2, 30)


@pytest.fixture
def theta() -> dict:
    return {"a": jnp.array([1.0, 1.2, 0.8]), "s": jnp.asarray(1.5)}


@pytest.fixture
def cl_fn(ells: npt.NDArray) -> ClFn:
    r"""Synthetic spectra :math:`a_i a_j \rho_{ij} / (\ell + 10)^2` plus constant noise."""
    rho = jnp.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.4], [0.3, 0.4, 1.0]])
    noise = jnp.broadcast_to(jnp.array([1e-3, 2e-3, 5e-3]), (len(ells), len(LABELS)))
    ell = jnp.asarray(ells, dtype=float)
    shape = 1.0 / (ell + 10.0) ** 2

    def fn(theta: dict) -> ct.Cl:
        amp = theta["a"] * jnp.array([1.0, 1.0, theta["s"]])
        signal = shape[:, None, None] * (amp[:, None] * amp[None, :] * rho)
        return ct.Cl(signal=signal, noise=noise, ells=ell, labels=LABELS)

    return fn


# Explicit physical-density coordinates retained for distance derivative tests.
FIDUCIAL = dict(omega_b=0.02237, omega_cdm=0.12, h=0.6736, n_s=0.9649, ln10As=3.044)
K_RANGE = (1e-5, 1e3)


def make_cosmology(p):
    from cosmograd import EisensteinHu, FlatLCDM

    return EisensteinHu(
        FlatLCDM(
            H0=100 * p["h"],
            omega_m=(p["omega_b"] + p["omega_cdm"]) / p["h"] ** 2,
            omega_b=p["omega_b"] / p["h"] ** 2,
            n_s=p["n_s"],
            ln10as=p["ln10As"],
        )
    )
