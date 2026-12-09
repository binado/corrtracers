"""Tests for the Hybrid FFTLog/Limber integrator."""

import numpy as np
import pytest
from conftest import FIDUCIAL, make_cosmology

import ellx

Z = np.linspace(1e-3, 2.0, 400)
ZMAX = 2.5


def _tracers() -> list[ellx.Tracer]:
    nz_a = np.exp(-0.5 * ((Z - 0.5) / 0.12) ** 2)
    nz_b = np.exp(-0.5 * ((Z - 0.9) / 0.15) ** 2)
    return [
        ellx.galaxy_clustering(
            "g0",
            Z,
            nz_a,
            ellx.bias.Linear(1.4),
            png=float(ellx.bias.universal_bphi(1.4)),
            noise=ellx.noise.Shot(1e6),
        ),
        ellx.galaxy_clustering(
            "g1",
            Z,
            nz_b,
            ellx.bias.Linear(1.8),
            rsd=True,
            noise=ellx.noise.Shot(1e6),
        ),
    ]


@pytest.mark.parametrize(
    "ells",
    [
        np.array([2, 5, 19, 20, 25, 40]),
        np.array([25, 5, 40, 2, 20, 19]),
    ],
    ids=["sorted", "unsorted"],
)
def test_hybrid_matches_low_and_high_integrators(ells: np.ndarray) -> None:
    ell_split = 20.0
    low = ellx.FFTLog(n_chi=512, zmax=ZMAX, ell_batch_size=4)
    high = ellx.Limber(n_chi=512, n_k=256, zmax=ZMAX, ell_batch_size=4)
    hybrid = ellx.Hybrid(low=low, high=high, ell_split=ell_split)

    low_mask = ells < ell_split
    m_low = ellx.Model(
        _tracers(), ells[low_mask], make_cosmology, low, fiducial=FIDUCIAL
    )
    m_high = ellx.Model(
        _tracers(), ells[~low_mask], make_cosmology, high, fiducial=FIDUCIAL
    )
    m_hyb = ellx.Model(_tracers(), ells, make_cosmology, hybrid, fiducial=FIDUCIAL)

    p = m_hyb.default_params()
    p["fNL"] = 5.0

    cl_low = np.asarray(m_low.cl(p).signal)
    cl_high = np.asarray(m_high.cl(p).signal)
    cl_hyb = np.asarray(m_hyb.cl(p).signal)
    np.testing.assert_allclose(cl_hyb[low_mask], cl_low, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(cl_hyb[~low_mask], cl_high, rtol=1e-12, atol=1e-15)

    slots_low = np.asarray(m_low.cl_slots(p).signal)
    slots_high = np.asarray(m_high.cl_slots(p).signal)
    slots_hyb = np.asarray(m_hyb.cl_slots(p).signal)
    np.testing.assert_allclose(slots_hyb[low_mask], slots_low, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(slots_hyb[~low_mask], slots_high, rtol=1e-12, atol=1e-15)


def test_hybrid_jacobian_matches_components() -> None:
    ells = np.array([2, 10, 20, 35])
    ell_split = 20.0
    low = ellx.FFTLog(n_chi=512, zmax=ZMAX, ell_batch_size=4)
    high = ellx.Limber(n_chi=512, n_k=256, zmax=ZMAX, ell_batch_size=4)
    hybrid = ellx.Hybrid(low=low, high=high, ell_split=ell_split)

    m_low = ellx.Model(
        _tracers(), ells[ells < ell_split], make_cosmology, low, fiducial=FIDUCIAL
    )
    m_high = ellx.Model(
        _tracers(), ells[ells >= ell_split], make_cosmology, high, fiducial=FIDUCIAL
    )
    m_hyb = ellx.Model(_tracers(), ells, make_cosmology, hybrid, fiducial=FIDUCIAL)

    theta = {"h": FIDUCIAL["h"], "fNL": 1.0}

    def run(m: ellx.Model, th: dict) -> ellx.Cl:
        p = m.default_params()
        p["cosmo"] = {**p["cosmo"], "h": th["h"]}
        p["fNL"] = th["fNL"]
        return m.cl(p)

    j_low = ellx.jacobian(lambda th: run(m_low, th), theta)
    j_high = ellx.jacobian(lambda th: run(m_high, th), theta)
    j_hyb = ellx.jacobian(lambda th: run(m_hyb, th), theta)

    np.testing.assert_allclose(
        np.asarray(j_hyb.total),
        np.concatenate([np.asarray(j_low.total), np.asarray(j_high.total)], axis=0),
        rtol=1e-12,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        np.asarray(j_hyb.derivatives),
        np.concatenate(
            [np.asarray(j_low.derivatives), np.asarray(j_high.derivatives)], axis=0
        ),
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("ells", [np.array([2, 5, 10]), np.array([20, 30, 40])])
def test_hybrid_single_side_delegation(ells: np.ndarray) -> None:
    ell_split = 20.0
    low = ellx.FFTLog(n_chi=512, zmax=ZMAX, ell_batch_size=4)
    high = ellx.Limber(n_chi=512, n_k=256, zmax=ZMAX, ell_batch_size=4)
    hybrid = ellx.Hybrid(low=low, high=high, ell_split=ell_split)
    ref = low if ells.max() < ell_split else high

    m_hyb = ellx.Model(_tracers(), ells, make_cosmology, hybrid, fiducial=FIDUCIAL)
    m_ref = ellx.Model(_tracers(), ells, make_cosmology, ref, fiducial=FIDUCIAL)
    np.testing.assert_allclose(
        np.asarray(m_hyb.cl(m_hyb.default_params()).signal),
        np.asarray(m_ref.cl(m_ref.default_params()).signal),
        rtol=1e-12,
        atol=1e-15,
    )


def test_hybrid_validation_errors() -> None:
    low = ellx.FFTLog(n_chi=256, zmax=2.5)
    high = ellx.Limber(n_chi=256, n_k=128, zmax=2.5)
    with pytest.raises(ValueError, match="ell_split"):
        ellx.Hybrid(low=low, high=high, ell_split=0)
    with pytest.raises(ValueError, match="zmin, zmax"):
        ellx.Hybrid(
            low=low, high=ellx.Limber(n_chi=256, n_k=128, zmax=3.0), ell_split=20
        )
    with pytest.raises(ValueError, match="zmin, zmax"):
        ellx.Hybrid(
            low=ellx.FFTLog(n_chi=256, zmin=1e-2, zmax=2.5), high=high, ell_split=20
        )
