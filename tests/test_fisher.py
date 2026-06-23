"""Tests for Fisher matrix computation."""

import json
from dataclasses import FrozenInstanceError
from typing import Sequence, cast

import h5py
import numpy as np
import pytest

from corrtracers.covariance import (
    cl_mask_from_pairs,
    cl_matrix_to_vector,
    cl_vector_covariance,
)
from corrtracers.fisher import (
    FisherResult,
    MatrixInverseResult,
    compute_fisher_analysis,
    compute_fisher_matrix,
    compute_fisher_matrix_cl_covariance,
    compute_fisher_matrix_cl_covariance_per_ell,
    fisher_matrix,
    invert_matrix,
    parameter_multitracer_fisher_matrices,
)
from corrtracers.observables import Observable
from corrtracers.params import CosmologyParams, Parameter, ParameterList, ParameterType
from tests._helpers import (
    make_galaxy_observable,
    make_number_counts_survey,
    make_velocity_observable,
)


class _DummyObservable:
    def __init__(
        self,
        ell_min: float | None = None,
        ell_max: float | None = None,
        f_sky: float = 1.0,
    ):
        self.ell_min = ell_min
        self.ell_max = ell_max
        self.f_sky = f_sky


def _parameter(
    name: str,
    value: float,
    parameter_type: ParameterType = "cosmology",
    *,
    is_active: bool = True,
) -> Parameter:
    return Parameter(
        name=name,
        value=value,
        parameter_type=parameter_type,
        latex_label=rf"${name}$",
        is_active=is_active,
    )


def _dummy_observables(count: int) -> Sequence[Observable]:
    return cast("Sequence[Observable]", [_DummyObservable() for _ in range(count)])


def _masked_fisher_reference(
    cl_matrix: np.ndarray,
    cl_derivatives: np.ndarray,
    ells: np.ndarray,
    observables,
) -> np.ndarray:
    """Reference Fisher using per-ell active submatrix inversion."""
    n_params = cl_derivatives.shape[0]
    out = np.zeros((n_params, n_params), dtype=np.float64)

    for iell, ell in enumerate(ells):
        active = np.array(
            [
                idx
                for idx, obs in enumerate(observables)
                if (obs.ell_min is None or ell >= obs.ell_min)
                and (obs.ell_max is None or ell <= obs.ell_max)
            ],
            dtype=np.int64,
        )
        if active.size == 0:
            continue

        c_sub = cl_matrix[iell][np.ix_(active, active)]
        c_inv = np.linalg.inv(c_sub)
        weight = (2.0 * ell + 1.0) / 2.0

        for p in range(n_params):
            d_p = cl_derivatives[p, iell][np.ix_(active, active)]
            a_p = c_inv @ d_p
            for q in range(n_params):
                d_q = cl_derivatives[q, iell][np.ix_(active, active)]
                a_q = c_inv @ d_q
                pairwise_sum = 0.0
                for r in range(active.size):
                    obs_r = observables[int(active[r])]
                    for c in range(active.size):
                        obs_c = observables[int(active[c])]
                        pairwise_sum += (
                            min(obs_r.f_sky, obs_c.f_sky) * a_p[r, c] * a_q[c, r]
                        )
                out[p, q] += weight * pairwise_sum

    return out


def _cosmology_covariance_subblock(result: FisherResult) -> np.ndarray:
    """Extract the covariance sub-block for cosmological parameters."""
    keep = [
        i
        for i, parameter in enumerate(result.parameters)
        if parameter.is_cosmological_parameter
    ]
    cov = result.covariance()
    return cov[np.ix_(keep, keep)]


def _real_observables(base_survey):
    survey_a = make_number_counts_survey(
        base_survey, name="GAL", sky_area=0.8 * 4 * np.pi
    )
    survey_b = make_number_counts_survey(
        base_survey, name="VEL", sky_area=0.6 * 4 * np.pi
    )
    survey_c = make_number_counts_survey(
        base_survey, name="GAL_NARROW", sky_area=0.3 * 4 * np.pi
    )
    return [
        make_galaxy_observable(survey_a, ell_min=2, ell_max=31),
        make_velocity_observable(survey_b, ell_min=10, ell_max=25),
        make_galaxy_observable(survey_c, ell_min=15, ell_max=20),
    ]


def _cl_covariance_reference(
    cl_matrix: np.ndarray,
    cl_derivatives: np.ndarray,
    ells: np.ndarray,
    cl_mask: np.ndarray,
    ell_min_per_obs: np.ndarray,
    ell_max_per_obs: np.ndarray,
    ell_cut_mode: str,
) -> np.ndarray:
    cl_vector = cl_matrix_to_vector(cl_matrix)
    derivative_vector = cl_matrix_to_vector(cl_derivatives)
    covariance = cl_vector_covariance(cl_vector, ells)
    pair_i, pair_j = np.triu_indices(cl_matrix.shape[-1])
    selected = np.flatnonzero(cl_mask)
    selected_min = np.maximum(
        ell_min_per_obs[pair_i[selected]], ell_min_per_obs[pair_j[selected]]
    )
    selected_max = np.minimum(
        ell_max_per_obs[pair_i[selected]], ell_max_per_obs[pair_j[selected]]
    )
    if ell_cut_mode == "common":
        selected_min[:] = np.max(selected_min)
        selected_max[:] = np.min(selected_max)

    out = np.zeros((cl_derivatives.shape[0], cl_derivatives.shape[0]))
    for ell_idx, ell in enumerate(ells):
        active = selected[(selected_min <= ell) & (ell <= selected_max)]
        if active.size == 0:
            continue
        jacobian = derivative_vector[:, ell_idx, active].T
        covariance_active = covariance[ell_idx][np.ix_(active, active)]
        out += jacobian.T @ np.linalg.solve(covariance_active, jacobian)
    return out


def _multitracer_selected_reference(
    cl_matrix: np.ndarray,
    cl_derivatives: np.ndarray,
    ells: np.ndarray,
    selected_pairs: list[tuple[int, int]],
    observables,
) -> np.ndarray:
    """Reference selected-spectrum Fisher using an explicit active covariance."""
    out = np.zeros((cl_derivatives.shape[0], cl_derivatives.shape[0]))
    for ell_idx, ell in enumerate(ells):
        pairs = [
            (i, j)
            for i, j in selected_pairs
            if (observables[i].ell_min is None or ell >= observables[i].ell_min)
            and (observables[i].ell_max is None or ell <= observables[i].ell_max)
            and (observables[j].ell_min is None or ell >= observables[j].ell_min)
            and (observables[j].ell_max is None or ell <= observables[j].ell_max)
        ]
        if not pairs:
            continue
        covariance = np.empty((len(pairs), len(pairs)))
        for i, (a, b) in enumerate(pairs):
            for j, (ap, bp) in enumerate(pairs):
                covariance[i, j] = (
                    cl_matrix[ell_idx, a, ap] * cl_matrix[ell_idx, b, bp]
                    + cl_matrix[ell_idx, a, bp] * cl_matrix[ell_idx, ap, b]
                ) / (
                    (2.0 * ell + 1.0)
                    * min(
                        observables[a].f_sky,
                        observables[b].f_sky,
                        observables[ap].f_sky,
                        observables[bp].f_sky,
                    )
                )
        jacobian = np.asarray(
            [
                [
                    cl_derivatives[p, ell_idx, a, b]
                    for p in range(cl_derivatives.shape[0])
                ]
                for a, b in pairs
            ]
        )
        out += jacobian.T @ np.linalg.solve(covariance, jacobian)
    return out


class TestClCovarianceFisher:
    def test_full_vector_matches_trace_fisher(self):
        rng = np.random.default_rng(321)
        n_ell, n_obs, n_params = 7, 3, 2
        ells = np.arange(2, 2 + n_ell, dtype=np.float64)
        a = rng.normal(size=(n_ell, n_obs, n_obs))
        cl = np.einsum("eik,ejk->eij", a, a) + 0.5 * np.eye(n_obs)[None]
        derivatives = rng.normal(size=(n_params, n_ell, n_obs, n_obs))
        derivatives = 0.5 * (derivatives + derivatives.swapaxes(-1, -2))

        got = compute_fisher_matrix_cl_covariance(
            cl_matrix_to_vector(cl), cl_matrix_to_vector(derivatives), ells
        )
        expected = compute_fisher_matrix(derivatives, cl, ells)

        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("ell_cut_mode", ["per_spectrum", "common"])
    def test_selected_spectra_and_ell_cuts_match_reference(self, ell_cut_mode):
        rng = np.random.default_rng(654)
        n_ell, n_obs, n_params = 8, 3, 2
        ells = np.arange(2, 2 + n_ell, dtype=np.float64)
        a = rng.normal(size=(n_ell, n_obs, n_obs))
        cl = np.einsum("eik,ejk->eij", a, a) + 0.4 * np.eye(n_obs)[None]
        derivatives = rng.normal(size=(n_params, n_ell, n_obs, n_obs))
        derivatives = 0.5 * (derivatives + derivatives.swapaxes(-1, -2))
        mask = cl_mask_from_pairs(n_obs, [(0, 0), (0, 2), (1, 2), (2, 2)])
        ell_min = np.array([2.0, 4.0, 5.0])
        ell_max = np.array([9.0, 8.0, 9.0])

        got = compute_fisher_matrix_cl_covariance(
            cl_matrix_to_vector(cl),
            cl_matrix_to_vector(derivatives),
            ells,
            cl_mask=mask,
            ell_min_per_obs=ell_min,
            ell_max_per_obs=ell_max,
            ell_cut_mode=ell_cut_mode,
        )
        expected = _cl_covariance_reference(
            cl, derivatives, ells, mask, ell_min, ell_max, ell_cut_mode
        )

        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

    def test_per_ell_contributions_sum_and_f_sky_scale(self):
        ells = np.array([2.0, 3.0])
        cl = np.repeat(np.eye(2)[None], 2, axis=0)
        derivatives = np.ones((1, 2, 2, 2)) * 0.1
        cl_vector = cl_matrix_to_vector(cl)
        derivative_vector = cl_matrix_to_vector(derivatives)

        per_ell = compute_fisher_matrix_cl_covariance_per_ell(
            cl_vector, derivative_vector, ells
        )
        got = compute_fisher_matrix_cl_covariance(
            cl_vector, derivative_vector, ells, f_sky=0.35
        )

        np.testing.assert_allclose(got, 0.35 * per_ell.sum(axis=0))

    def test_singular_covariance_raise_and_pinv(self):
        ells = np.array([2.0])
        cl = np.ones((1, 2, 2))
        derivatives = np.ones((1, 1, 2, 2))
        cl_vector = cl_matrix_to_vector(cl)
        derivative_vector = cl_matrix_to_vector(derivatives)

        with pytest.raises(np.linalg.LinAlgError, match="ell=2.0"):
            compute_fisher_matrix_cl_covariance(cl_vector, derivative_vector, ells)

        got = compute_fisher_matrix_cl_covariance(
            cl_vector, derivative_vector, ells, singular="pinv"
        )
        assert np.all(np.isfinite(got))

    def test_common_cut_with_no_overlap_raises(self):
        ells = np.arange(2, 9, dtype=np.float64)
        cl = np.repeat(np.eye(2)[None], ells.size, axis=0)
        derivatives = np.ones((1, ells.size, 2, 2))

        with pytest.raises(ValueError, match="no common ell range"):
            compute_fisher_matrix_cl_covariance(
                cl_matrix_to_vector(cl),
                cl_matrix_to_vector(derivatives),
                ells,
                ell_min_per_obs=np.array([2.0, 7.0]),
                ell_max_per_obs=np.array([4.0, 8.0]),
                ell_cut_mode="common",
            )

    def test_public_wrapper_routes_cl_covariance_method(self):
        rng = np.random.default_rng(987)
        ells = np.arange(2, 7, dtype=np.float64)
        a = rng.normal(size=(ells.size, 2, 2))
        cl = np.einsum("eik,ejk->eij", a, a) + 0.3 * np.eye(2)[None]
        derivatives = np.ones((1, ells.size, 2, 2)) * 0.1
        observables = [_DummyObservable(), _DummyObservable()]

        got = fisher_matrix(
            cl,
            derivatives,
            ells,
            observables,  # type: ignore[arg-type]
            method="cl_covariance",
            f_sky=0.4,
        )
        expected = compute_fisher_matrix_cl_covariance(
            cl_matrix_to_vector(cl),
            cl_matrix_to_vector(derivatives),
            ells,
            f_sky=0.4,
        )
        np.testing.assert_allclose(got, expected)


class TestMultitracerFisher:
    def test_blocks_match_trace_and_explicit_cross_reference(self):
        rng = np.random.default_rng(2468)
        ells = np.arange(2, 10, dtype=np.float64)
        n_obs, n_params = 5, 3
        factors = rng.normal(size=(ells.size, n_obs, n_obs))
        cl = np.einsum("eik,ejk->eij", factors, factors)
        cl += 0.7 * np.eye(n_obs)[None]
        derivatives = rng.normal(size=(n_params, ells.size, n_obs, n_obs))
        derivatives = 0.5 * (derivatives + derivatives.swapaxes(-1, -2))
        observables = [
            _DummyObservable(2, 9, 0.9),
            _DummyObservable(4, 8, 0.6),
            _DummyObservable(3, 7, 0.8),
            _DummyObservable(5, 9, 0.4),
            _DummyObservable(2, 6, 0.7),
        ]
        group_a = [3, 0]
        group_b = [4, 1, 2]

        got = parameter_multitracer_fisher_matrices(
            cl,
            derivatives,
            ells,
            group_a,
            group_b,
            observables,  # type: ignore[arg-type]
            singular="pinv",
        )

        a = np.asarray(group_a)
        b = np.asarray(group_b)
        expected_aa = fisher_matrix(
            cl[:, a[:, None], a],
            derivatives[:, :, a[:, None], a],
            ells,
            [observables[i] for i in group_a],  # type: ignore[arg-type]
        )
        expected_bb = fisher_matrix(
            cl[:, b[:, None], b],
            derivatives[:, :, b[:, None], b],
            ells,
            [observables[i] for i in group_b],  # type: ignore[arg-type]
        )
        expected_joint = fisher_matrix(
            cl,
            derivatives,
            ells,
            observables,  # type: ignore[arg-type]
        )
        cross_pairs = [(i, j) for i in group_a for j in group_b]
        aa_pairs = [
            (group_a[i], group_a[j])
            for i in range(len(group_a))
            for j in range(i, len(group_a))
        ]
        expected_cross = _multitracer_selected_reference(
            cl, derivatives, ells, cross_pairs, observables
        )
        expected_aa_cross = _multitracer_selected_reference(
            cl, derivatives, ells, aa_pairs + cross_pairs, observables
        )

        np.testing.assert_allclose(got.aa, expected_aa, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(got.cross, expected_cross, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            got.aa_cross, expected_aa_cross, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(got.bb, expected_bb, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(got.joint, expected_joint, rtol=1e-11, atol=1e-11)
        assert not np.allclose(got.aa_cross, got.aa + got.cross)
        assert not np.allclose(got.aa_cross, got.joint)

    def test_singular_cross_covariance_raise_and_pinv(self):
        ells = np.array([2.0])
        cl = np.ones((1, 3, 3))
        derivatives = np.ones((1, 1, 3, 3))
        observables = [_DummyObservable() for _ in range(3)]

        with (
            pytest.warns(UserWarning),
            pytest.raises(np.linalg.LinAlgError, match="AB C_ell covariance.*ell=2.0"),
        ):
            parameter_multitracer_fisher_matrices(
                cl,
                derivatives,
                ells,
                [0, 1],
                [2],
                observables,  # type: ignore[arg-type]
            )

        with pytest.warns(UserWarning):
            got = parameter_multitracer_fisher_matrices(
                cl,
                derivatives,
                ells,
                [0, 1],
                [2],
                observables,  # type: ignore[arg-type]
                singular="pinv",
            )
        assert np.all(np.isfinite(got.cross))
        assert np.all(np.isfinite(got.aa_cross))

    def test_singular_aa_cross_covariance_raise_and_pinv(self):
        ells = np.array([2.0])
        cl = np.ones((1, 2, 2))
        derivatives = np.ones((1, 1, 2, 2))
        observables = [_DummyObservable() for _ in range(2)]

        with (
            pytest.warns(UserWarning),
            pytest.raises(
                np.linalg.LinAlgError, match=r"AA\+AB C_ell covariance.*ell=2.0"
            ),
        ):
            parameter_multitracer_fisher_matrices(
                cl,
                derivatives,
                ells,
                [0],
                [1],
                observables,  # type: ignore[arg-type]
            )

        with pytest.warns(UserWarning):
            got = parameter_multitracer_fisher_matrices(
                cl,
                derivatives,
                ells,
                [0],
                [1],
                observables,  # type: ignore[arg-type]
                singular="pinv",
            )
        assert np.all(np.isfinite(got.aa_cross))

    @pytest.mark.parametrize(
        ("group_a", "group_b", "match"),
        [
            ([], [0, 1, 2], "group_a must be non-empty"),
            ([0, 0], [1, 2], "group_a must contain unique"),
            ([0, 1], [1, 2], "must be disjoint"),
            ([0], [1], "must together contain every observable"),
            ([0], [1, 3], "out of bounds"),
        ],
    )
    def test_group_validation(self, group_a, group_b, match):
        ells = np.array([2.0])
        cl = np.eye(3)[None]
        derivatives = np.ones((1, 1, 3, 3))
        observables = [_DummyObservable() for _ in range(3)]

        with pytest.raises(ValueError, match=match):
            parameter_multitracer_fisher_matrices(
                cl,
                derivatives,
                ells,
                group_a,
                group_b,
                observables,  # type: ignore[arg-type]
            )


class TestComputeFisherMatrix:
    """Tests for compute_fisher_matrix."""

    def test_fisher_matrix_symmetry(self):
        """Fisher matrix should be symmetric."""
        n_ell = 100
        n_obs = 3
        n_params = 4

        ells = np.arange(2, n_ell + 2)

        # Create random positive definite C_ell matrix
        rng = np.random.default_rng(42)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.1 * np.eye(n_obs)

        # Create random derivatives and symmetrize
        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        fisher = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=1.0)

        # Check symmetry
        np.testing.assert_allclose(fisher, fisher.T, rtol=1e-10)

    def test_fisher_matrix_positive_semidefinite(self):
        """Fisher matrix should be positive semi-definite."""
        n_ell = 50
        n_obs = 2
        n_params = 3

        ells = np.arange(2, n_ell + 2)

        # Create positive definite C_ell matrix
        rng = np.random.default_rng(123)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        # Create random symmetric derivatives
        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        fisher = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=1.0)

        # Check positive semi-definite (all eigenvalues >= 0)
        eigenvalues = np.linalg.eigvalsh(fisher)
        assert np.all(eigenvalues >= -1e-10), (
            f"Negative eigenvalue found: {eigenvalues.min()}"
        )

    def test_fisher_single_parameter(self):
        """Test with single parameter (simplest case)."""
        n_ell = 20
        n_obs = 2

        ells = np.arange(2, n_ell + 2)

        # Simple diagonal C_ell
        cl_matrix = np.zeros((n_ell, n_obs, n_obs))
        for l_idx in range(n_ell):
            cl_matrix[l_idx] = np.eye(n_obs)

        # Simple derivative (1 param)
        dC = np.ones((1, n_ell, n_obs, n_obs)) * 0.1
        dC = (dC + dC.swapaxes(-1, -2)) / 2  # Symmetrize

        fisher = compute_fisher_matrix(dC, cl_matrix, ells, f_sky=1.0)

        # Should be 1x1
        assert fisher.shape == (1, 1)
        # Should be positive
        assert fisher[0, 0] > 0

    def test_f_sky_scaling(self):
        """Fisher matrix should scale linearly with f_sky."""
        n_ell = 30
        n_obs = 2
        n_params = 2

        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(456)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.3 * np.eye(n_obs)

        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        fisher_full = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=1.0)
        fisher_half = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=0.5)

        np.testing.assert_allclose(fisher_half, 0.5 * fisher_full, rtol=1e-10)


class TestInvertMatrix:
    """Tests for the public matrix inversion helper."""

    def test_inv_matches_numpy_inverse(self):
        """Direct inversion should match NumPy for well-conditioned matrices."""
        matrix = np.array([[100.0, 10.0], [10.0, 50.0]])

        result = invert_matrix(matrix, method="inv", normalize=False)

        assert isinstance(result, MatrixInverseResult)
        np.testing.assert_allclose(
            result.inverse,
            np.linalg.inv(matrix),
            rtol=1e-12,
            atol=0.0,
        )
        assert result.condition_number == pytest.approx(np.linalg.cond(matrix))
        assert result.residual == pytest.approx(0.0, abs=1e-14)

    def test_cholesky_matches_numpy_inverse(self):
        """Cholesky inversion should match NumPy for positive-definite matrices."""
        matrix = np.array([[4.0, 1.0], [1.0, 3.0]])

        result = invert_matrix(matrix, method="cholesky")

        np.testing.assert_allclose(
            result.inverse,
            np.linalg.inv(matrix),
            rtol=1e-12,
            atol=0.0,
        )

    def test_pinv_matches_numpy_pinv_for_singular_matrix(self):
        """Pseudo-inverse should handle singular matrices."""
        matrix = np.array([[1.0, 0.0], [0.0, 0.0]])
        rcond = np.finfo(np.float64).eps * max(matrix.shape)

        result = invert_matrix(matrix, method="pinv")

        expected = np.linalg.pinv(matrix, rcond=rcond, hermitian=True)
        np.testing.assert_allclose(result.inverse, expected, rtol=1e-12, atol=0.0)

    def test_inv_failure_raises(self):
        """Direct inversion should raise for singular matrices."""
        matrix = np.array([[1.0, 0.0], [0.0, 0.0]])

        with pytest.raises(np.linalg.LinAlgError):
            invert_matrix(matrix, method="inv")

    def test_cholesky_failure_raises(self):
        """Cholesky inversion should raise for non-positive-definite matrices."""
        matrix = np.array([[1.0, 0.0], [0.0, -1.0]])

        with pytest.raises(np.linalg.LinAlgError):
            invert_matrix(matrix, method="cholesky")

    def test_symmetrize_and_normalize_options_are_independent(self):
        """Symmetrization and normalization should be independently configurable."""
        matrix = np.array([[4.0, 2.0], [1.0, 3.0]])

        no_sym = invert_matrix(matrix, method="inv", symmetrize=False, normalize=False)
        sym = invert_matrix(matrix, method="inv", symmetrize=True, normalize=False)
        normalized = invert_matrix(
            matrix, method="inv", symmetrize=False, normalize=True
        )

        np.testing.assert_allclose(no_sym.inverse, np.linalg.inv(matrix), rtol=1e-12)
        np.testing.assert_allclose(
            sym.inverse,
            np.linalg.inv(0.5 * (matrix + matrix.T)),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            normalized.inverse, np.linalg.inv(matrix), rtol=1e-12
        )

    def test_result_is_frozen(self):
        """MatrixInverseResult should be immutable."""
        result = invert_matrix(np.array([[2.0, 0.0], [0.0, 3.0]]))

        with pytest.raises(FrozenInstanceError):
            setattr(result, "condition_number", 1.0)

    def test_invalid_method_raises(self):
        """Unknown inversion methods should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown matrix inversion method"):
            invert_matrix(np.eye(2), method="unknown")  # type: ignore[arg-type]

    def test_non_square_matrix_raises(self):
        """Only square matrices should be accepted."""
        with pytest.raises(ValueError, match="matrix must be square"):
            invert_matrix(np.ones((2, 3)))


class TestFisherResult:
    """Tests for FisherResult dataclass."""

    @pytest.fixture
    def sample_result(self) -> FisherResult:
        """Create a sample FisherResult for testing."""
        # 2x2 Fisher matrix
        fisher_matrix = np.array([[100.0, 10.0], [10.0, 50.0]])

        return FisherResult(
            matrix=fisher_matrix,
            parameters=[
                _parameter("h", 0.67, "cosmology"),
                _parameter("Omega_c", 0.25, "cosmology"),
            ],
            ells=np.arange(2, 102),
        )

    def test_n_params(self, sample_result: FisherResult):
        """Test n_params property."""
        assert sample_result.n_params == 2

    def test_marginalized_errors(self, sample_result: FisherResult):
        """Test marginalized error computation."""
        errors = sample_result.marginalized_errors()

        # Should have errors for both parameters
        assert "h" in errors
        assert "Omega_c" in errors

        # Errors should be positive
        assert errors["h"] > 0
        assert errors["Omega_c"] > 0

    def test_conditional_errors(self, sample_result: FisherResult):
        """Test conditional error computation."""
        errors = sample_result.conditional_errors()

        # Expected: 1/sqrt(F_ii)
        expected_h = 1.0 / np.sqrt(100.0)
        expected_Omega_c = 1.0 / np.sqrt(50.0)

        np.testing.assert_allclose(errors["h"], expected_h)
        np.testing.assert_allclose(errors["Omega_c"], expected_Omega_c)

    def test_marginalized_ge_conditional(self, sample_result: FisherResult):
        """Marginalized errors should be >= conditional errors."""
        marg = sample_result.marginalized_errors()
        cond = sample_result.conditional_errors()

        for name in marg:
            assert marg[name] >= cond[name] - 1e-10

    def test_covariance_well_conditioned_uses_inverse(self):
        """Well-conditioned Fisher matrix should use direct inverse."""
        fisher_matrix = np.array([[100.0, 10.0], [10.0, 50.0]])
        result = FisherResult(
            matrix=fisher_matrix,
            parameters=(
                _parameter("h", 0.67, "cosmology"),
                _parameter("Omega_c", 0.25, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        cov = result.covariance()
        expected = np.linalg.inv(fisher_matrix)
        np.testing.assert_allclose(cov, expected, rtol=1e-12, atol=0.0)

    def test_covariance_ill_conditioned_uses_inverse(self):
        """Ill-conditioned but invertible Fisher should preserve weak modes."""
        fisher_matrix = np.array([[1.0, 0.0], [0.0, 1e-14]])
        result = FisherResult(
            matrix=fisher_matrix,
            parameters=(
                _parameter("h", 0.67, "cosmology"),
                _parameter("Omega_c", 0.25, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        cov = result.covariance()
        expected = np.linalg.inv(fisher_matrix)
        np.testing.assert_allclose(cov, expected, rtol=1e-10, atol=0.0)

    def test_covariance_singular_direct_inverse_raises(self):
        """Singular Fisher matrices should raise with the default direct inverse."""
        fisher_matrix = np.array([[1.0, 0.0], [0.0, 0.0]])
        result = FisherResult(
            matrix=fisher_matrix,
            parameters=(
                _parameter("h", 0.67, "cosmology"),
                _parameter("Omega_c", 0.25, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        with pytest.raises(np.linalg.LinAlgError):
            result.covariance()

    def test_covariance_singular_pinv_method(self):
        """Singular Fisher matrices can explicitly use pseudo-inverse."""
        fisher_matrix = np.array([[1.0, 0.0], [0.0, 0.0]])
        result = FisherResult(
            matrix=fisher_matrix,
            parameters=(
                _parameter("h", 0.67, "cosmology"),
                _parameter("Omega_c", 0.25, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        cov = result.covariance(method="pinv")
        expected = np.linalg.pinv(fisher_matrix, rcond=np.finfo(np.float64).eps * 2)
        np.testing.assert_allclose(cov, expected, rtol=1e-12, atol=0.0)

    def test_to_file_hdf5(self, sample_result: FisherResult, tmp_path):
        """Test HDF5 save functionality."""
        filepath = tmp_path / "fisher_test.h5"
        sample_result.to_file(filepath)

        with h5py.File(filepath, "r") as f:
            np.testing.assert_array_equal(f["matrix"][()], sample_result.matrix)
            np.testing.assert_array_equal(f["ells"][()], sample_result.ells)
            assert "f_sky" not in f.attrs
            parameters = json.loads(f.attrs["parameters_json"])

        assert [parameter["name"] for parameter in parameters] == ["h", "Omega_c"]
        assert [parameter["value"] for parameter in parameters] == [0.67, 0.25]
        assert [parameter["parameter_type"] for parameter in parameters] == [
            "cosmology",
            "cosmology",
        ]

    def test_from_file_roundtrip(self, sample_result: FisherResult, tmp_path):
        filepath = tmp_path / "fisher_roundtrip.h5"
        sample_result.to_file(filepath)
        loaded = FisherResult.from_file(filepath)
        np.testing.assert_array_equal(loaded.matrix, sample_result.matrix)
        np.testing.assert_array_equal(loaded.ells, sample_result.ells)
        assert len(loaded.parameters) == len(sample_result.parameters)
        for a, b in zip(loaded.parameters, sample_result.parameters, strict=True):
            assert a.name == b.name
            assert a.value == b.value
            assert a.parameter_type == b.parameter_type
            assert a.latex_label == b.latex_label
            assert a.bounds == b.bounds
            assert a.is_active == b.is_active
            assert a.finite_differencing_step == b.finite_differencing_step
            assert (
                a.finite_differencing_is_relative == b.finite_differencing_is_relative
            )

    def test_from_derivatives(self, survey):
        """Test from_derivatives factory method."""
        n_ell = 20
        n_obs = 2
        n_params = 2

        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(789)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        result = FisherResult.from_derivatives(
            cl_derivatives=cl_derivatives,
            cl_matrix=cl_matrix,
            parameters=[
                _parameter("h", 0.67, "cosmology"),
                _parameter("n_s", 0.96, "cosmology"),
            ],
            ells=ells,
            observables=_real_observables(survey)[:2],
        )

        assert result.n_params == 2
        assert result.matrix.shape == (2, 2)
        assert np.allclose(result.matrix, result.matrix.T)

    def test_from_derivatives_with_observable_ell_limits(self, survey):
        """from_derivatives should honor ell limits set on observables."""
        n_ell = 30
        n_obs = 3
        n_params = 2

        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(11)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        observables = _real_observables(survey)

        result = FisherResult.from_derivatives(
            cl_derivatives=cl_derivatives,
            cl_matrix=cl_matrix,
            parameters=[
                _parameter("h", 0.67, "cosmology"),
                _parameter("n_s", 0.96, "cosmology"),
            ],
            ells=ells,
            observables=observables,
        )

        expected = _masked_fisher_reference(
            cl_matrix=cl_matrix,
            cl_derivatives=cl_derivatives,
            ells=ells,
            observables=observables,
        )

        np.testing.assert_allclose(result.matrix, expected, rtol=1e-12, atol=0.0)

    def test_from_derivatives_invalid_observable_length(self):
        """from_derivatives should validate observable count."""
        n_ell = 10
        n_obs = 3
        n_params = 1
        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(12)
        a = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", a, a) + 0.5 * np.eye(n_obs)
        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))

        with pytest.raises(ValueError, match="Expected 3, got 2"):
            FisherResult.from_derivatives(
                cl_derivatives=cl_derivatives,
                cl_matrix=cl_matrix,
                parameters=[_parameter("h", 0.67, "cosmology")],
                ells=ells,
                observables=_dummy_observables(2),
            )

    def test_from_derivatives_requires_observables(self):
        """from_derivatives should require observables for pairwise f_sky."""
        n_ell = 10
        n_obs = 2
        n_params = 1
        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(123)
        a = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", a, a) + 0.5 * np.eye(n_obs)
        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))

        with pytest.raises(ValueError, match="observables are required"):
            FisherResult.from_derivatives(
                cl_derivatives=cl_derivatives,
                cl_matrix=cl_matrix,
                parameters=[_parameter("h", 0.67, "cosmology")],
                ells=ells,
                observables=None,  # type: ignore[arg-type]
            )

    def test_marginalize_bias_parameters(self):
        """Covariance-based marginalization should remove only bias parameters."""
        fisher = np.array(
            [
                [10.0, 2.0, 1.0],
                [2.0, 8.0, 0.5],
                [1.0, 0.5, 5.0],
            ]
        )
        parameters = (
            _parameter("h", 0.67, "cosmology"),
            _parameter("b_g", 1.5, "bias"),
            _parameter("n_s", 0.96, "cosmology"),
        )
        result = FisherResult(
            matrix=fisher,
            parameters=parameters,
            ells=np.arange(2, 10),
        )

        marginalized = result.marginalize_bias_parameters()
        expected_cov = np.linalg.inv(fisher)[np.ix_([0, 2], [0, 2])]
        expected = np.linalg.inv(expected_cov)

        np.testing.assert_allclose(marginalized.matrix, expected)
        assert [parameter.name for parameter in marginalized.parameters] == ["h", "n_s"]

    def test_marginalize_parameters_over_bias_matches_bias_helper(self):
        """Generic parameter marginalization should match the bias-specific helper."""
        fisher = np.array(
            [
                [10.0, 2.0, 1.0],
                [2.0, 8.0, 0.5],
                [1.0, 0.5, 5.0],
            ],
            dtype=np.float64,
        )
        parameters = (
            _parameter("h", 0.67, "cosmology"),
            _parameter("b_g", 1.5, "bias"),
            _parameter("n_s", 0.96, "cosmology"),
        )
        result = FisherResult(
            matrix=fisher,
            parameters=parameters,
            ells=np.arange(2, 10),
        )

        generic = result.marginalize_parameters([parameters[1]])
        bias_specific = result.marginalize_bias_parameters()

        np.testing.assert_allclose(generic.matrix, bias_specific.matrix)
        assert generic.parameters == bias_specific.parameters

    def test_marginalize_parameters_covariance_matches_covariance_subblock(self):
        """Default generic marginalization should match the retained covariance block."""
        fisher = np.array(
            [
                [5.0, 4.8, 0.3, 0.2],
                [4.8, 5.0, 0.25, 0.1],
                [0.3, 0.25, 2.0, 1.7],
                [0.2, 0.1, 1.7, 2.0],
            ],
            dtype=np.float64,
        )
        result = FisherResult(
            matrix=fisher,
            parameters=(
                _parameter("A_s", 2.1, "cosmology"),
                _parameter("b_g", 1.5, "bias"),
                _parameter("n_s", 0.96, "cosmology"),
                _parameter("b_bbh", 2.0, "bias"),
            ),
            ells=np.arange(2, 10),
        )
        nuisance_parameters = [
            parameter
            for parameter in result.parameters
            if not parameter.is_cosmological_parameter
        ]

        marginalized = result.marginalize_parameters(nuisance_parameters)
        expected_cov = _cosmology_covariance_subblock(result)
        got_cov = marginalized.covariance()

        np.testing.assert_allclose(got_cov, expected_cov, rtol=1e-10, atol=1e-12)
        assert [parameter.name for parameter in marginalized.parameters] == [
            "A_s",
            "n_s",
        ]

    def test_marginalize_parameters_empty_returns_equivalent_result(self):
        """Empty generic marginalization should return an equivalent Fisher result."""
        result = FisherResult(
            matrix=np.array([[4.0, 1.0], [1.0, 3.0]]),
            parameters=(
                _parameter("h", 0.67, "cosmology"),
                _parameter("n_s", 0.96, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        marginalized = result.marginalize_parameters([])

        np.testing.assert_allclose(marginalized.matrix, result.matrix)
        assert marginalized.parameters == result.parameters
        np.testing.assert_array_equal(marginalized.ells, result.ells)

    def test_marginalize_parameters_all_parameters_raises(self):
        """Marginalizing all parameters should raise ValueError."""
        result = FisherResult(
            matrix=np.array([[2.0]]),
            parameters=(_parameter("h", 0.67, "cosmology"),),
            ells=np.arange(2, 6),
        )

        with pytest.raises(ValueError, match="Cannot marginalize over all parameters"):
            result.marginalize_parameters(result.parameters)

    def test_marginalize_bias_parameters_matches_covariance_subblock(self):
        """Schur marginalization should match the covariance sub-block route."""
        fisher = np.array(
            [
                [1.0, 0.99995, 0.18, 0.12],
                [0.99995, 1.0, 0.16, 0.11],
                [0.18, 0.16, 1.0, 0.9999],
                [0.12, 0.11, 0.9999, 1.0],
            ],
            dtype=np.float64,
        )
        fisher += 1.0e-8 * np.eye(4)
        result = FisherResult(
            matrix=fisher,
            parameters=(
                _parameter("A_s", 2.1, "cosmology"),
                _parameter("b_g", 1.5, "bias"),
                _parameter("n_s", 0.96, "cosmology"),
                _parameter("b_bbh", 2.0, "bias"),
            ),
            ells=np.arange(2, 10),
        )

        marginalized = result.marginalize_bias_parameters(method="schur")
        cov_subblock = _cosmology_covariance_subblock(result)
        cov_schur = marginalized.covariance()

        np.testing.assert_allclose(
            cov_schur,
            cov_subblock,
            rtol=1e-8,
            atol=1e-10,
        )

    def test_marginalize_bias_parameters_reduced_matrix_is_symmetric(self):
        """Reduced Fisher matrix should remain symmetric after stabilization."""
        fisher = np.array(
            [
                [7.0, 6.9995, 0.2],
                [6.9995, 7.0, 0.19],
                [0.2, 0.19, 0.8],
            ],
            dtype=np.float64,
        )
        result = FisherResult(
            matrix=fisher,
            parameters=(
                _parameter("A_s", 2.1, "cosmology"),
                _parameter("b_g", 1.5, "bias"),
                _parameter("n_s", 0.96, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        marginalized = result.marginalize_bias_parameters(method="schur")
        np.testing.assert_allclose(
            marginalized.matrix,
            marginalized.matrix.T,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_marginalize_bias_parameters_matches_well_conditioned_reference(self):
        """Explicit Schur marginalization should agree with the direct formula when well-conditioned."""
        fisher = np.array(
            [
                [10.0, 2.0, 1.0],
                [2.0, 8.0, 0.5],
                [1.0, 0.5, 5.0],
            ],
            dtype=np.float64,
        )
        result = FisherResult(
            matrix=fisher,
            parameters=(
                _parameter("h", 0.67, "cosmology"),
                _parameter("b_g", 1.5, "bias"),
                _parameter("n_s", 0.96, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        marginalized = result.marginalize_bias_parameters(method="schur")
        expected = (
            fisher[np.ix_([0, 2], [0, 2])]
            - fisher[np.ix_([0, 2], [1])]
            @ np.linalg.inv(fisher[np.ix_([1], [1])])
            @ fisher[np.ix_([1], [0, 2])]
        )
        np.testing.assert_allclose(marginalized.matrix, expected, rtol=1e-12, atol=0.0)

    def test_marginalize_bias_parameters_singular_block_uses_pinv(self):
        """Singular nuisance block should fall back to pseudo-inverse without crashing."""
        fisher = np.diag([5.0, 0.0, 4.0]).astype(np.float64)
        result = FisherResult(
            matrix=fisher,
            parameters=(
                _parameter("A_s", 2.1, "cosmology"),
                _parameter("b_g", 1.5, "bias"),
                _parameter("n_s", 0.96, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        with pytest.warns(RuntimeWarning, match="nuisance block solve failed"):
            marginalized = result.marginalize_bias_parameters(method="schur")

        np.testing.assert_allclose(marginalized.matrix, np.diag([5.0, 4.0]))
        assert [parameter.name for parameter in marginalized.parameters] == [
            "A_s",
            "n_s",
        ]

    def test_marginalize_bias_parameters_covariance_matches_covariance_subblock(self):
        """Default covariance marginalization should match the covariance sub-block exactly."""
        fisher = np.array(
            [
                [5.0, 4.8, 0.3, 0.2],
                [4.8, 5.0, 0.25, 0.1],
                [0.3, 0.25, 2.0, 1.7],
                [0.2, 0.1, 1.7, 2.0],
            ],
            dtype=np.float64,
        )
        result = FisherResult(
            matrix=fisher,
            parameters=(
                _parameter("A_s", 2.1, "cosmology"),
                _parameter("b_g", 1.5, "bias"),
                _parameter("n_s", 0.96, "cosmology"),
                _parameter("b_bbh", 2.0, "bias"),
            ),
            ells=np.arange(2, 10),
        )

        marginalized = result.marginalize_bias_parameters()
        expected_cov = _cosmology_covariance_subblock(result)
        got_cov = marginalized.covariance()

        np.testing.assert_allclose(got_cov, expected_cov, rtol=1e-10, atol=1e-12)

    def test_marginalize_bias_parameters_invalid_method_raises(self):
        """Unknown marginalization methods should raise ValueError."""
        result = FisherResult(
            matrix=np.array([[4.0, 1.0], [1.0, 3.0]]),
            parameters=(
                _parameter("h", 0.67, "cosmology"),
                _parameter("b_g", 1.5, "bias"),
            ),
            ells=np.arange(2, 10),
        )

        with pytest.raises(ValueError, match="Unknown marginalization method"):
            result.marginalize_bias_parameters(method="invalid")  # type: ignore[arg-type]

    def test_marginalize_bias_parameters_no_bias(self):
        """No bias parameters should return an equivalent Fisher result."""
        result = FisherResult(
            matrix=np.array([[4.0, 1.0], [1.0, 3.0]]),
            parameters=(
                _parameter("h", 0.67, "cosmology"),
                _parameter("n_s", 0.96, "cosmology"),
            ),
            ells=np.arange(2, 10),
        )

        marginalized = result.marginalize_bias_parameters()
        np.testing.assert_allclose(marginalized.matrix, result.matrix)
        assert [parameter.name for parameter in marginalized.parameters] == ["h", "n_s"]

    def test_marginalize_bias_parameters_all_bias_raises(self):
        """Marginalizing all parameters should raise ValueError."""
        result = FisherResult(
            matrix=np.array([[2.0]]),
            parameters=(_parameter("b_g", 1.5, "bias"),),
            ells=np.arange(2, 6),
        )

        with pytest.raises(ValueError, match="Cannot marginalize over all parameters"):
            result.marginalize_bias_parameters()


class TestCosmologyParamsPerturbation:
    """Tests for CosmologyParams.with_perturbed_parameter."""

    def test_relative_perturbation(self, cosmology_params: CosmologyParams):
        """Test relative perturbation."""
        delta = 0.01  # 1%
        perturbed = cosmology_params.with_perturbed_parameter("h", delta, relative=True)

        expected_h = cosmology_params.h.value * (1 + delta)
        assert perturbed.h.value == pytest.approx(expected_h)

        # Other parameters unchanged
        assert perturbed.Omega_b.value == cosmology_params.Omega_b.value
        assert perturbed.Omega_c.value == cosmology_params.Omega_c.value

    def test_absolute_perturbation(self, cosmology_params: CosmologyParams):
        """Test absolute perturbation."""
        delta = 0.05
        perturbed = cosmology_params.with_perturbed_parameter(
            "h", delta, relative=False
        )

        expected_h = cosmology_params.h.value + delta
        assert perturbed.h.value == pytest.approx(expected_h)

    def test_unknown_parameter_raises(self, cosmology_params: CosmologyParams):
        """Unknown parameter should raise AttributeError."""
        with pytest.raises(AttributeError, match="Unknown cosmology parameter"):
            cosmology_params.with_perturbed_parameter("unknown_param", 0.01)

    def test_bounds_respected(self, cosmology_params: CosmologyParams):
        """Perturbation should respect parameter bounds."""
        # h has bounds (0.4, 1.0) by default
        # Try to perturb way below bounds
        perturbed = cosmology_params.with_perturbed_parameter("h", -1.0, relative=False)
        # Should be clipped to lower bound
        assert perturbed.h.value >= 0.4


class TestParameterListWithActive:
    """Tests for ParameterList.with_active method."""

    def test_with_active_returns_copy(self, cosmology_params: CosmologyParams):
        """with_active should return a new instance, not mutate."""
        param_list = ParameterList(cosmology_params=cosmology_params)
        new_list = param_list.with_active(["h", "n_s"])

        # Original should be unchanged
        assert not cosmology_params.h.is_active
        assert not cosmology_params.n_s.is_active

        # New list should have active params
        assert new_list.cosmology_params.h.is_active
        assert new_list.cosmology_params.n_s.is_active

    def test_with_active_correct_params(self, cosmology_params: CosmologyParams):
        """with_active should mark exactly the specified params."""
        param_list = ParameterList(cosmology_params=cosmology_params)
        new_list = param_list.with_active(["h", "Omega_c"])

        active = new_list.active_params()
        active_names = [p.name for p in active]

        assert "h" in active_names
        assert "Omega_c" in active_names
        assert len(active_names) == 2

    def test_with_active_unknown_param_raises(self, cosmology_params: CosmologyParams):
        """Unknown parameter should raise ValueError."""
        param_list = ParameterList(cosmology_params=cosmology_params)

        with pytest.raises(ValueError, match="Unknown parameters"):
            param_list.with_active(["h", "unknown_param"])

    def test_with_active_tracer_params(self, cosmology_params: CosmologyParams):
        """with_active should work with tracer parameters."""
        f_NL_param = Parameter(
            name="f_NL",
            value=0.0,
            parameter_type="fnl",
            latex_label=r"$f_{\mathrm{NL}}$",
        )
        param_list = ParameterList(
            cosmology_params=cosmology_params,
            tracer_params=[f_NL_param],
        )

        new_list = param_list.with_active(["h", "f_NL"])
        active = new_list.active_params()
        active_names = [p.name for p in active]

        assert "h" in active_names
        assert "f_NL" in active_names
        assert len(active_names) == 2


class TestComputeFisherAnalysis:
    """Tests for compute_fisher_analysis function."""

    def test_parameter_shape_validation_success(
        self, cosmology_params: CosmologyParams, survey
    ):
        """Test that validation passes when shapes match."""
        n_ell = 20
        n_obs = 2
        n_params = 2

        ells = np.arange(2, n_ell + 2)

        # Create C_ell and derivatives
        rng = np.random.default_rng(42)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        # Create parameter list with 2 active parameters
        param_list = ParameterList(cosmology_params=cosmology_params)
        param_list = param_list.with_active(["h", "Omega_c"])

        # Should not raise
        result = compute_fisher_analysis(
            cl_derivatives=cl_derivatives,
            cl_matrix=cl_matrix,
            ells=ells,
            parameters=param_list,
            observables=_real_observables(survey)[:2],
        )

        assert result.n_params == 2
        assert [parameter.name for parameter in result.parameters] == ["h", "Omega_c"]

    def test_parameter_shape_validation_mismatch(
        self, cosmology_params: CosmologyParams
    ):
        """Test that validation raises ValueError when shapes don't match."""
        n_ell = 20
        n_obs = 2
        n_params_derivatives = 3  # Wrong number!

        ells = np.arange(2, n_ell + 2)

        # Create C_ell and derivatives with WRONG shape
        rng = np.random.default_rng(42)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        # 3 parameters in derivatives
        cl_derivatives = np.zeros((n_params_derivatives, n_ell, n_obs, n_obs))
        for i in range(n_params_derivatives):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        # But only 2 active parameters in param_list
        param_list = ParameterList(cosmology_params=cosmology_params)
        param_list = param_list.with_active(["h", "Omega_c"])

        # Should raise ValueError with clear message
        with pytest.raises(ValueError, match="Shape mismatch"):
            compute_fisher_analysis(
                cl_derivatives=cl_derivatives,
                cl_matrix=cl_matrix,
                ells=ells,
                parameters=param_list,
                observables=_dummy_observables(2),
            )

    def test_error_message_contains_parameter_info(
        self, cosmology_params: CosmologyParams
    ):
        """Test that error message includes helpful parameter information."""
        n_ell = 20
        n_obs = 2

        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(42)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        # 3 parameters in derivatives
        cl_derivatives = np.zeros((3, n_ell, n_obs, n_obs))

        # 2 active parameters
        param_list = ParameterList(cosmology_params=cosmology_params)
        param_list = param_list.with_active(["h", "n_s"])

        # Check error message contains parameter names
        with pytest.raises(ValueError) as exc_info:
            compute_fisher_analysis(
                cl_derivatives=cl_derivatives,
                cl_matrix=cl_matrix,
                ells=ells,
                parameters=param_list,
                observables=_dummy_observables(2),
            )

        error_msg = str(exc_info.value)
        assert "3 parameters" in error_msg
        assert "2 active parameters" in error_msg
        assert "h" in error_msg
        assert "n_s" in error_msg

    def test_requires_observables(self, cosmology_params: CosmologyParams):
        """compute_fisher_analysis should require observables."""
        n_ell = 10
        n_obs = 2
        ells = np.arange(2, n_ell + 2)
        cl_matrix = np.repeat(np.eye(n_obs)[None, :, :], n_ell, axis=0)
        cl_derivatives = np.zeros((1, n_ell, n_obs, n_obs))
        param_list = ParameterList(cosmology_params=cosmology_params).with_active(["h"])

        with pytest.raises(ValueError, match="observables are required"):
            compute_fisher_analysis(
                cl_derivatives=cl_derivatives,
                cl_matrix=cl_matrix,
                ells=ells,
                parameters=param_list,
                observables=None,  # type: ignore[arg-type]
            )
