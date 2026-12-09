"""Tests for ``DistanceCounts``, number counts binned in luminosity distance."""

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from conftest import FIDUCIAL, make_cosmology
from cosmograd import Perturbations

import ellx
from ellx import physics

StateFactory = Callable[..., Perturbations]
DistanceFactory = Callable[..., ellx.DistanceCounts]


@pytest.fixture
def ells() -> npt.NDArray:
    return np.arange(2, 40)


@pytest.fixture
def cosmology() -> Callable:
    return make_cosmology


@pytest.fixture
def z() -> npt.NDArray:
    return np.linspace(1e-3, 3.0, 3000)


@pytest.fixture
def dl() -> npt.NDArray:
    """Luminosity-distance grid in Mpc."""
    return np.geomspace(100.0, 3.0e4, 2000)


@pytest.fixture
def chi() -> jax.Array:
    r"""Fine :math:`\chi` grid (Mpc) well past the distance bin."""
    return jnp.asarray(np.linspace(1.0, 8000.0, 40_000))


@pytest.fixture
def state_at(cosmology: Callable) -> StateFactory:
    """Native perturbations at the explicit fiducial with some parameters overridden."""

    def factory(**cosmo: float) -> Perturbations:
        params = {k: jnp.asarray(v) for k, v in {**FIDUCIAL, **cosmo}.items()}
        return cosmology(params)

    return factory


@pytest.fixture
def fiducial_dl_of_z(z: npt.NDArray, state_at: StateFactory) -> npt.NDArray:
    r"""Fiducial :math:`d_L(z) = (1 + z)\chi(z)` on ``z``."""
    return (1.0 + z) * np.asarray(
        state_at().background.comoving_distance(jnp.asarray(z))
    )


@pytest.fixture
def ndl(
    z: npt.NDArray, fiducial_dl_of_z: npt.NDArray
) -> Callable[[npt.NDArray], npt.NDArray]:
    """A bin log-normal in :math:`d_L`, centred on the fiducial :math:`d_L(z = 0.8)`."""
    centre = float(np.interp(0.8, z, fiducial_dl_of_z))

    def fn(dl: npt.NDArray) -> npt.NDArray:
        return np.exp(-0.5 * (np.log(dl / centre) / 0.1) ** 2) / dl

    return fn


@pytest.fixture
def make_distance_tracer(
    dl: npt.NDArray, ndl: Callable[[npt.NDArray], npt.NDArray]
) -> DistanceFactory:
    def factory(label: str = "gw_0", **terms: bool | float) -> ellx.DistanceCounts:
        return ellx.gw_cbc_clustering(
            label, dl, ndl(dl), ellx.bias.Linear(2.0), **terms
        )

    return factory


@pytest.fixture
def redshift_twin(
    z: npt.NDArray,
    fiducial_dl_of_z: npt.NDArray,
    ndl: Callable[[npt.NDArray], npt.NDArray],
) -> ellx.NumberCounts:
    r"""``NumberCounts`` with :math:`n(z) = n(d_L(z))\, dd_L/dz` frozen at the fiducial."""
    nz = ndl(fiducial_dl_of_z) * np.gradient(fiducial_dl_of_z, z)
    return ellx.galaxy_clustering("nc_0", z, nz, ellx.bias.Linear(2.0))


@pytest.fixture
def galaxies(z: npt.NDArray) -> ellx.NumberCounts:
    return ellx.galaxy_clustering(
        "g_0", z, np.exp(-0.5 * ((z - 0.8) / 0.05) ** 2), ellx.bias.Linear(1.5)
    )


@pytest.fixture
def model(
    ells: npt.NDArray,
    cosmology: Callable,
    galaxies: ellx.NumberCounts,
    make_distance_tracer: DistanceFactory,
    redshift_twin: ellx.NumberCounts,
) -> ellx.Model:
    """Galaxies, the distance tracer and its fiducial redshift-space twin."""
    return ellx.Model(
        [galaxies, make_distance_tracer(), redshift_twin],
        ells,
        cosmology,
        ellx.Limber(n_chi=2048, zmax=3.0),
        fiducial=FIDUCIAL,
    )


@pytest.mark.parametrize(
    ("distance_pair", "twin_pair"),
    [
        (("gw_0", "gw_0"), ("nc_0", "nc_0")),
        (("g_0", "gw_0"), ("g_0", "nc_0")),
    ],
    ids=["auto", "cross"],
)
def test_distance_counts_cl_at_fiducial_matches_redshift_twin(
    model: ellx.Model, distance_pair: tuple[str, str], twin_pair: tuple[str, str]
) -> None:
    cl = jax.jit(model.cl)(model.default_params())
    np.testing.assert_allclose(cl[distance_pair], cl[twin_pair], rtol=2e-3)


@pytest.mark.parametrize("h", [0.64, 0.6736, 0.71])
def test_distance_counts_selection_any_h_integrates_to_one(
    h: float,
    chi: jax.Array,
    state_at: StateFactory,
    make_distance_tracer: DistanceFactory,
) -> None:
    cosmology = state_at(h=h)
    sel = make_distance_tracer().selection(
        chi, cosmology.background.redshift_at_comoving_distance(chi), cosmology
    )
    assert float(jnp.trapezoid(sel, chi)) == pytest.approx(1.0, rel=1e-3)


def test_distance_counts_selection_lower_h_moves_window_outward(
    chi: jax.Array, state_at: StateFactory, make_distance_tracer: DistanceFactory
) -> None:
    r"""A fixed :math:`d_L` sits at a larger :math:`\chi` for smaller :math:`h`."""
    tracer = make_distance_tracer()

    def mean_chi(h: float) -> float:
        cosmology = state_at(h=h)
        sel = tracer.selection(
            chi, cosmology.background.redshift_at_comoving_distance(chi), cosmology
        )
        return float(jnp.trapezoid(chi * sel, chi) / jnp.trapezoid(sel, chi))

    assert mean_chi(0.64) > mean_chi(0.6736) > mean_chi(0.71)


def test_distance_counts_h_derivative_differs_from_redshift_twin(
    model: ellx.Model,
) -> None:
    """The galaxy cross-spectrum also responds to :math:`h` through the moving window."""

    def cross(p: dict) -> jax.Array:
        cl = model.cl(p)
        return jnp.stack([cl["g_0", "gw_0"], cl["g_0", "nc_0"]])

    jac = jax.jit(jax.jacfwd(cross))(model.default_params())
    d_gw, d_twin = np.asarray(jac["cosmo"]["h"])
    assert np.max(np.abs(d_gw - d_twin)) > 0.1 * np.max(np.abs(d_twin))


def test_distance_counts_h_derivative_is_finite(model: ellx.Model) -> None:
    jac = jax.jit(jax.jacfwd(lambda p: model.cl(p)["g_0", "gw_0"]))(
        model.default_params()
    )
    assert np.all(np.isfinite(np.asarray(jac["cosmo"]["h"])))


def test_model_chi_range_equals_comoving_distances_of_integrator_redshifts(
    ells: npt.NDArray,
    cosmology: Callable,
    state_at: StateFactory,
    galaxies: ellx.NumberCounts,
) -> None:
    model = ellx.Model(
        [galaxies],
        ells,
        cosmology,
        ellx.Limber(zmin=1e-2, zmax=3.0),
        fiducial=FIDUCIAL,
    )
    expected = np.asarray(
        state_at().background.comoving_distance(jnp.asarray([1e-2, 3.0]))
    )
    np.testing.assert_allclose(model.chi_range, expected, rtol=1e-12)


@pytest.mark.parametrize("tracer_name", ["galaxies", "distance"])
def test_model_window_unfinished_at_zmax_raises(
    ells: npt.NDArray,
    cosmology: Callable,
    galaxies: ellx.NumberCounts,
    make_distance_tracer: DistanceFactory,
    tracer_name: str,
) -> None:
    tracers = {"galaxies": galaxies, "distance": make_distance_tracer()}
    with pytest.raises(ValueError, match="raise the integrator's zmax"):
        ellx.Model(
            [tracers[tracer_name]],
            ells,
            cosmology,
            ellx.Limber(zmax=0.9),
            fiducial=FIDUCIAL,
        )


@pytest.mark.parametrize(
    "integrator_cls", [ellx.Limber, ellx.FFTLog], ids=["limber", "fftlog"]
)
def test_distance_counts_with_lds_terms_gives_positive_auto_cl(
    ells: npt.NDArray,
    cosmology: Callable,
    make_distance_tracer: DistanceFactory,
    integrator_cls: type[ellx.Limber] | type[ellx.FFTLog],
) -> None:
    tracer = make_distance_tracer(rsd=True, magnification=0.03, evolution_bias=-1.1)
    integrator = (
        integrator_cls(n_chi=512, n_k=512, zmax=3.0)
        if integrator_cls is ellx.Limber
        else integrator_cls(n_chi=512, zmax=3.0)
    )
    model = ellx.Model(
        [tracer],
        ells,
        cosmology,
        integrator,
        fiducial=FIDUCIAL,
    )
    cl = jax.jit(model.cl)(model.default_params())
    assert np.all(np.asarray(cl["gw_0", "gw_0"]) > 0)


def test_distance_counts_lsd_window_is_negative_where_selection_is_positive(
    chi: jax.Array,
    state_at: StateFactory,
    make_distance_tracer: DistanceFactory,
) -> None:
    cosmology = state_at()
    tracer = make_distance_tracer(rsd=True)
    z_grid = cosmology.background.redshift_at_comoving_distance(chi)
    sel = np.asarray(tracer.selection(chi, z_grid, cosmology))
    lsd = np.asarray(tracer.windows(chi, cosmology, tracer.default_params())["rsd"])
    assert np.all(lsd[sel > 1e-12 * sel.max()] < 0)


def test_distance_counts_lsd_equals_rsd_at_chi_ch_equals_one(
    state_at: StateFactory,
    dl: npt.NDArray,
    ndl: Callable[[npt.NDArray], npt.NDArray],
) -> None:
    r"""At :math:`\chi \mathcal{H} = 1`, :math:`2\gamma = 1` so LSD and RSD windows match."""
    cosmology = state_at()
    bg = cosmology.background
    z_probe = jnp.linspace(0.5, 2.5, 4000)
    chi_probe = bg.comoving_distance(z_probe)
    ch_probe = bg.hubble_parameter(z_probe) / (1.0 + z_probe)
    idx = int(jnp.argmin(jnp.abs(chi_probe * ch_probe - 1.0)))
    chi_cross = jnp.asarray([float(chi_probe[idx])])

    gw = ellx.gw_cbc_clustering("gw", dl, ndl(dl), ellx.bias.Linear(2.0), rsd=True)
    z_cross = bg.redshift_at_comoving_distance(chi_cross)
    sel = gw.selection(chi_cross, z_cross, cosmology)
    w_lsd = gw.windows(chi_cross, cosmology, gw.default_params())["rsd"]
    w_rsd = physics.rsd(
        sel, cosmology.growth_rate(z_cross), cosmology.growth_function(z_cross)
    )
    np.testing.assert_allclose(w_lsd / w_rsd, 1.0, rtol=1e-3)


@pytest.mark.parametrize(
    ("z_center", "expect_lsd_larger"),
    [
        (0.2, False),
        (2.5, True),
    ],
    ids=["low_z_chi_H_lt_1", "high_z_chi_H_gt_1"],
)
def test_distance_counts_lsd_vs_rsd_crossover(
    ells: npt.NDArray,
    cosmology: Callable,
    state_at: StateFactory,
    z: npt.NDArray,
    dl: npt.NDArray,
    fiducial_dl_of_z: npt.NDArray,
    z_center: float,
    expect_lsd_larger: bool,
) -> None:
    r"""LSD is smaller than RSD when :math:`\chi \mathcal{H} < 1` and larger when :math:`\chi \mathcal{H} > 1`."""
    cosmo = state_at()
    dl_center = float(np.interp(z_center, z, fiducial_dl_of_z))
    ndl_vals = np.exp(-0.5 * (np.log(dl / dl_center) / 0.08) ** 2) / dl
    nz_vals = np.interp(fiducial_dl_of_z, dl, ndl_vals) * np.gradient(
        fiducial_dl_of_z, z
    )

    gw = ellx.gw_cbc_clustering(
        "gw", dl, ndl_vals, ellx.bias.Linear(2.0), density=False, rsd=True
    )
    nc = ellx.galaxy_clustering(
        "nc", z, nz_vals, ellx.bias.Linear(2.0), density=False, rsd=True
    )

    chi_pt = cosmo.background.comoving_distance(jnp.asarray([z_center]))
    w_gw = float(np.abs(gw.windows(chi_pt, cosmo, gw.default_params())["rsd"][0]))
    w_nc = float(np.abs(nc.windows(chi_pt, cosmo, nc.default_params())["rsd"][0]))
    assert (w_gw > w_nc) is expect_lsd_larger

    model = ellx.Model(
        [gw, nc],
        ells,
        cosmology,
        ellx.Limber(n_chi=1024, n_k=512, zmax=4.0),
        fiducial=FIDUCIAL,
    )
    cl = jax.jit(model.cl)(model.default_params())
    cl_gw = np.asarray(cl["gw", "gw"])
    cl_nc = np.asarray(cl["nc", "nc"])
    if expect_lsd_larger:
        assert np.all(cl_gw > cl_nc)
    else:
        assert np.all(cl_gw < cl_nc)


def test_distance_counts_lensing_slope_in_s_matches_standard_convergence(
    chi: jax.Array,
    state_at: StateFactory,
    make_distance_tracer: DistanceFactory,
) -> None:
    r"""In :math:`g_{\mathrm{LDS}}`, :math:`\partial W_{\mathrm{mag}} / \partial s = -5 (1+z) D g_{\mathrm{std}} / \chi`."""
    cosmo = state_at()
    tracer = make_distance_tracer(density=False, magnification=0.0)
    z_grid = cosmo.background.redshift_at_comoving_distance(chi)
    sel = tracer.selection(chi, z_grid, cosmo)
    growth = cosmo.growth_function(z_grid)

    w0 = tracer.windows(chi, cosmo, {"s": 0.0, "be": 0.0})["magnification"]
    w1 = tracer.windows(chi, cosmo, {"s": 0.4, "be": 0.0})["magnification"]
    slope = (w1 - w0) / 0.4
    expected = -5.0 * physics.convergence(
        chi, physics.lensing_efficiency(chi, sel), z_grid, growth
    )
    np.testing.assert_allclose(slope, expected, rtol=1e-12, atol=1e-18)


def test_distance_counts_lensing_linearity_and_sign_in_be(
    chi: jax.Array,
    state_at: StateFactory,
    make_distance_tracer: DistanceFactory,
) -> None:
    r"""Evolution bias enters :math:`\beta` as :math:`-\gamma b_e`, reducing the efficiency."""
    cosmo = state_at()
    tracer = make_distance_tracer(density=False, magnification=0.0)
    w0 = tracer.windows(chi, cosmo, {"s": 0.0, "be": 0.0})["magnification"]
    w1 = tracer.windows(chi, cosmo, {"s": 0.0, "be": 1.0})["magnification"]
    w2 = tracer.windows(chi, cosmo, {"s": 0.0, "be": 2.0})["magnification"]
    diff_01 = np.asarray(w1 - w0)
    diff_12 = np.asarray(w2 - w1)
    np.testing.assert_allclose(diff_12, diff_01, rtol=1e-12, atol=1e-18)
    # Strictly negative below the bin support (e.g. chi < 1500 Mpc for z_center=0.8).
    mask = np.asarray(chi) < 1500.0
    assert np.all(diff_01[mask] < 0)


def test_distance_counts_lensing_euclidean_low_z_limit(
    state_at: StateFactory,
) -> None:
    r"""For :math:`z \ll 1` and :math:`s = b_e = 0`, :math:`g_{\mathrm{LDS}}(\chi \ll \chi_s) \to +1`."""
    cosmo = state_at()
    bg = cosmo.background
    z_shell = 0.002
    dl_shell = float(bg.luminosity_distance(z_shell))
    dl_grid = np.geomspace(0.1, 40.0, 2000)
    ndl_grid = np.exp(-0.5 * ((dl_grid - dl_shell) / (0.05 * dl_shell)) ** 2)
    tracer = ellx.gw_cbc_clustering(
        "gw", dl_grid, ndl_grid, ellx.bias.Linear(1.0), density=False, magnification=0.0
    )

    chi_grid = jnp.asarray(np.linspace(0.05, 30.0, 4000))
    z_grid = bg.redshift_at_comoving_distance(chi_grid)
    sel = tracer.selection(chi_grid, z_grid, cosmo)
    w_mag = tracer.windows(chi_grid, cosmo, {"s": 0.0, "be": 0.0})["magnification"]
    # Invert convergence: g_LDS = chi * W_mag / ((1 + z) * D).
    g_lds = chi_grid * w_mag / ((1.0 + z_grid) * cosmo.growth_function(z_grid))
    g_std = physics.lensing_efficiency(chi_grid, sel)
    # At chi << chi_shell, g_std -> 1 and g_lds -> +1 (vs -2 * g_std in redshift space).
    np.testing.assert_allclose(g_lds[0], 1.0, rtol=0.02)
    np.testing.assert_allclose(g_lds[0] / g_std[0], 1.0, rtol=0.02)


@pytest.mark.parametrize("z_source", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("lens_fraction", [0.0, 0.5], ids=["near_observer", "halfway"])
def test_distance_counts_lensing_thin_shell_matches_fonseca_coefficients(
    z_source: float, lens_fraction: float, state_at: StateFactory
) -> None:
    r"""A source shell reduces :math:`g_{\mathrm{LDS}}` to its coefficients at :math:`\chi_s`.

    The expected value uses the bracketed form of :math:`\beta` (Fonseca et al.
    2023) and the matter-only :math:`\mathcal{H}'/\mathcal{H}^2 = 1 - 3\Omega_m(z)/2`.
    """
    cosmo = state_at()
    bg = cosmo.background
    chi_source = float(bg.comoving_distance(z_source))
    dl_source = (1.0 + z_source) * chi_source
    dl_shell = np.linspace(0.9 * dl_source, 1.1 * dl_source, 4000)
    ndl_shell = np.exp(-0.5 * ((dl_shell - dl_source) / (0.01 * dl_source)) ** 2)
    tracer = ellx.gw_cbc_clustering(
        "gw",
        dl_shell,
        ndl_shell,
        ellx.bias.Linear(1.0),
        density=False,
        magnification=0.0,
    )
    s, be = 0.2, -1.5
    chi_grid = jnp.linspace(1.0, 1.3 * chi_source, 60_000)
    z_grid = bg.redshift_at_comoving_distance(chi_grid)
    window = tracer.windows(chi_grid, cosmo, {"s": s, "be": be})["magnification"]
    g_lds = chi_grid * window / ((1.0 + z_grid) * cosmo.growth_function(z_grid))

    x = chi_source * float(bg.hubble_parameter(z_source)) / (1.0 + z_source)
    gamma = x / (1.0 + x)
    hubble_prime_ratio = 1.0 - 1.5 * float(bg.matter_density_parameter(z_source))
    beta = (
        1.0
        - 5.0 * s
        + gamma * (2.0 / x + gamma * (hubble_prime_ratio - 1.0 / x) - 1.0 - be)
    )
    chi_lens = max(lens_fraction * chi_source, 1.0)
    ratio = chi_lens / chi_source
    expected = (1.0 - ratio) * (beta - 2.0) + ratio * (1.0 - gamma)
    np.testing.assert_allclose(
        jnp.interp(chi_lens, chi_grid, g_lds), expected, rtol=5e-3
    )


def test_distance_counts_rsd_is_suppressed_for_a_broad_bin(
    cosmology: Callable, state_at: StateFactory, dl: npt.NDArray
) -> None:
    r""":math:`j_\ell''` cancels along a broad window, so RSD is far below density."""
    centre = float(state_at().background.luminosity_distance(1.0))
    ndl_broad = np.exp(-0.5 * (np.log(dl / centre) / 0.3) ** 2) / dl
    tracers = [
        ellx.gw_cbc_clustering("density", dl, ndl_broad, ellx.bias.Linear(2.0)),
        ellx.gw_cbc_clustering(
            "rsd", dl, ndl_broad, ellx.bias.Linear(2.0), density=False, rsd=True
        ),
    ]
    model = ellx.Model(
        tracers,
        np.arange(100, 110),
        cosmology,
        ellx.Limber(n_chi=1024, zmax=5.0),
        fiducial=FIDUCIAL,
    )
    cl = jax.jit(model.cl)(model.default_params())
    assert np.all(np.asarray(cl["rsd", "rsd"] / cl["density", "density"]) < 0.02)


def test_distance_counts_lensing_nonzero_at_zero_biases_and_differs_from_redshift_twin(
    ells: npt.NDArray,
    cosmology: Callable,
    z: npt.NDArray,
    fiducial_dl_of_z: npt.NDArray,
    dl: npt.NDArray,
    ndl: Callable[[npt.NDArray], npt.NDArray],
) -> None:
    """LDS lensing is non-zero even at :math:`s = b_e = 0` and differs from redshift-space magnification."""
    gw = ellx.gw_cbc_clustering(
        "gw", dl, ndl(dl), ellx.bias.Linear(2.0), density=False, magnification=0.0
    )
    nz = ndl(fiducial_dl_of_z) * np.gradient(fiducial_dl_of_z, z)
    nc = ellx.galaxy_clustering(
        "nc", z, nz, ellx.bias.Linear(2.0), density=False, magnification=0.0
    )
    model = ellx.Model(
        [gw, nc],
        ells,
        cosmology,
        ellx.Limber(n_chi=1024, n_k=512, zmax=3.0),
        fiducial=FIDUCIAL,
    )
    cl = jax.jit(model.cl)(model.default_params())
    cl_gw = np.asarray(cl["gw", "gw"])
    cl_nc = np.asarray(cl["nc", "nc"])
    assert np.all(cl_gw > 0)
    assert np.max(np.abs(cl_gw - cl_nc)) > 0.5 * np.max(cl_nc)


def test_distance_counts_limber_and_fftlog_agree_at_high_ell(
    cosmology: Callable,
    make_distance_tracer: DistanceFactory,
) -> None:
    ells_hi = np.arange(80, 100)
    tracer = make_distance_tracer(rsd=True, magnification=0.03, evolution_bias=-1.1)
    m_lim = ellx.Model(
        [tracer],
        ells_hi,
        cosmology,
        ellx.Limber(n_chi=1024, n_k=512, zmax=3.0),
        fiducial=FIDUCIAL,
    )
    m_fft = ellx.Model(
        [tracer],
        ells_hi,
        cosmology,
        ellx.FFTLog(n_chi=1024, zmax=3.0),
        fiducial=FIDUCIAL,
    )
    p = m_lim.default_params()
    cl_lim = np.asarray(jax.jit(m_lim.cl)(p)["gw_0", "gw_0"])
    cl_fft = np.asarray(jax.jit(m_fft.cl)(p)["gw_0", "gw_0"])
    np.testing.assert_allclose(cl_lim, cl_fft, rtol=1e-2)

    slots = jax.jit(m_fft.cl_slots)(p)
    summed = np.sum(np.asarray(slots.signal), axis=(1, 2))
    np.testing.assert_allclose(summed, cl_fft, rtol=1e-12)


@pytest.mark.parametrize(
    "integrator_cls", [ellx.Limber, ellx.FFTLog], ids=["limber", "fftlog"]
)
def test_distance_counts_lds_derivatives_match_fwd_and_rev(
    cosmology: Callable,
    make_distance_tracer: DistanceFactory,
    integrator_cls: type[ellx.Limber] | type[ellx.FFTLog],
) -> None:
    ells_sub = np.array([10, 20, 30])
    tracer = make_distance_tracer(rsd=True, magnification=0.03, evolution_bias=-1.1)
    integrator = (
        integrator_cls(n_chi=512, n_k=512, zmax=3.0)
        if integrator_cls is ellx.Limber
        else integrator_cls(n_chi=512, zmax=3.0)
    )
    model = ellx.Model([tracer], ells_sub, cosmology, integrator, fiducial=FIDUCIAL)
    params = model.default_params()

    def total_sum(p: dict) -> jax.Array:
        return jnp.sum(model.cl(p).signal)

    g_fwd = jax.jit(jax.jacfwd(total_sum))(params)
    g_rev = jax.jit(jax.grad(total_sum))(params)
    for k in ("h", "omega_cdm"):
        v_fwd = float(g_fwd["cosmo"][k])
        v_rev = float(g_rev["cosmo"][k])
        assert np.isfinite(v_fwd) and v_fwd != 0.0
        np.testing.assert_allclose(v_fwd, v_rev, rtol=1e-6)
    for k in ("b", "s", "be"):
        v_fwd = float(g_fwd["tracers"]["gw_0"][k])
        v_rev = float(g_rev["tracers"]["gw_0"][k])
        assert np.isfinite(v_fwd) and v_fwd != 0.0
        np.testing.assert_allclose(v_fwd, v_rev, rtol=1e-6)


@pytest.mark.parametrize("name", ["h", "omega_cdm"])
@pytest.mark.parametrize(
    "terms",
    [{"rsd": True}, {"magnification": 0.03}],
    ids=["rsd", "magnification"],
)
def test_distance_counts_lds_cosmology_derivative_matches_finite_difference(
    cosmology: Callable,
    make_distance_tracer: DistanceFactory,
    terms: dict,
    name: str,
) -> None:
    tracer = make_distance_tracer(density=False, **terms)
    model = ellx.Model(
        [tracer],
        np.array([10, 20, 30]),
        cosmology,
        ellx.Limber(n_chi=1024, zmax=3.0),
        fiducial=FIDUCIAL,
    )
    params = model.default_params()

    @jax.jit
    def signal(value: jax.Array) -> jax.Array:
        cosmo = {**params["cosmo"], name: value}
        return model.cl({**params, "cosmo": cosmo}).signal[:, 0, 0]

    value, step = params["cosmo"][name], 1e-4
    np.testing.assert_allclose(
        jax.jit(jax.jacfwd(signal))(value),
        (signal(value + step) - signal(value - step)) / (2.0 * step),
        rtol=1e-4,
    )


def test_gw_cbc_clustering_area_deg2_damps_signal_only(
    ells: npt.NDArray,
    cosmology: Callable,
    galaxies: ellx.NumberCounts,
    dl: npt.NDArray,
    ndl: Callable[[npt.NDArray], npt.NDArray],
) -> None:
    noise = ellx.noise.Shot(n_bar=1e5)
    undamped = ellx.gw_cbc_clustering(
        "u", dl, ndl(dl), ellx.bias.Linear(2.0), noise=noise
    )
    damped = ellx.gw_cbc_clustering(
        "d", dl, ndl(dl), ellx.bias.Linear(2.0), noise=noise, area_deg2=25.0
    )
    model = ellx.Model(
        [galaxies, undamped, damped],
        ells,
        cosmology,
        ellx.Limber(n_chi=1024, zmax=3.0),
        fiducial=FIDUCIAL,
    )
    cl = jax.jit(model.cl)(model.default_params())
    damping = np.asarray(
        jax.vmap(
            lambda ell: damped.ell_factors(ell, damped.default_params())["density"]
        )(jnp.asarray(ells))
    )
    i_g, i_u, i_d = (model.labels.index(k) for k in ("g_0", "u", "d"))
    np.testing.assert_allclose(
        cl.signal[:, i_d, i_d], cl.signal[:, i_u, i_u] * damping**2
    )
    np.testing.assert_allclose(cl.signal[:, i_g, i_d], cl.signal[:, i_g, i_u] * damping)
    np.testing.assert_array_equal(cl.noise[:, i_d], cl.noise[:, i_u])
