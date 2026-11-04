"""Notebook-local LSST/BBH physics, differentiation and export regression checks."""

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
xr = pytest.importorskip("xarray")
pytest.importorskip("pandas")
pytest.importorskip("fimx")

SPEC = importlib.util.spec_from_file_location(
    "lsst_bbh_v1",
    Path(__file__).resolve().parents[1] / "notebooks/fisher_3x2pt_bbh_fnl.py",
)
nb = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = nb
SPEC.loader.exec_module(nb)


@pytest.mark.parametrize("setup,n_gw,upper", [(1, 3, 29), (2, 12, 59), (3, 19, 89)])
def test_forecast_round_trip(tmp_path, monkeypatch, setup, n_gw, upper):
    calls = []
    original = nb.ct.jacobian

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(nb.ct, "jacobian", counted)
    directory = tmp_path / f"setup{setup}"
    result = nb.run(
        nb.Settings(
            setup=setup,
            n_z=512,
            n_chi=256,
            n_k=64,
            validation_ell_max=60,
            output_dir=str(directory),
            make_plots=setup == 3,
            fNL=10.0 if setup == 2 else 0.0,
        )
    )
    assert len(calls) == 1
    work, cl = result["work"], result["cl"]
    bins = work["bins"]
    assert len(cl.labels) == 15 + n_gw
    assert len(bins[bins.group == "bbh"]) == n_gw
    assert np.isclose(bins[bins.group == "g"].n_arcmin2.sum(), 35.7)
    assert np.isclose(bins[bins.group == "shear"].n_arcmin2.sum(), 27.0)
    np.testing.assert_allclose(bins.n_sr, bins.n_arcmin2 * (180 * 60 / np.pi) ** 2)
    for row in bins.itertuples(index=False):
        sky = 1.0 if row.group == "bbh" else work["settings"].f_sky_lsst
        assert np.isclose(row.N_bin, row.n_sr * 4 * np.pi * sky)
    for group, windows in work["windows"].items():
        np.testing.assert_allclose(
            np.trapezoid(windows, work["z"], axis=1), 1.0, atol=2e-14
        )
        assert np.min(windows) >= 0
        for i, _ in enumerate(windows):
            label = f"{group}[{i}]"
            row = bins.loc[label]
            noise = (0.26**2 if group == "shear" else 1) / row.n_sr
            np.testing.assert_allclose(cl.noise[:, cl.labels.index(label)], noise)
    ell = np.arange(2, 784)
    mask = np.asarray(work["covariance"].pair_mask(ell, cl.labels))
    for a, label in enumerate(cl.labels):
        row = bins.loc[label]
        np.testing.assert_array_equal(
            mask[:, a, a], (ell >= row.ell_min) & (ell <= row.ell_max)
        )
        for b, other in enumerate(cl.labels):
            r = bins.loc[other]
            np.testing.assert_array_equal(
                mask[:, a, b],
                (ell >= max(row.ell_min, r.ell_min))
                & (ell <= min(row.ell_max, r.ell_max)),
            )
    assert bins.loc["g[9]", "ell_max"] == 783
    assert bins.loc["bbh[0]", "ell_max"] == upper
    if setup == 3:
        assert bins.loc["bbh[18]", "ell_max"] == 56
    for label, matrix in result["matrices"].items():
        assert matrix.shape == (
            (6, 6)
            if label.endswith("bias_fixed")
            else (
                (16, 16)
                if label.startswith(("LSST", "gg"))
                else (6 + n_gw, 6 + n_gw)
                if label.startswith("GW")
                else (16 + n_gw, 16 + n_gw)
            )
        )
        assert not any(name.startswith("bphi") for name in matrix.row.values)
        assert np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, matrix.T, rtol=1e-10, atol=1e-7)
        with xr.open_dataset(directory / f"{directory.name}_{label}.nc") as saved:
            np.testing.assert_allclose(saved.fisher, matrix)
            assert saved.row.values.tolist() == matrix.row.values.tolist()
            if result["covariances"][label] is not None:
                np.testing.assert_allclose(
                    saved.covariance, result["covariances"][label]
                )
                assert np.isfinite(saved.covariance).all()
    gg = result["full"]["gg"]
    lsst = result["full"]["LSST"]
    assert gg.row.values.tolist() == lsst.row.values.tolist()
    assert not np.allclose(gg.values, lsst.values)
    assert result["full"]["joint"].shape == (26 + 2 * n_gw, 26 + 2 * n_gw)
    with xr.open_dataset(
        directory / f"{directory.name}_joint_full_response.nc"
    ) as saved:
        assert "covariance" not in saved
        np.testing.assert_allclose(saved.fisher, result["full"]["joint"])
    with h5py.File(directory / "results.h5") as saved:
        np.testing.assert_allclose(saved["cl_signal"], cl.signal)
        assert saved["labels"].asstr()[:].tolist() == list(cl.labels)
        np.testing.assert_array_equal(
            saved["pair_mask"], work["covariance"].pair_mask(cl.ells, cl.labels)
        )
    metadata = json.loads((directory / "metadata.json").read_text())
    assert len(metadata["diagnostics"]) == 8
    assert metadata["limitations"]
    if setup == 3:
        assert len(list(directory.glob("*.png"))) == 4
    # Fisher-disabled path must not differentiate or leave matrices in memory.
    no_fisher = nb.run(
        replace(
            work["settings"],
            fisher=False,
            make_plots=False,
            output_dir=str(tmp_path / f"no_fisher{setup}"),
        )
    )
    assert len(calls) == 1
    assert not no_fisher["matrices"]
    jax.clear_caches()


def test_independent_responses_and_derivatives():
    work = nb.build_forecast(
        nb.Settings(setup=1, n_z=512, n_chi=256, n_k=64, validation_ell_max=60)
    )
    theta, reparam, model = work["theta"], work["reparam"], work["model"]
    shifted = {**theta, "b_g": theta["b_g"] + 0.2}
    np.testing.assert_array_equal(
        reparam(theta)["tracers"]["g"][0]["terms"]["png"]["bphi"],
        reparam(shifted)["tracers"]["g"][0]["terms"]["png"]["bphi"],
    )
    # Evaluate informative auto and cross spectra, including the low-ell PNG tail.
    ig, ib, ish = [model.labels.index(x) for x in ("g[2]", "bbh[0]", "shear[4]")]

    def values(th):
        signal = model.cl(reparam(th)).signal
        return jnp.stack([signal[:, ig, ig], signal[:, ib, ib], signal[:, ig, ish]])

    fn = jax.jit(values)
    jvp_fn = jax.jit(lambda t, d: jax.jvp(values, (t,), (d,))[1])
    for key, subkey, step in [
        ("cosmo", "h", 1e-6),
        ("cosmo", "Omega_b", 1e-6),
        ("cosmo", "ln1e9As", 1e-4),
        ("cosmo", "Omega_c", 1e-6),
        ("cosmo", "n_s", 1e-4),
        ("cosmo", "fNL", 0.01),
        ("b_g", 2, 1e-4),
        ("b_bbh", 0, 1e-4),
    ]:
        direction = jax.tree.map(jnp.zeros_like, theta)
        if key == "cosmo":
            direction[key][subkey] = jnp.ones_like(theta[key][subkey])
        else:
            direction[key] = direction[key].at[subkey].set(1.0)
        autodiff = jvp_fn(theta, direction)
        plus = jax.tree.map(lambda t, d: t + step * d, theta, direction)
        minus = jax.tree.map(lambda t, d: t - step * d, theta, direction)
        finite = (fn(plus) - fn(minus)) / (2 * step)
        scale = np.max(np.abs(autodiff))
        assert scale > 0
        np.testing.assert_allclose(
            autodiff, finite, rtol=2e-3, atol=scale * 2e-5, err_msg=f"{key}.{subkey}"
        )
    away = {**theta, "cosmo": {**theta["cosmo"], "fNL": jnp.asarray(10.0)}}
    for population, index in (("g", 2), ("bbh", 0)):
        direction = jax.tree.map(jnp.zeros_like, theta)
        direction[f"bphi_{population}"] = (
            direction[f"bphi_{population}"].at[index].set(1.0)
        )
        np.testing.assert_array_equal(jvp_fn(theta, direction), 0.0)
        assert np.max(np.abs(jvp_fn(away, direction))) > 0
    # At nonzero fNL the fNL/response scaling degeneracy remains exact.
    scale_direction = jax.tree.map(jnp.zeros_like, away)
    scale_direction["cosmo"]["fNL"] = away["cosmo"]["fNL"]
    for group in ("g", "bbh"):
        scale_direction[f"bphi_{group}"] = -away[f"bphi_{group}"]
    null = jax.jit(lambda t: jax.jvp(values, (t,), (scale_direction,))[1])(away)
    np.testing.assert_allclose(null, 0, atol=1e-18)
    jax.clear_caches()


def test_failed_inversion_has_no_fallback():
    matrix = nb.ct.to_fimx(jnp.array([[1.0, 1.0], [1.0, 1.0]]), ("a", "b"))
    cov, diagnostics = nb.invert(matrix)
    assert cov is None
    assert diagnostics["status"] == "failed"


def test_linear_ccl_and_projection_convergence():
    """Match P(k,z) and windows, then compare projection and refine quadrature."""
    ccl = pytest.importorskip("pyccl")
    settings = nb.Settings(n_z=4096, n_chi=2048, n_k=128)
    work = nb.build_forecast(settings)
    model = work["model"]
    params = work["reparam"](work["theta"])
    fid = params["cosmo"]
    state = model.cosmology(fid, nb.ct.Grids.background_only())
    ccl_cosmo = ccl.Cosmology(
        Omega_c=settings.Omega_c,
        Omega_b=settings.Omega_b,
        h=settings.h,
        n_s=settings.n_s,
        A_s=work["calibration"]["A_s"],
        Neff=3.044,
        m_nu=0.0,
        transfer_function="boltzmann_camb",
        matter_power_spectrum="linear",
    )
    k = np.geomspace(1e-6, 100.0, 8192)
    a = np.linspace(0.1, 1.0, 256)
    pk0 = (
        np.asarray(state.T_delta(k)) ** 2
        * np.asarray(state.primordial(k))
        * 2
        * np.pi**2
        / k**3
    )
    pk = ccl.Pk2D(
        a_arr=a,
        lk_arr=np.log(k),
        pk_arr=np.log(np.asarray(state.D(1 / a - 1))[:, None] ** 2 * pk0),
        is_logp=True,
    )
    selected = {
        "g": [model.tracers["g"][2]],
        "bbh": [model.tracers["bbh"][6]],
        "shear": [model.tracers["shear"][4]],
    }
    references = {}
    for group, tracers in selected.items():
        tracer = tracers[0]
        if group == "shear":
            references[group] = ccl.WeakLensingTracer(
                ccl_cosmo, dndz=(tracer.z, tracer.nz), n_samples=4096
            )
        else:
            bias = float(work["theta"][f"b_{group}"][2 if group == "g" else 6])
            references[group] = ccl.NumberCountsTracer(
                ccl_cosmo,
                has_rsd=False,
                dndz=(tracer.z, tracer.nz),
                bias=(tracer.z, np.full_like(tracer.z, bias)),
            )
    ell = np.array([10, 50, 100, 300, 700])
    pairs = [
        ("g", "g"),
        ("bbh", "bbh"),
        ("g", "shear"),
        ("shear", "shear"),
        ("bbh", "shear"),
    ]
    projected = []
    for n_chi in (512, 1024, 2048):
        small = nb.ct.Model(
            selected, ell, model.cosmology, nb.ct.Limber(n_chi=n_chi), fiducial=fid
        )
        p = small.default_params()
        p["cosmo"] = fid
        cl = jax.jit(small.cl)(p)
        projected.append(
            np.stack(
                [
                    np.asarray(cl.signal)[
                        :, cl.labels.index(f"{g}[0]"), cl.labels.index(f"{h}[0]")
                    ]
                    for g, h in pairs
                ]
            )
        )
    reference = np.stack(
        [
            ccl.angular_cl(
                ccl_cosmo, references[g], references[h], ell, p_of_k_a=pk, l_limber=-1
            )
            for g, h in pairs
        ]
    )
    print("\nCCL relative residuals:", (projected[-1] / reference - 1).tolist())
    print("Quadrature 1024->2048:", (projected[-1] / projected[-2] - 1).tolist())
    np.testing.assert_allclose(projected[-1], reference, rtol=0.01, atol=0.0)
    np.testing.assert_allclose(projected[-1], projected[-2], rtol=0.005, atol=0.0)
    coarse = nb.build_forecast(replace(settings, n_z=2048))
    coarse_model = coarse["model"]
    coarse_selected = {
        "g": [coarse_model.tracers["g"][2]],
        "bbh": [coarse_model.tracers["bbh"][6]],
        "shear": [coarse_model.tracers["shear"][4]],
    }
    small = nb.ct.Model(
        coarse_selected,
        ell,
        coarse_model.cosmology,
        nb.ct.Limber(n_chi=2048),
        fiducial=fid,
    )
    p = small.default_params()
    p["cosmo"] = fid
    cl = jax.jit(small.cl)(p)
    coarse_spectra = np.stack(
        [
            np.asarray(cl.signal)[
                :, cl.labels.index(f"{g}[0]"), cl.labels.index(f"{h}[0]")
            ]
            for g, h in pairs
        ]
    )
    print("Window grid 2048->4096:", (projected[-1] / coarse_spectra - 1).tolist())
    np.testing.assert_allclose(projected[-1], coarse_spectra, rtol=0.005, atol=0.0)
    jax.clear_caches()


@pytest.mark.parametrize("integrator", ["limber", "fftlog"])
def test_optional_count_extensions(integrator):
    work = nb.build_forecast(
        nb.Settings(
            setup=1,
            n_z=256,
            n_chi=128,
            n_k=64,
            integrator=integrator,
            include_rsd=True,
            include_magnification=True,
            apply_damping=True,
            validation_ell_max=60,
        )
    )
    original = work["model"]
    model = nb.ct.Model(
        original.tracers,
        np.array([5, 20]),
        original.cosmology,
        original.integrator,
        fiducial=original.fiducial,
    )
    cl = jax.jit(model.cl)(work["reparam"](work["theta"]))
    assert np.isfinite(cl.signal).all()
    np.testing.assert_allclose(cl.signal, np.swapaxes(cl.signal, 1, 2), atol=1e-14)
    jax.clear_caches()
