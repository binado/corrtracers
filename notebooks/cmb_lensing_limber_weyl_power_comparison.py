# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
# ---

# %%
import camb
import camb.model as model
import matplotlib.pyplot as plt
import numpy as np

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology
from corrtracers.integrator import LimberSourceTermIntegrator
from corrtracers.kernel import CMBLensingKernel
from corrtracers.observables import CMBLensing
from corrtracers.params import CosmologyParams
from corrtracers.surveys import CMBLensingSurvey

# %%
lmax = 2000
npoints = 1024
nonlinear = False
lens_potential_accuracy = 4

ells = np.arange(2, lmax)
k = np.geomspace(1e-3, 100.0, npoints)
z = np.geomspace(1e-3, 1100.0, npoints)

cosmology_params = CosmologyParams.from_values(
    h=0.7,
    Omega_b=0.05,
    Omega_c=0.25,
    A_s=2e-9,
    n_s=0.96,
)
cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=z[0],
    zmax=z[-1],
    kmax=k[-1],
    lmax=ells[-1],
    npoints=npoints,
    matter_power_spectrum="nonlinear" if nonlinear else "linear",
)

baseline_pars = cosmology.camb_params.copy()
baseline_pars.set_for_lmax(
    lmax,
    lens_potential_accuracy=lens_potential_accuracy,
    nonlinear=nonlinear,
)
baseline_results = camb.get_results(baseline_pars)


# %%
noise = np.zeros_like(ells, dtype=float)
cmb_survey = CMBLensingSurvey("TEST_CMB", ells, noise)
kernel = CMBLensingKernel(z_star=cosmology.z_star)
observable = CMBLensing(
    cmb_survey,
    kernels=[kernel],
    zmin=1e-3,
    npoints=npoints,
)

angular_cl_limber = AngularClIntegrator(
    [observable],
    ells,
    k,
    cosmology,
    integrator=LimberSourceTermIntegrator(),
)
cl_limber_transfer = angular_cl_limber.angular_cl_matrix(include_noise=False)[:, 0, 0]


# %%
zs = np.geomspace(1e-3, cosmology.z_star, npoints)
chis = cosmology.comoving_radial_distance(zs)
dchis = np.gradient(chis)
chistar = cosmology.comoving_radial_distance(cosmology.z_star)

pk_weyl = camb.get_matter_power_interpolator(
    cosmology.camb_params,
    nonlinear=nonlinear,
    hubble_units=False,
    k_hunit=False,
    kmax=k[-1],
    var1=model.Transfer_Weyl,
    var2=model.Transfer_Weyl,
    zmax=zs[-1],
)

win = ((chistar - chis) / (chis**2 * chistar)) ** 2
cl_limber_weyl_power = np.zeros_like(ells, dtype=float)

for iell, ell in enumerate(ells):
    k_limber = (ell + 0.5) / chis
    mask = (k_limber >= 1e-4) & (k_limber < k[-1]) & (chis < chistar)
    integrand = np.zeros_like(chis)
    integrand[mask] = (
        pk_weyl.P(zs[mask], k_limber[mask], grid=False)
        * win[mask]
        / k_limber[mask] ** 4
    )
    cl_limber_weyl_power[iell] = np.dot(dchis, integrand)

cl_limber_weyl_power *= (ells * (ells + 1.0)) ** 2


# %%
cl_camb = 0.5 * np.pi * baseline_results.get_lens_potential_cls(ells[-1])[ells[0] :, 0]


# %%
def relative_residual(values: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    return values / baseline - 1.0


residual_transfer = relative_residual(cl_limber_transfer, cl_camb)
residual_weyl_power = relative_residual(cl_limber_weyl_power, cl_camb)
residual_transfer_vs_weyl = relative_residual(cl_limber_transfer, cl_limber_weyl_power)


# %%
fig, axes = plt.subplots(
    2,
    1,
    figsize=(8, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1]},
)

axes[0].loglog(ells, cl_camb, label="CAMB lensing cls", lw=2.0)
axes[0].loglog(ells, cl_limber_transfer, label="corrtracers Limber (transfer)", lw=1.5)
axes[0].loglog(
    ells,
    cl_limber_weyl_power,
    label="CAMB tutorial Limber (P_Weyl)",
    lw=1.5,
)
axes[0].set_ylabel(r"$C_\ell^{\kappa\kappa}$")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].semilogx(ells, residual_transfer, label="transfer / CAMB - 1", lw=1.5)
axes[1].semilogx(ells, residual_weyl_power, label="P_Weyl / CAMB - 1", lw=1.5)
axes[1].semilogx(
    ells,
    residual_transfer_vs_weyl,
    label="transfer / P_Weyl - 1",
    lw=1.5,
)
axes[1].axhline(0.0, color="black", lw=1.0, alpha=0.6)
axes[1].set_xlabel(r"$\ell$")
axes[1].set_ylabel("relative residual")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.suptitle(
    "CMB lensing Limber comparison "
    f"({'nonlinear' if nonlinear else 'linear'}, "
    f"lens_potential_accuracy={lens_potential_accuracy})"
)
fig.tight_layout()


# %%
print("cl_camb shape:", cl_camb.shape)
print("cl_limber_transfer shape:", cl_limber_transfer.shape)
print("cl_limber_weyl_power shape:", cl_limber_weyl_power.shape)
print(
    "max |transfer / CAMB - 1|:",
    np.max(np.abs(residual_transfer)),
)
print(
    "max |P_Weyl / CAMB - 1|:",
    np.max(np.abs(residual_weyl_power)),
)
print("lens_potential_accuracy:", lens_potential_accuracy)
