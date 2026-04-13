# %%
import gc
import resource

# %%
import numpy as np

# %%
from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology
from corrtracers.integrator import (
    FFTLogSourceTermIntegrator,
    LimberSourceTermIntegrator,
)
from corrtracers.kernel import CMBLensingKernel, DensityKernel
from corrtracers.observables import CMBLensing, GalaxyClustering
from corrtracers.params import CosmologyParams, Parameter
from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


# %%
def report_memory(label: str) -> None:
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"[mem] {label}: max_rss_mb={max_rss_mb:.1f}", flush=True)


# %%
def build_common_inputs() -> tuple[np.ndarray, np.ndarray, CAMBCosmology]:
    lmax = 2000
    npoints = 1024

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
    )
    return ells, k, cosmology


# %%
def run_cmb_lensing_case(
    ells: np.ndarray,
    k: np.ndarray,
    cosmology: CAMBCosmology,
) -> dict[str, np.ndarray]:
    noise = 1e-8 * np.ones_like(ells)
    cmb_survey = CMBLensingSurvey("TEST_CMB", ells, noise)
    kernel = CMBLensingKernel(
        z_star=cosmology.z_star,
        fftlog_high_chi_taper_width=0.04,
    )
    observable = CMBLensing(
        cmb_survey,
        kernels=[kernel],
        zmin=1e-3,
        npoints=1024,
    )

    fftlog_integrator = FFTLogSourceTermIntegrator(
        bias=0.1,
        lowring=True,
        padding_factor=2,
    )
    limber_integrator = LimberSourceTermIntegrator()

    angular_cl_fftlog = AngularClIntegrator(
        [observable],
        ells,
        k,
        cosmology,
        integrator=fftlog_integrator,
    )
    angular_cl_limber = AngularClIntegrator(
        [observable],
        ells,
        k,
        cosmology,
        integrator=limber_integrator,
    )
    report_memory("cmb after integrator construction")

    fftlog_source_terms = angular_cl_fftlog.kernel_source_terms
    report_memory("cmb after fftlog source terms")

    limber_source_terms = angular_cl_limber.kernel_source_terms
    report_memory("cmb after limber source terms")

    cl_fftlog = angular_cl_fftlog.angular_cl_matrix(include_noise=False)
    report_memory("cmb after fftlog cl")

    cl_limber = angular_cl_limber.angular_cl_matrix(include_noise=False)
    report_memory("cmb after limber cl")

    cl_camb = (
        0.5 * np.pi * cosmology.results.get_lens_potential_cls(ells[-1])[ells[0] :, 0]
    )
    report_memory("cmb after camb cl")

    return {
        "fftlog_source_terms": fftlog_source_terms,
        "limber_source_terms": limber_source_terms,
        "cl_fftlog": cl_fftlog,
        "cl_limber": cl_limber,
        "cl_camb": cl_camb,
    }


# %%
def run_density_case(
    ells: np.ndarray,
    k: np.ndarray,
    cosmology: CAMBCosmology,
    n_observables: int = 50,
) -> dict[str, np.ndarray]:
    z_gaussian = np.linspace(0.01, 2.0, 512)
    z0 = 0.8
    sigma_z = 0.15
    nz_gaussian = np.exp(-0.5 * ((z_gaussian - z0) / sigma_z) ** 2)

    gaussian_survey = NumberCountsSurvey(
        "GAUSSIAN_NZ",
        z_gaussian,
        nz_gaussian,
        sky_area=4.0 * np.pi,
    )
    bias = Parameter(name="b1", value=1.0, parameter_type="bias", latex_label="b_1")
    density_kernel = DensityKernel.from_survey(gaussian_survey, bias=bias)
    observables = [
        GalaxyClustering(gaussian_survey, kernels=[density_kernel])
        for _ in range(n_observables)
    ]

    fftlog_integrator = FFTLogSourceTermIntegrator(
        bias=0.1,
        lowring=True,
        padding_factor=2,
    )
    limber_integrator = LimberSourceTermIntegrator()

    angular_cl_fftlog = AngularClIntegrator(
        observables,
        ells,
        k,
        cosmology,
        integrator=fftlog_integrator,
    )
    angular_cl_limber = AngularClIntegrator(
        observables,
        ells,
        k,
        cosmology,
        integrator=limber_integrator,
    )
    report_memory(f"density({n_observables}) after integrator construction")

    fftlog_source_terms = angular_cl_fftlog.kernel_source_terms
    report_memory(f"density({n_observables}) after fftlog source terms")

    limber_source_terms = angular_cl_limber.kernel_source_terms
    report_memory(f"density({n_observables}) after limber source terms")

    cl_fftlog = angular_cl_fftlog.angular_cl_matrix(include_noise=False)
    report_memory(f"density({n_observables}) after fftlog cl")

    cl_limber = angular_cl_limber.angular_cl_matrix(include_noise=False)
    report_memory(f"density({n_observables}) after limber cl")

    return {
        "n_observables": np.asarray(n_observables),
        "fftlog_source_terms": fftlog_source_terms,
        "limber_source_terms": limber_source_terms,
        "cl_fftlog": cl_fftlog,
        "cl_limber": cl_limber,
    }


# %%
def summarize_results(label: str, results: dict[str, np.ndarray]) -> None:
    print(label)
    for key, value in results.items():
        array = np.asarray(value)
        print(
            f"  {key}: shape={array.shape}, dtype={array.dtype}, "
            f"sum={np.sum(array):.6e}"
        )


# %%
def main() -> None:
    ells, k, cosmology = build_common_inputs()
    report_memory("after cosmology setup")

    cmb_results = run_cmb_lensing_case(ells, k, cosmology)
    summarize_results("CMB lensing", cmb_results)
    del cmb_results
    gc.collect()
    report_memory("after releasing cmb results")

    density_results = run_density_case(ells, k, cosmology)
    summarize_results("Gaussian density", density_results)
    del density_results
    gc.collect()
    report_memory("after releasing density results")


# %%
if __name__ == "__main__":
    main()
