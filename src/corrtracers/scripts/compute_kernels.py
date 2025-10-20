"""Generate tracer kernels on a ``k``/``ell`` grid using a shared TOML configuration.

Invoke as ``compute_kernels path/to/config.toml``. The command reads the
configuration file, builds each enabled tracer,
evaluates its kernel via ``corrtracers.tracers.get_tracer_kernel`` (reusing
tabulated spherical Bessel functions where possible), and writes the results to
the HDF5 file named by ``kernels.output_file``.

Configuration checklist:
- ``cosmology`` and ``cosmology.ccl``: parameters passed into
  ``corrtracers.cosmology.get_cosmology`` to instantiate the ``pyccl.Cosmology``.
- ``input_dir`` / ``output_dir``: directories for survey inputs and saved kernel
  products.
- ``surveys``: survey names loadable through
  ``corrtracers.surveys.load_survey_data``; survey-specific kernels are grouped
  under these keys.
- ``kernels``: grid controls shared across tracers—``ells`` array,
  ``kmin``/``kmax`` bounds, ``k_spacing`` (``linear`` or ``log``), ``npoints``
  for sampling, and ``output_file``.
- ``tracers.cmb_lensing``: set ``include = true`` to build the CMB lensing
  tracer; provide ``zmin`` and other limits. The script also needs the CAMB
  derived source redshift from ``corrtracers.camb.get_camb_quantities_from_config``.
- ``tracers.binary_black_holes``: enable BBH kernels and configure the redshift
  grid (``zmin``, ``zmax``, ``npoints``, ``z_spacing``), bias model
  (``bias.type``, ``bias.const``, optional ``exponent``).
- ``tracers.peculiar_velocity`` / ``tracers.galaxy_clustering``: analogous
  ``include`` toggles, redshift sampling ranges, bias configuration, and the
  ``has_rsd`` flag for the galaxy number-count tracer.
"""

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt

from corrtracers.bessel import spherical_bessel
from corrtracers.bias import get_bias
from corrtracers.camb import get_camb_quantities_from_config
from corrtracers.config import Config
from corrtracers.cosmology import CCLCosmology
from corrtracers.io import save_dict_to_hdf5
from corrtracers.surveys import (
    load_gravitational_wave_data,
    load_survey_data,
)
from corrtracers.tracers import (
    NumberCountsTracer,
    TracerDataset,
    TracerType,
    create_binary_black_hole_tracer,
    create_cmb_lensing_tracer,
    create_peculiar_velocity_tracer,
)
from corrtracers.utils import configure_logging, create_array, update_output_dict

configure_logging()
logger = logging.getLogger(__name__)


def update_kernel_output_dict(
    output: dict,
    tracer: str,
    data: npt.NDArray | tuple[npt.NDArray, npt.NDArray, npt.NDArray],
    survey: str | None = None,
    add_radial_kernel: bool = False,
    add_transfer_function: bool = False,
):
    extras = [] if survey is None else [survey]
    if isinstance(data, tuple | list):
        kernel, radial_kernel, transfer_fn = data
        update_output_dict(output, "kernel", tracer, kernel, *extras)
        if add_radial_kernel:
            update_output_dict(output, "radial_kernel", tracer, radial_kernel, *extras)
        if add_transfer_function:
            update_output_dict(
                output, "transfer_function", tracer, transfer_fn, *extras
            )
    else:
        kernel = data
        update_output_dict(output, "kernel", tracer, kernel, *extras)


def compute_kernels(config: Config):
    cosmology_kwargs = {**config["cosmology"], **config["cosmology.ccl"]}
    cosmology = CCLCosmology(**cosmology_kwargs)

    logger.info("Computing matter power spectrum")

    ells = np.asarray(config["kernels.ells"])
    kmin = config["kernels.kmin"]
    kmax = config["kernels.kmax"]
    k_spacing = config["kernels.k_spacing"]
    npoints = config["kernels.npoints"]
    k_array = create_array(kmin, kmax, npoints, spacing=k_spacing)

    input_dir = Path(config["input_dir"])

    # Get survey data
    surveys = config["surveys"]

    store_radial_kernels = config["kernels.store_radial_kernels"]
    if store_radial_kernels:
        logger.info("Storing radial kernels in output")
    store_transfer_functions = config["kernels.store_transfer_functions"]
    if store_transfer_functions:
        logger.info("Storing transfer functions in output")

    include_cmb_lensing = config["tracers.cmb_lensing.include"]
    output = {}
    if include_cmb_lensing:
        logger.info("Including CMB lensing in the analysis")
        quantities = get_camb_quantities_from_config(config)
        zmin = config["tracers.cmb_lensing.zmin"]
        z_source = quantities.derived_params["zstar"]
        tracer = create_cmb_lensing_tracer(cosmology.ccl_instance, z_source=z_source)
        z_array_cmb_lensing = create_array(zmin, z_source, npoints, spacing="geometric")
        logger.info("Computing CMB lensing kernels")
        data = TracerDataset.from_ccl_tracer(
            TracerType.CMB_LENSING,
            cosmology,
            tracer,
            z=z_array_cmb_lensing,
            k=k_array,
            ells=ells,
        )
        output[TracerType.CMB_LENSING.value] = data.to_dict()

    include_bbh = config.get("tracers.binary_black_holes.include", True)
    if include_bbh:
        logger.info("Including binary black hole clustering in the analysis")
        zmin_bbh = config["tracers.binary_black_holes.zmin"]
        zmax_bbh = config["tracers.binary_black_holes.zmax"]
        npoints_bbh = config["tracers.binary_black_holes.npoints"]
        redshift_bbh_spacing = config["tracers.binary_black_holes.z_spacing"]
        redshift_bbh_array = create_array(
            zmin_bbh, zmax_bbh, npoints_bbh, spacing=redshift_bbh_spacing
        )
        bias_type_bbh = config["tracers.binary_black_holes.bias.type"]
        bias_const_bbh = config["tracers.binary_black_holes.bias.const"]
        bias_exponent_bbh = config.get("tracers.binary_black_holes.exponent", 1)
        dl_arr, ndl_arr = load_gravitational_wave_data()
        bias_bbh = get_bias(
            redshift_bbh_array,
            bias_type_bbh,
            bias_const_bbh,
            exponent=bias_exponent_bbh,
        )
        tracer = create_binary_black_hole_tracer(
            cosmology, redshift_bbh_array, dl_arr, ndl_arr, bias_bbh
        ).as_ccl_tracer(
            cosmology.ccl_instance, has_rsd=False, mag_bias=False, n_samples=npoints_bbh
        )
        z_array_bbh = create_array(zmin_bbh, zmax_bbh, npoints)
        logger.info("Computing BBH kernels")
        data = TracerDataset.from_ccl_tracer(
            TracerType.BBH_CLUSTERING,
            cosmology,
            tracer,
            z=z_array_bbh,
            k=k_array,
            ells=ells,
        )
        output[TracerType.BBH_CLUSTERING.value] = data.to_dict()

    include_peculiar_velocity_tracers = config["tracers.peculiar_velocity.include"]
    include_galaxy_clustering_tracers = config["tracers.galaxy_clustering.include"]
    zmin_u = config["tracers.peculiar_velocity.zmin"]
    zmax_u = config["tracers.peculiar_velocity.zmax"]
    z_spacing_u = config["tracers.peculiar_velocity.z_spacing"]
    zmin_g = config["tracers.galaxy_clustering.zmin"]
    zmax_g = config["tracers.galaxy_clustering.zmax"]
    z_spacing_g = config["tracers.galaxy_clustering.z_spacing"]
    z_array_u = create_array(zmin_u, zmax_u, npoints, spacing=z_spacing_u)
    z_array_g = create_array(zmin_g, zmax_g, npoints, spacing=z_spacing_g)
    chi_array_u = cosmology.comoving_radial_distance(z_array_u)
    chi_array_g = cosmology.comoving_radial_distance(z_array_g)
    bessel_array_u = spherical_bessel(ells, k=k_array, chi=chi_array_u, derivative=True)
    bessel_array_g = spherical_bessel(ells, k=k_array, chi=chi_array_g)

    for survey in surveys:
        _, survey_data = load_survey_data(survey, input_dir)
        z = survey_data["z"].to_numpy()
        nz = survey_data["cz_hist"].to_numpy()
        if include_peculiar_velocity_tracers:
            tracer = create_peculiar_velocity_tracer(cosmology.ccl_instance, z, nz)
            logger.info("Computing peculiar velocity kernels for survey %s", survey)
            data = TracerDataset.from_ccl_tracer(
                TracerType.PECULIAR_VELOCITY,
                cosmology,
                tracer,
                z=z_array_u,
                k=k_array,
                ells=ells,
                bessel_function=bessel_array_u,
            )
            output[f"{TracerType.PECULIAR_VELOCITY.value}_{survey}"] = data.to_dict()

        if include_galaxy_clustering_tracers:
            bias_type_galaxy_clustering = config["tracers.galaxy_clustering.bias.type"]
            bias_const_galaxy_clustering = config[
                "tracers.galaxy_clustering.bias.const"
            ]
            bias_exponent_galaxy_clustering = config.get(
                "tracers.galaxy_clustering.exponent", 1
            )
            bias = get_bias(
                z,
                bias_type=bias_type_galaxy_clustering,
                const=bias_const_galaxy_clustering,
                exponent=bias_exponent_galaxy_clustering,
            )
            has_rsd = config["tracers.galaxy_clustering.has_rsd"]
            tracer = NumberCountsTracer(z, nz, bias).as_ccl_tracer(
                cosmology.ccl_instance, has_rsd=has_rsd, mag_bias=False
            )
            logger.info("Computing galaxy clustering kernels for survey %s", survey)
            data = TracerDataset.from_ccl_tracer(
                TracerType.GALAXY_CLUSTERING,
                cosmology,
                tracer,
                z=z_array_g,
                k=k_array,
                ells=ells,
                bessel_function=bessel_array_g,
            )
            output[f"{TracerType.GALAXY_CLUSTERING.value}_{survey}"] = data.to_dict()

    output_dir = config["output_dir"]
    output_file = config["kernels.output_file"]
    output_filepath = Path(output_dir) / output_file
    logger.info("Writing kernels to %s", output_filepath)
    save_dict_to_hdf5(
        output,
        output_filepath.with_suffix(".hdf5"),
        root="/",
        config=config,
    )


def main():
    config = Config.from_cli(description=__doc__)
    compute_kernels(config)


if __name__ == "__main__":
    main()
