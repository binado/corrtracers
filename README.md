# corrtracers

This repository hosts a code to calculate the theoretical cross-correlation of different cosmological observables.

## Installation

### With conda

Clone the repository locally and install a new conda environment with

```shell
conda env create -f environment.yml
```

Next, go to the root directory and install the package with `pip`:

```
python -m pip install .
```

### With pixi

If you have the `pixi` package manager installed, you may install the package with

```shell
pixi install
```

## Package scripts

After the package is installed, a number of python scripts will be added to your python path:

### `compute_angular_power_spectra`

This script computes the auto and cross angular power spectra for different cosmological tracers, including

- CMB lensing,
- Peculiar velocity field,
- Galaxy clustering,
- Binary black hole clustering

It uses the `pyccl` package for the calculations of the kernels and two-point statistics. It accepts a number of configuration options,
related to cosmology, computation accuracy, tracer-specific parameters, and IO. The script expects a configuration file in the `.toml` format. A reference configuration file is provided in the [`config.toml`](./config.toml) file.

The script may be run as

```shell
compute_angular_power_spectra config.toml
```

#### `compute_kernels`

This script computes the kernels for different cosmological tracers, including

- CMB lensing,
- Peculiar velocity field,
- Galaxy clustering,
- Binary black hole clustering

It uses the `pyccl` package for the calculations of the kernels and two-point statistics. It accepts a number of configuration options,
related to cosmology, computation accuracy, tracer-specific parameters, and IO. The script expects a configuration file in the `.toml` format. A reference configuration file is provided in the [`config.toml`](./config.toml) file.

The script may be run as

```shell
compute_kernels config.toml
```

#### `compute_power_spectra`

This script computes the power spectra for different cosmological tracers, including

- CMB lensing,
- Peculiar velocity field,
- Galaxy clustering,
- Binary black hole clustering

It uses the `pyccl` package for the calculations of the kernels and two-point statistics. It accepts a number of configuration options,
related to cosmology, computation accuracy, tracer-specific parameters, and IO. The script expects a configuration file in the `.toml` format. A reference configuration file is provided in the [`config.toml`](./config.toml) file.

The script may be run as

```shell
compute_power_spectra config.toml
```

#### `compute_kernels`

This script computes the kernels for different cosmological tracers, including

- CMB lensing,
- Peculiar velocity field,
- Galaxy clustering,
- Binary black hole clustering

It uses the same configuration file as the previous script, and may be invoked as

```shell
compute_kernels config.toml
```

## Notebooks

- [CMBxPV](./notebooks/CMBxPV.ipynb): calculates some of the results of [2301.08381](https://arxiv.org/abs/2301.08381) with [`pyccl`](https://ccl.readthedocs.io/en/latest/)
- [CAMB](./notebooks/CAMB.ipynb): same computations by direct integration of output from CAMB

**TODO**: Notebooks not in sync with main script


## TODOS

- Implement bias range of 0.9-2.1
- Get distance data for GWTC-4.0 events
- Implement noise power spectra
- Implement SNR

## Acknowledgements

Giani, L., Howlett, C., Ruggeri, R., Bianchini, F., Said, K., & Davis, T. M. (2023). Cross-correlating radial peculiar velocities and CMB lensing convergence. Journal of Cosmology and Astroparticle Physics, 2023(05), 002.
