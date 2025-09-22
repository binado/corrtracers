# corrtracers

This repository hosts a code to calculate the theoretical cross-correlation of different cosmological observables.

## Installation

### With conda

Clone the repository locally and install a new conda environment with

```shell
conda env create -f environment.yml
```

Alternatively, you may manually install the dependencies defined in [environment.yml](./environment.yml) into an existing environment.
The clean installation guarantees no version conflicts.

## Notebooks

- [CMBxPV](./notebooks/CMBxPV.ipynb): calculates some of the results of [2301.08381](https://arxiv.org/abs/2301.08381) with [`pyccl`](https://ccl.readthedocs.io/en/latest/)
- [CAMB](./notebooks/CAMB.ipynb): same computations by direct integration of output from CAMB

**TODO**: Notebooks not in sync with main script

## Package scripts

The package exposes a `compute_angular_power_spectra` script which uses CCL to compute auto and cross angular power spectra for CMB lensing, galaxy clustering and peculiar velocity fields. In order to run it, you must first activate your conda environment and install the package with

```shell
python -m pip install .
```

This command will install the script as an executable in your python path, after which you may run

```shell
compute_angular_power_spectra config.toml
```

The [config.toml](./config.toml) file allows the user to change settings related to cosmology, computation accuracy, plotting, IO.

## TODOS

- Get distance data for GWTC-4.0 events
- Implement the relation between the damping scale multipole and the characterstic localization area for BBHs (code currently accepts the multipole only)
- Implement noise power spectra
- Implement SNR

## Acknowledgements

Giani, L., Howlett, C., Ruggeri, R., Bianchini, F., Said, K., & Davis, T. M. (2023). Cross-correlating radial peculiar velocities and CMB lensing convergence. Journal of Cosmology and Astroparticle Physics, 2023(05), 002.
