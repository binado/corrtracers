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

## Acknowledgements

Giani, L., Howlett, C., Ruggeri, R., Bianchini, F., Said, K., & Davis, T. M. (2023). Cross-correlating radial peculiar velocities and CMB lensing convergence. Journal of Cosmology and Astroparticle Physics, 2023(05), 002.
