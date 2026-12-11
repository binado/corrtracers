# ellx

ellx computes differentiable angular cross-spectra of cosmological tracers in [JAX](https://docs.jax.dev), covering CMB lensing, galaxy clustering, weak lensing, peculiar velocities and binary black hole clustering.

Full documentation, including a quick start, Fisher forecasts and the likelihood, is at [ellx.readthedocs.io](https://ellx.readthedocs.io/en/latest/).

## Installation

Requires Python 3.12 or later. Clone the repository and sync the environment with [uv](https://docs.astral.sh/uv/):

```shell
git clone git@github.com:binado/ellx.git
cd ellx
uv sync
```

Optional extras: `uv sync --extra emulator` (CosmoPower-JAX) and `uv sync --extra fimx` (labelled Fisher matrices).

## Usage

```python
import jax

jax.config.update("jax_enable_x64", True)  # required

import numpy as np
from cosmograd import EisensteinHu, FlatLCDM

import ellx

z = np.linspace(0, 3, 300)
nz = np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2)
tracers = [
    ellx.galaxy_clustering("g_0", z, nz, ellx.bias.Linear(1.2)),
    ellx.cmb_lensing("kappa"),
]
model = ellx.Model(
    tracers,
    ells=np.arange(2, 501),
    cosmology=lambda p: EisensteinHu(FlatLCDM(**p)),
    integrator=ellx.FFTLog(zmax=1090.0, n_chi=2048, ell_batch_size=32),
    fiducial=dict(
        H0=67.36, omega_m=0.3137721, omega_b=0.0493017, n_s=0.9649, ln10as=3.044
    ),
)
cl = jax.jit(model.cl)(model.default_params())
print(cl["g_0", "kappa"])
```

## Features

- Pure JAX: `model.cl(params)` is differentiable, so Fisher matrices are a single `jax.jacfwd`.
- Tracers: galaxy clustering, weak lensing, CMB lensing, peculiar velocities and GW compact-binary clustering.
- Physical terms: density, redshift-space distortions, primordial non-Gaussianity, magnification, lensing and velocity.
- Integrators: FFTLog and Limber.
- Gaussian likelihood with a fixed Knox covariance, ready for gradient-based samplers.

## Caveats

- Version 1 is a rewrite and is not API-compatible with v0. The last v0 release is tagged `v0-final`. See [CHANGELOG.md](CHANGELOG.md).
- Projection assumes flat geometry and scale-independent growth.

## Acknowledgements

Built on [cosmograd](https://github.com/binado/cosmograd) for cosmological backgrounds and power spectra, and on [fimx](https://github.com/binado/fimx) for labelled Fisher matrices.

## References

- Giani, L., Howlett, C., Ruggeri, R., Bianchini, F., Said, K., & Davis, T. M. (2023). Cross-correlating radial peculiar velocities and CMB lensing convergence. JCAP, 2023(05), 002. [arXiv:2301.08381](https://arxiv.org/abs/2301.08381)

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).
