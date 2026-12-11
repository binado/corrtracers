ellx
====

``ellx`` computes differentiable angular cross-spectra
:math:`C_\ell` of cosmological tracers: CMB lensing, galaxy clustering,
weak lensing, peculiar velocities and binary black hole clustering. It is
written in JAX, so every spectrum is a pure function of the cosmological and
nuisance parameters. Derivatives, Fisher matrices and gradient-based
samplers come from automatic differentiation rather than finite differences.

The calculations follow `Giani et al. (2023) <https://arxiv.org/abs/2301.08381>`_.

Where to start
--------------

- :doc:`getting_started/installation` installs the package and enables
  double precision.
- :doc:`getting_started/quickstart` builds a model and computes its spectra.
- :doc:`user_guide/concepts` explains the design: static and traced inputs,
  transfer functions and units.
- :doc:`user_guide/fisher` computes a Fisher forecast with ``jax.jacfwd``.
- :doc:`user_guide/likelihood` builds a differentiable Gaussian likelihood.
- :doc:`reference/api` lists the public functions and classes.

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started/index
   user_guide/index
   reference/index
