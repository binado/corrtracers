User guide
==========

The guides explain the design of the package and then work through the two
main uses of its spectra: Fisher forecasts and gradient-based inference.

- :doc:`concepts`: static and traced inputs, the rank-1 transfer functions,
  units and the components of the package.
- :doc:`fisher`: forecasts from the Jacobian of the spectra, with labelled
  matrices from ``fimx``.
- :doc:`likelihood`: a pure Gaussian log-likelihood for gradient-based samplers.

.. toctree::
   :maxdepth: 1
   :hidden:

   concepts
   fisher
   likelihood
