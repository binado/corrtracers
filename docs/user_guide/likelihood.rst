Likelihood
==========

``ellx.gaussian_loglike(cl_fn, data, cov)`` returns a pure function
``theta -> ln L``. The likelihood is Gaussian in the unique-pair spectra, and
the Knox covariance is fixed at the fiducial model. Because the function is
pure, it works with ``jax.value_and_grad`` and with gradient-based samplers
such as blackjax NUTS.
