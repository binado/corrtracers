Fisher forecasts
================

Free parameters are the leaves of ``theta``. Everything else is closed over
by ``reparam``, which maps ``theta`` to the full parameter dictionary.

.. code-block:: python

   import fimx
   import numpy as np
   from cosmograd import EisensteinHu, FlatLCDM

   import ellx

   # ... build ``model`` as in the quick start ...


   def reparam(theta):
       p = model.default_params()
       p["cosmo"] = {**p["cosmo"], **theta["cosmo"]}
       p["fNL"] = theta["fNL"]
       p["tracers"]["g_0"]["b"] = theta["b_g"]  # retain PNG response defaults
       return p


   theta = {"cosmo": {"omega_m": 0.3137721, "H0": 67.36}, "fNL": 0.0, "b_g": 1.2}
   cov = ellx.GaussianCovariance(
       f_sky={"g_*": 0.4, "kappa": 0.4}, ell_ranges={"kappa": (8, 500)}
   )
   F = ellx.fisher(lambda th: model.cl(reparam(th)), theta, cov)
   F = ellx.to_fimx(F, ellx.path_names(theta))  # optional: labelled fimx matrix
   F = fimx.marginalize(F, ellx.matching(F.row.values.tolist(), "b_*"))
   fimx.errors(F).sel(parameter="fNL")

``ellx.fisher`` returns a plain ``jax.Array`` whose rows and columns follow the
order of the tree paths of ``theta``: ``fNL``, ``b_g``, ``tracers.g_3.b`` and so
on. ``ellx.path_names`` returns those names.

Labelled matrices
-----------------

`fimx <https://github.com/binado/fimx>`_ does the labelled post-processing.
Install it with ``uv sync --extra fimx``.

- ``ellx.to_fimx`` attaches the names to the matrix.
- ``ellx.matching(names, "b_*")`` turns ``fnmatch`` globs into the names that
  ``fimx.marginalize``, ``fimx.fix`` and ``fimx.combine`` accept.
- ``fimx.io.save_dataset`` writes a run to HDF5. ``fimx plot corner a.h5 b.h5``
  overlays runs, and ``fimx plot matrix a.h5`` draws a heatmap of the stored
  correlation matrix. These commands need the ``fimx[cli,plotting]`` extra.
