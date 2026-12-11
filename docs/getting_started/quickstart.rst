Quick start
===========

This example builds a model with a galaxy-clustering tracer and a CMB-lensing
tracer, then computes all their angular spectra in one jitted call.

.. code-block:: python

   import jax

   jax.config.update("jax_enable_x64", True)

   import numpy as np
   from cosmograd import EisensteinHu, FlatLCDM

   import ellx

   z = np.linspace(0, 3, 300)
   nz = np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2)

   # Each tracer carries a unique label (letters, digits, underscores) that names
   # its observable and keys its entry in params["tracers"].
   tracers = [
       ellx.galaxy_clustering(
           "g_0",
           z,
           nz,
           ellx.bias.Linear(1.2),
           rsd=True,  # term switches: density (default), rsd, magnification, png
           png=float(ellx.bias.universal_bphi(1.2)),
           noise=ellx.noise.Shot(n_bar=1e7),
       ),
       ellx.cmb_lensing("kappa"),
   ]
   model = ellx.Model(
       tracers,
       ells=np.arange(2, 501),
       cosmology=lambda p: EisensteinHu(FlatLCDM(**p)),
       # or ellx.Limber(zmax=...); zmin, zmax = redshift range of the chi grid, which must
       # cover every window; ell_batch_size = multipoles per lax.map step (bounds memory)
       integrator=ellx.FFTLog(zmax=1090.0, n_chi=2048, ell_batch_size=32),
       fiducial=dict(
           H0=67.36, omega_m=0.3137721, omega_b=0.0493017, n_s=0.9649, ln10as=3.044
       ),
   )

   # Galaxy parameters include {"b": 1.2, "bphi": ...}.
   params = model.default_params()
   cl = jax.jit(model.cl)(params)  # ellx.Cl
   print(cl["g_0", "kappa"])  # label lookup

Cosmology factory
-----------------

The factory receives ``params["cosmo"]`` unchanged. Here ``H0`` is in km/s/Mpc,
``omega_m`` and ``omega_b`` are fractional densities, and
``ln10as = ln(1e10 A_s)``.

``default_params()`` copies the explicit fiducial and adds the top-level
``fNL=0`` and the tracer parameters. Build emulator backends with
``extrapolate=True`` so the linear spectrum continues outside their trained
:math:`k` range. ``Model`` does not guard this.

Projection assumes flat geometry and scale-independent growth. For
low-redshift windows, a factory may return a native
``cosmograd.perturbations.cosmopower.CosmoPower`` instead. Its growth is valid
only through :math:`z = 5`, and CosmoPower with CMB lensing is unsupported.
``ellx.CMBLensing(z_source=1090.0)`` has a configurable static source plane,
and ``ellx.Tabulated(perturbations, k, pk)`` retains fixed :math:`P(k, 0)`
tables.

Primordial non-Gaussianity
--------------------------

PNG responses are explicit. ``PNG(bphi=...)`` initializes
``params["tracers"][...]["terms"]["png"]["bphi"]``. The helper
``ellx.bias.universal_bphi(b, p=1.0)`` supplies a fiducial value. Later changes
to the density bias leave the response independent.
