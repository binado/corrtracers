Concepts
========

``model.cl(params)`` is a pure JAX function. ``Model`` is closed over, not a
pytree, so it can be jitted and differentiated directly.

Static and traced inputs
------------------------

Terms, multipoles, grids and FFTLog plans are fixed when the model is built.
Only the parameters :math:`\theta` are traced.

Transfer functions
------------------

The transfer for each term factorizes as
:math:`T(k, z) = T_k(k)\, T_z(z)`, where :math:`T_k` comes from
``compute_transfer_functions``. The FFTLog integrator therefore acts once per
slot on :math:`W(\chi)\, T_z(z(\chi))`.

Line of sight
-------------

Tracers do not query the cosmology themselves. For each :math:`\chi` grid the
model builds one ``ellx.DirectLineOfSight``, which evaluates :math:`z(\chi)`,
:math:`D`, :math:`f` and :math:`H` on first access, and passes it to every
tracer's ``windows(los, p, fnl)``. Each quantity is therefore traced once per
grid, however many tracers the model holds, so the cosmology's share of the
compiled program does not grow with the number of tracers. Outside a model,
``tracer.windows_from(cosmology, chi, p)`` builds the line of sight for you.

Units
-----

Comoving distance :math:`\chi` is in Mpc. The wavenumber :math:`k` and the
Hubble rate :math:`H` are in Mpc\ :sup:`-1`, with :math:`c = 1`.

Components
----------

Terms
    ``Density``, ``RSD``, ``PNG``, ``Magnification``, ``Lensing``, ``Velocity``.

Tracers
    ``NumberCounts``, ``DistanceCounts`` (binned in luminosity distance),
    ``WeakLensing``, ``CMBLensing``, ``PeculiarVelocity``.

Power spectra
    cosmograd ``EisensteinHu`` and ``CosmoPower``, and the fixed tables of
    ``ellx.Tabulated``.

Integrators
    ``Limber``, evaluated on the :math:`\chi` grid with an extended-Limber
    stencil for ``RSD`` and ``Velocity``, and ``FFTLog``.
