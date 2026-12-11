Installation
============

``ellx`` requires Python 3.12 or later. It is managed with `uv <https://docs.astral.sh/uv/>`_.
Clone the repository and sync the environment:

.. code-block:: console

   $ git clone git@github.com:binado/ellx.git
   $ cd ellx
   $ uv sync

Optional dependency groups add the rest:

.. code-block:: console

   $ uv sync --extra emulator     # CosmoPower-JAX power-spectrum backend
   $ uv sync --extra fimx         # labelled Fisher matrices and HDF5 I/O
   $ uv sync --group notebooks    # pyccl, camb, jupytext, ... for validation notebooks

Cosmological backgrounds, growth and analytic or emulated power spectra come
from `cosmograd <https://github.com/binado/cosmograd>`_.

Double precision
----------------

Enable 64-bit mode in JAX before constructing a model. ``ellx`` checks this
setting but never changes it:

.. code-block:: python

   import jax

   jax.config.update("jax_enable_x64", True)

Development
-----------

Lint, format and type-check with:

.. code-block:: console

   $ uv run ruff format
   $ uv run ruff check --fix
   $ uv run ty check

Run the tests with ``uv run --dev pytest``.
