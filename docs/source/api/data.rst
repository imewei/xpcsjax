xpcsjax.data
============

Data loading, validation, and angle filtering. The public entry point is
:func:`xpcsjax.data.xpcs_loader.load_xpcs_data` (re-exported on the top-level :mod:`xpcsjax`
namespace).

.. currentmodule:: xpcsjax.data

Loader entry points
-------------------

.. autofunction:: xpcsjax.data.xpcs_loader.load_xpcs_data

.. autofunction:: xpcsjax.data.xpcs_loader.load_xpcs_config

Loader class
------------

.. autoclass:: xpcsjax.data.xpcs_loader.XPCSDataLoader
   :members: close, __enter__, __exit__

The loader implements context-manager support for automatic cleanup of the
memory manager. See the *Direct loader instantiation*
section in :doc:`/user_guide/data_loading` for usage examples.



Dataset schema
--------------

.. autoclass:: xpcsjax.data.dataset.XpcsDataset

   The typed ``dict`` subclass returned by
   :func:`xpcsjax.data.xpcs_loader.load_xpcs_data`. Key-indexed access works
   as on a plain ``dict``; the subclass adds the accessors ``c2``, ``phi``,
   ``t1`` and ``t2``, which resolve the accepted key spellings (``c2_exp`` /
   ``c2``; ``phi_angles_list`` / ``phi_angles`` / ``phi``) and raise a
   descriptive ``KeyError`` when none of them is present. Nothing is
   validated at construction.
   The full key contract is tabulated in the *Returned dictionary contract*
   section below.



Exceptions
----------

.. autoexception:: xpcsjax.data.xpcs_loader.XPCSDataFormatError


.. autoexception:: xpcsjax.data.xpcs_loader.XPCSDependencyError


.. autoexception:: xpcsjax.data.xpcs_loader.XPCSConfigurationError


Returned dictionary contract
----------------------------

:func:`xpcsjax.data.xpcs_loader.load_xpcs_data` returns ``dict[str, Any]`` with the following keys:

.. list-table::
   :header-rows: 1
   :widths: 28 22 50

   * - Key
     - Type
     - Meaning
   * - ``wavevector_q_list``
     - ``np.ndarray``
     - 1-D array of detector q-values (Å⁻¹).
   * - ``phi_angles_list``
     - ``np.ndarray``
     - 1-D array of detector φ angles (degrees).
   * - ``t1``, ``t2``
     - ``np.ndarray``
     - Time arrays for the correlation matrices, length ``n_time``.
   * - ``c2_exp``
     - ``np.ndarray``
     - Experimental ``g2`` correlation. Shape ``(n_phi, n_time, n_time)``,
       also for a single angle.

The boolean ``_degraded`` is always present. ``load_degradations`` (the reasons) and
``frames_clamped_at_end`` appear only when they apply.

The array types above are the loader's internal NumPy form. With the default
``v2_features.output_format: "auto"`` the loader converts every array to a
float64 JAX array before returning (JAX is a hard dependency); set
``output_format: "numpy"`` to get NumPy arrays back.

The xpcsjax loader is the homodyne-style format. The heterodyne fit path
also accepts a dict with ``c2`` / ``phi`` or ``phi_angles`` (heterodyne-cache
layout); the homodyne path instead accepts the direct format ``q`` / ``phi`` /
``g2`` — see :func:`xpcsjax.optimization.nlsq.fit_nlsq`.

Related modules
---------------

The data subpackage also contains internal validators, an angle-filtering
utility, and a memory-aware preprocessing engine. These are not part of the
public API; consult the source if you need to extend them.
