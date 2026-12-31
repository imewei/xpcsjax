Data loading
============

.. currentmodule:: xpcsjax


All xpcsjax analyses begin by calling :func:`xpcsjax.data.xpcs_loader.load_xpcs_data`.
This is a thin convenience wrapper over the :class:`xpcsjax.data.xpcs_loader.XPCSDataLoader`
class in :mod:`xpcsjax.data.xpcs_loader`. For v0.1 the convenience wrapper is the
recommended entry point; direct instantiation is rarely needed.

:class:`~xpcsjax.data.xpcs_loader.XPCSDataLoader` implements context-manager support
to clean up the memory manager on exit.

The function signature
----------------------

.. code-block:: python

   xpcsjax.load_xpcs_data(
       config_path: str | dict | None = None,
       config_dict: dict | None = None,
   ) -> XpcsDataset  # a dict subclass

Both arguments are positionally compatible with the legacy upstream
``homodyne`` call style — passing a configuration ``dict`` as
``config_path`` is silently re-routed to ``config_dict`` for backward
compatibility. Passing both forms raises ``ValueError``.

Three invocation patterns are supported.

From a YAML or JSON file
~~~~~~~~~~~~~~~~~~~~~~~~

The most common pattern. The file format is auto-detected by extension.

.. code-block:: python

   import xpcsjax

   data = xpcsjax.load_xpcs_data("xpcs_config.yaml")

From a configuration ``dict`` (positional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Useful when the configuration was constructed in memory:

.. code-block:: python

   config = {
       "analysis_mode": "static_isotropic",
       "experimental_data": {"data_folder_path": "./", "data_file_name": "experiment.h5"},
       # ...
   }
   data = xpcsjax.load_xpcs_data(config)

From a configuration ``dict`` (keyword)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The explicit form, recommended when the call is part of a longer
pipeline:

.. code-block:: python

   data = xpcsjax.load_xpcs_data(config_dict=config)

Direct loader instantiation (advanced)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For advanced workflows that require direct control over the loader lifecycle,
:class:`~xpcsjax.data.xpcs_loader.XPCSDataLoader` can be instantiated directly.
The loader implements context-manager support (``with`` statement) to automatically
shut down the memory manager:

.. code-block:: python

   from xpcsjax.data import XPCSDataLoader

   # Context manager shuts down the memory manager
   with XPCSDataLoader(config_path="xpcs_config.yaml") as loader:
       data = loader.load_experimental_data()
       # ... use data ...
   # Cleanup happens automatically on exit

Alternatively, call :meth:`~xpcsjax.data.xpcs_loader.XPCSDataLoader.close` explicitly:

.. code-block:: python

   loader = XPCSDataLoader(config_path="xpcs_config.yaml")
   data = loader.load_experimental_data()
   loader.close()  # Shut down the memory manager

The returned dictionary
-----------------------

Regardless of how the loader is invoked, the returned object is a
plain Python ``dict`` with at least these five keys:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Contents
   * - ``wavevector_q_list``
     - Per-angle scattering wave-vector magnitudes :math:`q` in
       inverse Ångström, as a 1-D array of length :math:`n_\phi`.
   * - ``phi_angles_list``
     - Azimuthal angles :math:`\phi` (degrees) corresponding to each
       ``q`` entry; same length as ``wavevector_q_list``.
   * - ``t1``
     - First time axis in seconds, ``[0, dt, 2*dt, ...]``; the row
       axis of the two-time correlation function.
   * - ``t2``
     - Second time axis; the column index of the two-time
       correlation function.
   * - ``c2_exp``
     - Experimental two-time correlation tensor with shape
       ``(n_phi, n_t1, n_t2)``. When JAX is available the array is a
       ``jax.numpy.ndarray`` with ``dtype=float64``; otherwise a NumPy
       array of the same shape and dtype.

The contract is shape-strict. Any analysis downstream of the loader
assumes ``c2_exp.shape[0] == len(phi_angles_list) == len(wavevector_q_list)``
and that the time axes are monotone increasing.

HDF5 expectations
-----------------

The loader transparently consumes two HDF5 layouts that arise in
practice at synchrotron beamlines:

* **APS old format.** Per-angle datasets are indexed by phi group.
* **APS-U new format.** Datasets are stored under the standardized
  NeXus-flavoured layout produced by current APS-U beamlines. The loader
  maps each dynamic bin to its (q, phi) cell through
  ``xpcs/qmap/dynamic_index_mapping`` and raises on an unusable mapping. A
  file without that dataset is read with dense indexing and a warning when it
  has fewer dynamic bins than grid cells, since a sparse file without the
  mapping is still mislabelled. The NPZ cache is rebuilt from the HDF5, if that
  file is present, when its version (now 2.2) differs.

For homodyne datasets the canonical correlation array is stored under
the dataset path documented by the originating beamline. The loader
applies the configured frame range
(``analyzer_parameters.start_frame`` and ``end_frame``) when
slicing into the array, so the returned ``c2_exp`` already reflects the
analysis window — there is no separate cropping step downstream.

The loader returns the same keys (``c2_exp``, ``phi_angles_list``, ...) for
homodyne and heterodyne data. For hand-built dictionaries, the heterodyne fit
also accepts ``c2`` for the correlation and ``phi_angles`` or ``phi`` for the
angles.

Phi-angle filtering
-------------------

XPCS datasets often contain phi angles that contribute little signal
(near the beam-stop, behind absorbers, in noisy regions of the
detector). xpcsjax ships two related utilities to drop those angles
before fitting:

:mod:`xpcsjax.data.phi_filtering`
    Functions to construct isotropic or anisotropic phi-range tables
    and to map a phi list through them, returning the indices of the
    surviving angles. Used at data-prep time to subset the loaded
    arrays.

:mod:`xpcsjax.data.angle_filtering`
    Lower-level normalisation utilities (e.g. mapping angles into the
    canonical symmetric range, point-in-range queries). Used by the
    higher-level phi-filtering layer and by the CLI / GUI data step
    when ``phi_filtering.enabled`` is true.

When the configuration enables a phi filter (both static templates ship one;
see :doc:`/user_guide/analysis_modes`), the ``xpcsjax`` CLI and the GUI apply
it. ``load_xpcs_data`` and ``fit_nlsq`` do not; in Python, apply it before
fitting:

.. code-block:: python

   from xpcsjax import ConfigManager, load_xpcs_data
   from xpcsjax.data import apply_angle_filtering_for_optimization

   data = load_xpcs_data("xpcs_config.yaml")
   data = apply_angle_filtering_for_optimization(data, ConfigManager("xpcs_config.yaml"))

.. note::

   Phi-angle filtering removes angles and maps the rest to [−180°, 180°] (the
   mapping also happens with filtering off); it does not interpolate or
   rebin. The ``c2_exp`` tensor returned by the loader is the experimental
   data with the ``t1 = t2`` diagonal corrected, even if downstream code
   chooses to fit only a subset of it.

For custom static and ``laminar_flow`` inputs to ``fit_nlsq``, use a
``(n_phi, N, N)`` stack on the same time axis for both dimensions.
The unstratified in-memory wrapper applies the loader's basic diagonal
correction to a private copy, averaging adjacent off-diagonal entries
as it does for the model. Repeating this correction leaves the values
unchanged. To preserve a different correction, set
``data["_diagonal_corrected"] = True``. If supplying ``sigma``, give
uncertainties for the corrected diagonal. The fit keeps these weights
and includes the diagonal in the observation count.

Validation hooks
----------------

The loader runs a series of validation checks at I/O boundaries:

* Shape and dtype consistency across ``c2_exp``, ``t1``, ``t2``, and
  the phi/q lists.
* Detection of NaN or non-finite entries in the correlation tensor.
* Monotonicity of the time axes.

A validation failure raises one of the loader-specific exceptions
(:class:`xpcsjax.data.xpcs_loader.XPCSDataFormatError` or
:class:`xpcsjax.data.xpcs_loader.XPCSConfigurationError`), both of which inherit from the standard
``Exception`` base. Catch the specific class when you want to
distinguish a malformed HDF5 file from a misconfigured YAML schema.

A complete example
------------------

.. code-block:: python

   import xpcsjax

   data = xpcsjax.load_xpcs_data("xpcs_config.yaml")

   print(f"phi angles: {len(data['phi_angles_list'])}")
   print(f"c2 shape:   {data['c2_exp'].shape}")
   print(f"q range:    {data['wavevector_q_list'].min():.4f} "
         f"to {data['wavevector_q_list'].max():.4f} 1/A")

   # Hand the data dict directly to fit_nlsq
   result = xpcsjax.fit_nlsq(data, "xpcs_config.yaml")

The next step is to understand the YAML schema that ``"xpcs_config.yaml"``
must conform to — covered in :doc:`/user_guide/configuration`.
