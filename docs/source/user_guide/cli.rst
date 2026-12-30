Command-line interface
======================

Installing xpcsjax registers a family of console scripts. Every full-name
command has a short ``xj`` alias, so ``xpcsjax`` and ``xj`` are interchangeable.

.. list-table:: Console scripts
   :header-rows: 1
   :widths: 28 22 50

   * - Full name
     - Alias
     - Purpose
   * - ``xpcsjax``
     - ``xj``
     - Run an NLSQ fit (or a standalone QC/simulation plot).
   * - ``xpcsjax-config``
     - ``xj-config``
     - Generate / show / validate a YAML configuration.
   * - ``xpcsjax-config-xla``
     - ``xj-config-xla``
     - Inspect or print the CPU ``XLA_FLAGS`` xpcsjax uses.
   * - ``xpcsjax-validate``
     - ``xj-validate``
     - Validate the installation (env, deps, JAX, templates).
   * - ``xpcsjax-post-install``
     - ``xj-post-install``
     - Install shell completion + XLA activation scripts.
   * - ``xpcsjax-cleanup``
     - ``xj-cleanup``
     - Remove everything ``post-install`` created.
   * - ``xjexp``
     - —
     - Shortcut for plotting experimental data (QC).
   * - ``xjsim``
     - —
     - Shortcut for plotting simulated C₂ heatmaps.
   * - ``xpcsjax-gui``
     - ``xj-gui``
     - Launch the PySide6 analysis workbench (GUI).

.. note::

   ``xpcsjax`` is a single flat command — the analysis mode is chosen by
   **flags**, not by git-style subcommands. ``xjexp`` and ``xjsim`` are thin
   wrappers that preset the standalone-plot flags (mirroring the upstream
   ``heterodyne`` package's ``hexp`` / ``hsim`` shortcuts).

Running a fit
-------------

The minimal invocation needs only a config file; analysis mode, bounds, and
initial parameters all come from the YAML:

.. code-block:: console

   $ xpcsjax --config config.yaml

Common overrides (all optional; each takes precedence over the YAML):

.. code-block:: console

   $ xpcsjax -c config.yaml \
       --output results/run1 \
       --output-format both \
       --mode static_anisotropic \
       --phi 0 45 90 \
       --multistart --multistart-n 20 \
       --max-iterations 500 --tolerance 1e-8 \
       --threads 8

Key fit flags:

``-c/--config``
   Path to the YAML configuration (required for a fit).
``-o/--output``
   Output directory; overrides ``output.directory`` in the YAML.
``--output-format {json,npz,both}``
   Result serialisation format (default ``both``).
``--mode``
   Force the analysis mode (``static_isotropic``, ``static_anisotropic``,
   ``laminar_flow``, ``two_component``); overrides the YAML.
``--phi``
   Space-separated φ angles in degrees to analyse (``type=float``,
   ``nargs="+"``, e.g. ``--phi 0 45 90``); overrides the config. Every angle
   must be finite (``nan`` and ``inf`` are rejected). If any requested angle has
   no data within 1°, none is selected: a warning is logged and the configured
   ``phi_filtering`` applies. The
   comma-separated string flag is the separate ``--phi-angles``, scoped to
   simulated-data plotting.
``--multistart`` / ``--no-multistart`` / ``--multistart-n N``
   Enable, disable, or size the Latin-hypercube multistart.
``--max-iterations`` / ``--tolerance``
   Solver evaluation/iteration cap and convergence tolerance (overrides
   config). ``--max-iterations`` sets ``optimization.nlsq.max_iterations`` on
   homodyne routes, ``optimization.nlsq.max_nfev`` (per-angle evaluation cap)
   on ``two_component`` fits, and ``optimization.max_iterations`` (outer
   passes) on out-of-core fits. ``--tolerance`` sets ``ftol``, ``xtol``,
   ``gtol``, and ``tolerance`` under ``optimization.nlsq``.
``--initial-*``
   Per-parameter initial-value overrides:

   * static modes and ``laminar_flow``: ``--initial-D0``, ``--initial-alpha``,
     ``--initial-D-offset``
   * ``laminar_flow``: ``--initial-gamma-dot-t0``,
     ``--initial-gamma-dot-t-offset``, ``--initial-beta``, ``--initial-phi0``
   * ``two_component``: ``--initial-v0``, ``--initial-v-beta``,
     ``--initial-v-offset``, ``--initial-f0`` to ``--initial-f3``

   A flag changes only its own start value. A flag for a parameter that is not
   fitted (held, tied or not active) is ignored with a warning.

Execution control:

``--threads N``
   Sets ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS``, replacing any value
   inherited from the environment, and enables XLA multi-threaded Eigen before
   the JAX import.
``--no-jit``
   Disable JIT compilation — debugging only, much slower.
``-v/--verbose`` (repeatable), ``-q/--quiet``
   Verbosity controls.

Plotting
--------

By default a fit also generates diagnostic plots (``--plot``; suppress with
``--no-plot``). Plot-specific flags:

``--save-plots``
   Write fit-comparison plots to ``<output>/plots``.
``--plotting-backend {auto,matplotlib,datashader}``
   Rendering backend (default ``auto``; Datashader is the fast path).
``--parallel-plots``
   Render per-angle plots in parallel via multiprocessing (Datashader path).

Two flags switch into a **standalone plot** that skips optimisation entirely:

.. code-block:: console

   # Quality-control: plot the experimental C₂ surfaces
   $ xpcsjax --config config.yaml --plot-experimental-data
   $ xjexp --config config.yaml          # equivalent shortcut

   # Plot simulated C₂ heatmaps from the config parameters
   $ xpcsjax --config config.yaml --plot-simulated-data --contrast 0.3 --offset-sim 1.0
   $ xjsim --config config.yaml          # equivalent shortcut

Generating a configuration
--------------------------

``xpcsjax-config`` emits a populated YAML from one of the four mode templates:

.. code-block:: console

   # Write a static_anisotropic config wired to a data file
   $ xpcsjax-config --mode static_anisotropic --output config.yaml \
       --data data.h5 --q 0.01 --dt 0.1 --start-frame 1 --time-length 1000 \
       --frame-step 1 --time-unit seconds

   # Print a template to stdout without writing
   $ xpcsjax-config --mode laminar_flow --show-template

   # Validate an existing config
   $ xpcsjax-config --mode two_component --output config.yaml --validate

   # Build one interactively
   $ xpcsjax-config --mode static_isotropic --interactive

Use ``--overwrite`` to replace an existing output file.

The instrument settings can be given as flags: ``--dt``, ``--q``,
``--start-frame``, ``--time-length`` (the last frame, inclusive),
``--frame-step`` (must be 1), ``--time-unit`` (must be ``seconds``) and, for
``laminar_flow``, ``--gap`` (the stator-rotor gap in Å). ``--dt``, ``--q`` and
``--gap`` must be positive numbers, ``--start-frame`` and ``--time-length``
positive integers; anything else is rejected when the flags are parsed.
Settings left unset stay ``null`` in the file and must be filled in before a fit.

Validating the installation
---------------------------

.. code-block:: console

   $ xpcsjax-validate

Checks environment detection, dependency versions, JAX/float64 configuration,
and template / public-API integrity. ``-v`` prints each test's status, and
``--json`` prints the results as a JSON array.

Shell completion and activation
-------------------------------

``xpcsjax-post-install`` installs shell completion (bash/zsh; fish completion is
a non-fatal no-op) and the XLA activation scripts (bash/zsh/fish) that export the
tuned CPU ``XLA_FLAGS`` on virtual-env activation:

.. code-block:: console

   $ xpcsjax-post-install

Options: ``--shell {bash,zsh,fish}``, ``--no-completion``, ``--no-xla`` and
``--xla-mode`` (``auto``, ``nlsq`` or a device count).

``xpcsjax-cleanup`` reverses it, removing the completion files, XLA config, and
activation-script edits:

.. code-block:: console

   $ xpcsjax-cleanup

``--dry-run`` lists what would be removed; ``--force`` removes without asking.

``xpcsjax-config-xla`` only previews the configuration: ``--threads N``,
``--no-x64``, ``--debug`` (JIT disabled) and ``--info`` (CPU and RAM).

Launching the GUI workbench
---------------------------

``xpcsjax-gui`` (alias ``xj-gui``) opens the desktop analysis workbench — a
graphical front-end over the same NLSQ fit path:

.. code-block:: console

   $ xpcsjax-gui

It recognises ``--help`` / ``--version`` like the other scripts and forwards
any remaining arguments to Qt (e.g. ``xpcsjax-gui -platform offscreen`` for a
headless run). The GUI is installed with the package.
See :doc:`/user_guide/gui` for the full workbench guide.

See :doc:`/api/cli` and :doc:`/api/runtime` for the importable APIs behind
these scripts.
