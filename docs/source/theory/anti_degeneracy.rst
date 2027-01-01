.. _theory_anti_degeneracy:

Anti-Degeneracy Defence
=======================

Fitting the homodyne laminar-flow or the heterodyne two-component kernel
simultaneously across :math:`N_\phi` azimuthal angles is mathematically
ill-conditioned without additional structure. The per-angle scaling
parameters :math:`(\beta(\phi_k), c_\mathrm{offset}(\phi_k))` are degenerate
with the physical parameters --- principally :math:`D_0` and
:math:`\dot{\gamma}_0` --- and the shear signal, which is weak at angles
near :math:`\phi_0 \pm \pi/2`, is easily absorbed by the per-angle
scaling. The result is a nearly flat optimisation landscape that can collapse
:math:`\dot{\gamma}_0` to a non-physical value. The xpcsjax
:mod:`xpcsjax.optimization.nlsq.anti_degeneracy_controller` orchestrates a
**five-layer defence** that breaks the degeneracy, strengthens the shear
signal, and monitors the optimisation in real time.

This page explains the degeneracy mechanism, walks through each of the five
layers, and points to the implementing module. The implementation closely
follows the strategy first introduced in the upstream homodyne package and
ported into xpcsjax for v0.1.

The parameter absorption degeneracy
-----------------------------------

At a single angle :math:`\phi_k` the laminar-flow kernel
(:eq:`hm_c2_laminar`) is

.. math::
   :label: ad_c2_single

   c_2(\phi_k, t_1, t_2; \theta)
   \;=\; c_\mathrm{offset}(\phi_k)
   \;+\; \beta(\phi_k)\,
       \exp\!\left(-q^2\!\int_{t_1}^{t_2} J(t')\,dt'\right)
       \mathrm{sinc}^2\!\left(\tfrac{q h \cos(\phi - \phi_0)\,\Gamma(t_1, t_2)}{2\pi}\right).

If :math:`\beta(\phi_k)` and :math:`c_\mathrm{offset}(\phi_k)` are treated as
separate free parameters per angle, the optimisation landscape has a
**nearly flat direction**:

   Write :math:`I_\alpha(t_1, t_2) = \int_{t_1}^{t_2} t'^\alpha\,dt'`.
   Changing :math:`D_0 \to D_0 + \delta` multiplies the decay by
   :math:`e^{-q^2 \delta\, I_\alpha(t_1, t_2)}`. Rescaling
   :math:`\beta(\phi_k) \to \beta(\phi_k)\, e^{q^2 \delta\, I_\mathrm{ref}}`
   cancels this exactly only where
   :math:`I_\alpha(t_1, t_2) = I_\mathrm{ref}`. Elsewhere it leaves a residual
   of relative order :math:`q^2 \delta\,|I_\alpha - I_\mathrm{ref}|` in the
   decaying term, which is small in absolute terms wherever the decay factor
   itself is small. The direction is
   therefore not exactly flat, but it is poorly conditioned. The physical
   parameters are only weakly identifiable from the per-angle contrasts
   without a constraint.

This degeneracy is generic whenever:

1. Per-angle :math:`\beta(\phi_k)` and :math:`c_\mathrm{offset}(\phi_k)` are
   freely optimised;
2. The number of angle-specific parameters exceeds the information content
   per angle;
3. The diffusion contribution and the contrast contribution share the same
   functional form.

The weak shear gradient
-----------------------

Earlier versions of this page described a sign cancellation of the shear
gradient between opposite angles. There is none. The shear factor depends on
:math:`\phi` only through :math:`s = \cos(\phi - \phi_0)\,\Gamma`, inside
an even function (:math:`\mathrm{sinc}^2`, in the derivation and in the kernel). By the chain rule,

.. math::

   \frac{\partial c_2}{\partial \dot{\gamma}_0}
   \;\propto\; F'(s)\,\cos(\phi - \phi_0)\,
               \frac{\partial \Gamma}{\partial \dot{\gamma}_0}

for that even function :math:`F`. Here :math:`F'` is odd, so the product
is even in :math:`\cos(\phi - \phi_0)`. The model gradient
therefore has the **same sign and value** at :math:`\phi` and
:math:`\phi + \pi`. It is zero at :math:`\phi = \phi_0 \pm \pi/2`. While
the shear argument is small it scales as :math:`\cos^2(\phi - \phi_0)`.
Once the argument exceeds about 1, it is no longer monotone in
:math:`|\cos(\phi - \phi_0)|` and can peak away from :math:`\phi_0`.
Contributions from opposite flow directions do not cancel.

Two mechanisms still make the net signal on :math:`\dot{\gamma}_0` weak:

* Many angles sit where :math:`|\cos(\phi - \phi_0)|` is small and carry
  little shear information.
* The gradient of the loss is
  :math:`-2\sum w_{kij}\, r_{kij}\,
  \partial c_2^{kij} / \partial \dot{\gamma}_0`. Its residual factors
  :math:`r_{kij}` change sign across the data, and a free
  :math:`(\beta(\phi_k), c_\mathrm{offset}(\phi_k))` pair per angle can
  absorb much of the angle dependence.

The optimiser then finds it easier to adjust the per-angle scaling than to
drive :math:`\dot{\gamma}_0` toward its true value. The result is parameter
collapse: :math:`\dot{\gamma}_0` floats to its lower bound.

The five-layer defence
----------------------

The :class:`~xpcsjax.optimization.nlsq.anti_degeneracy_controller.AntiDegeneracyController`
orchestrates five complementary mechanisms. The layers are not redundant:
each addresses a different root cause and they compose.

Layer 1 -- Per-angle reparameterisation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Module:** :mod:`xpcsjax.optimization.nlsq.per_angle_mode`.
**Class:** :class:`~xpcsjax.optimization.nlsq.per_angle_mode.PerAngleScalingPlan`
(resolved by :func:`~xpcsjax.optimization.nlsq.per_angle_mode.resolve_per_angle_mode`).

This layer attacks the structural degeneracy by reducing the dimension of
the per-angle scaling space. Three resolved modes are available, selected
through the ``per_angle_mode`` setting (the ``auto`` token resolves to one of
them):

* ``constant`` -- per-angle :math:`(\beta(\phi_k), c_\mathrm{offset}(\phi_k))`
  are estimated from data quantiles and held **fixed** during the fit. Only
  the physical parameters are optimised. Total parameters: physical only.
* ``averaged`` -- computes the quantile estimates, averages them to a single
  :math:`(\bar{\beta}, \bar{c}_\mathrm{offset})`, and optimises these two
  averaged scalars together with the physical parameters. This is what
  ``auto`` (the default) resolves to for :math:`N_\phi \geq 3`. On the
  ``laminar_flow`` hybrid-streaming path, for the fits that stream (see
  :doc:`heterodyne_memory_strategy`), the starting pair is instead the
  weighted linear least-squares solution at the starting physics, clipped to
  its bounds. The quantile mean is kept if the two columns of that problem are
  dependent or the solution is not cheaper (if the quantile estimate fails,
  the mean of the initial per-angle values takes its place).
* ``individual`` -- each angle has independent
  :math:`(\beta(\phi_k), c_\mathrm{offset}(\phi_k))`, adding
  :math:`2 N_\phi` free parameters. This is what ``auto`` resolves to for
  :math:`N_\phi < 3`; also usable as a post-hoc refinement of an
  ``averaged``-mode fit.

The quantile estimation underlying ``constant`` and ``averaged`` exploits the
Siegert plateau:

* At small lags (\ :math:`\Delta t \to 0`),
  :math:`c_2 \to \beta + c_\mathrm{offset}` (the ceiling).
* At large lags (\ :math:`\Delta t \to \infty`), :math:`c_2 \to c_\mathrm{offset}`
  (the floor).

The 90th percentile of small-lag values gives a robust ceiling, the 10th
percentile of large-lag values gives a robust floor, and
:math:`\beta = \text{ceiling} - \text{floor}` follows. Quantiles are used
instead of min / max for outlier robustness.

**Parameter count for a 23-angle laminar-flow fit**:

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Mode
     - Parameters
     - Notes
   * - ``constant``
     - 7
     - Scaling fixed from quantiles; fastest convergence.
   * - ``averaged``
     - 9
     - 7 physical + 2 averaged scaling; what ``auto`` (the recommended
       default) resolves to for :math:`N_\phi \geq 3`.
   * - ``individual``
     - 53
     - 7 physical + 46 per-angle; high degeneracy risk. ``auto`` resolves
       to this for :math:`N_\phi < 3`.

Layer 2 -- Hierarchical two-stage optimisation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Module:** :mod:`xpcsjax.optimization.nlsq.hierarchical`.
**Class:** :class:`~xpcsjax.optimization.nlsq.hierarchical.HierarchicalOptimizer`.

This layer stops the scaling block from absorbing the physical signal by
alternating between two
optimisation stages that operate on disjoint parameter blocks.

**Stage 1 --- physical parameters only.** Per-angle scaling parameters are
frozen at their current values. The bounded L-BFGS solver receives the full
gradient signal on :math:`(D_0, \alpha, D_\mathrm{offset},
\dot{\gamma}_0, \beta_\gamma, \dot{\gamma}_\mathrm{offset}, \phi_0)`
without dilution from the scaling block.

**Stage 2 --- per-angle parameters only.** Physical parameters are frozen at
the Stage 1 result. The per-angle parameters adjust to match the fixed
physics model.

The two stages alternate until the change in the physical parameter block
falls below the outer tolerance or the maximum outer iteration count is
reached. The alternation prevents either block from absorbing signal that
properly belongs to the other.

Layer 3 -- Adaptive CV-based regularisation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Module:** :mod:`xpcsjax.optimization.nlsq.adaptive_regularization`.
**Class:** :class:`~xpcsjax.optimization.nlsq.adaptive_regularization.AdaptiveRegularizer`.

Classical variance-penalty regularisation
:math:`L_\mathrm{reg} = \lambda\,\mathrm{Var}(\text{params})\cdot N` is
typically swamped by the data loss and contributes a negligible fraction
(\ :math:`\sim 0.01\%`) of the total objective. Layer 3 replaces it with a
relative penalty based on the coefficient of variation,

.. math::
   :label: ad_cv

   \mathrm{CV} \;=\; \frac{\mathrm{std}(\text{params})}{|\mathrm{mean}(\text{params})|},
   \qquad
   L_\mathrm{reg} \;=\; \lambda \cdot \mathrm{CV}^2 \cdot \mathrm{MSE} \cdot N.

With :math:`\lambda` auto-tuned so that the penalty contributes a target
fraction (typically :math:`10\%`) of MSE at a target CV (typically
:math:`0.10`), the regularisation becomes scale-invariant, physically
interpretable, and large enough to actually constrain the optimisation.

Layer 4 -- Gradient collapse monitor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Module:** :mod:`xpcsjax.optimization.nlsq.gradient_monitor`.
**Class:** :class:`~xpcsjax.optimization.nlsq.gradient_monitor.GradientCollapseMonitor`.

The fourth layer monitors the optimisation in real time and detects
**gradient collapse** --- the state in which physical-parameter gradients
become negligible compared to per-angle gradients. The detection criterion
is

.. math::
   :label: ad_ratio

   \mathrm{ratio}
   \;=\; \frac{\|\nabla_\mathrm{physical} L\|}{\|\nabla_\mathrm{per\text{-}angle} L\|}.

When :math:`\mathrm{ratio} < \tau` (default :math:`10^{-2}`) for
:math:`N_c` consecutive iterations (default :math:`5`), collapse is
declared and recorded.

.. important::

   **Layer 4 is strictly observational in the wired solve path.** The
   per-iteration callback actually passed to the NLSQ solver
   (:func:`~xpcsjax.optimization.nlsq.gradient_monitor.build_gradient_collapse_callback`)
   feeds the monitor and always returns ``None`` -- monitor-on and
   monitor-off produce a bit-identical fit trajectory. ``response_mode``
   (``"warn"`` / ``"hierarchical"`` / ``"reset"`` / ``"abort"``, default
   ``"hierarchical"``) is logged and surfaced in diagnostics for a human or a
   post-hoc caller to act on -- no code changes the running solve in response
   to a collapse. Treat collapse detection as a diagnostic signal (log it,
   inspect ``nlsq_diagnostics["gradient_monitor"]``), not as an active
   intervention. If a collapsed in-memory fit was retried (see
   ``recovery_actions``), the block covers the first solve and its retries
   together.

Layer 5 -- Shear-sensitivity weighting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Module:** :mod:`xpcsjax.optimization.nlsq.shear_weighting`.
**Class:** :class:`~xpcsjax.optimization.nlsq.shear_weighting.ShearSensitivityWeighting`.

The fifth layer weights residuals according to their sensitivity to the
shear parameter. The shear-term gradient at angle :math:`\phi` vanishes at
:math:`\cos(\phi - \phi_0) = 0` and, for a small shear argument, grows with
:math:`|\cos(\phi - \phi_0)|` (see above). The weight assigned to angle
:math:`\phi` uses :math:`|\cos|` as a heuristic proxy for that
sensitivity:

.. math::
   :label: ad_weight

   w(\phi)
   \;=\; w_\mathrm{min}
   + (1 - w_\mathrm{min})\,
     \bigl|\cos(\phi - \phi_0)\bigr|^{\,a},

with defaults :math:`w_\mathrm{min} = 0.3` and exponent :math:`a = 1.0`.
The weights are normalised so that their mean equals one, preserving the
loss scale.

The effect is to amplify residuals at shear-sensitive angles
(\ :math:`\phi \approx \phi_0` or :math:`\phi \approx \phi_0 + \pi`) and
attenuate residuals at shear-insensitive angles
(\ :math:`\phi \approx \phi_0 \pm \pi/2`). The weight is symmetric under
:math:`\phi \to \phi + \pi`. It does not flip any gradient sign; it raises
the share of the loss carried by the angles that constrain
:math:`\dot{\gamma}_0`.

.. note::

   Layer 5 is **gated to** ``laminar_flow`` **only**. The
   :math:`|\cos(\phi - \phi_0)|` weighting is derived from the laminar shear
   gradient :math:`\partial g_1 / \partial \dot{\gamma}_0`, which carries a
   factor :math:`\cos(\phi - \phi_0)` times an odd function of
   :math:`\cos(\phi - \phi_0)\,\Gamma`. It is meaningful only where a shear
   rate appears in the kernel:

   * ``static_isotropic`` / ``static_anisotropic`` --- no flow direction and
     no shear-sensitivity peak, so L5 is gated off (the static degeneracy is
     handled structurally by Layers 1--4).
   * ``two_component`` (heterodyne) --- has its **own** velocity/flow term
     (:math:`v_0`, :math:`v_\mathrm{offset}`, :math:`\phi_{0,\mathrm{het}}`),
     but it is *structurally different* from laminar_flow's shear rate, so the
     laminar weighting does not transfer; the angular information is already
     well distributed across :math:`\phi`.

   The gating is declared in ``_LAYER_GATES`` inside
   :mod:`xpcsjax.optimization.nlsq.anti_degeneracy_controller`. Note that
   ``is_layer_active()`` returns ``True`` for every layer when
   ``analysis_mode`` is ``None`` (the homodyne characterisation gate's path),
   so the gating does not affect the ``rtol=1e-10`` parity baselines.

Layer-by-layer coverage by optimisation path
--------------------------------------------

The five layers compose differently depending on the optimisation path. For
``two_component`` paths see :doc:`heterodyne_anti_degeneracy`.

.. list-table:: Layer coverage by optimisation path
   :header-rows: 1
   :widths: 32 14 14 14 14 14

   * - Path
     - Layer 1
     - Layer 2
     - Layer 3
     - Layer 4
     - Layer 5
   * - Local NLSQ, in memory, homodyne modes (also each multistart start of that size)
     - yes
     - --
     - --
     - observes
     - --
   * - Stratified least squares (>= 1M points), ``laminar_flow``
     - yes
     - ``execute_layers`` only (``individual``)
     - inside that L2 solve only
     - --
     - --
   * - Hybrid streaming, ``laminar_flow`` (``averaged``, ``constant``)
     - yes
     - --
     - inactive (no penalty)
     - observes (``averaged``)
     - --
   * - Hybrid streaming, ``laminar_flow`` (``individual``)
     - yes
     - yes
     - yes
     - observes
     - yes (:math:`N_\phi > 3`)
   * - CMA-ES escape
     - yes
     - --
     - --
     - --
     - yes (``laminar_flow``, :math:`N_\phi > 3`)

Layers 2--4 are specific to gradient-based solves and do not run in the CMA-ES
search. Layer 5 does: for ``laminar_flow`` the per-angle weights are folded into
``sigma``. On this path the angles are converted to radians twice (kept for
upstream parity), so the weights are nearly uniform. Layer 1 (parameter-space reduction) is, however, essential for
CMA-ES too --- it reduces the search dimension from :math:`53` to
:math:`9` for a 23-angle laminar-flow fit and is the difference between a
tractable and an intractable global search.

The hybrid-streaming rows cover only the ``laminar_flow`` fits that stream.
In ``individual`` mode, shear weighting turns Layer 2 on even with
``hierarchical.enable: false`` (a warning is logged), unless
``anti_degeneracy.enable`` is false, which switches Layers 2--5 off. ``averaged`` and
``constant`` fits skip Layer 2 and apply no shear weighting. Layer 4 also observes a
``constant`` fit whose quantile estimate fails, because the scaling pair is
then optimised.

With Layer 3 enabled (the default), ``averaged`` and ``constant`` fits still build the regularizer, so
``info["anti_degeneracy"]["adaptive_regularization_enabled"]`` is ``True``. The
solve carries no penalty, and ``nlsq_diagnostics["regularization_active"]`` is
``False``. In ``averaged`` mode, and wherever else the scaling pair is
optimised, any variance group holds a single parameter, so its variance is zero.
Frozen ``constant`` scaling has no variance group.

Layer activation by analysis mode
---------------------------------

Only Layer 5 is gated by ``analysis_mode``; Layers 1--4 are available in every
mode (their *effect* still depends on configuration and per-angle mode). The
following table shows which layers a mode can run (the hard gate), independent
of the config-level enable flags:

.. list-table:: Layer availability by analysis mode (the gate)
   :header-rows: 1
   :widths: 28 12 12 12 12 12

   * - Mode
     - L1
     - L2
     - L3
     - L4
     - L5
   * - ``static_isotropic``
     - yes
     - yes
     - yes
     - yes
     - **no**
   * - ``static_anisotropic``
     - yes
     - yes
     - yes
     - yes
     - **no**
   * - ``laminar_flow``
     - yes
     - yes
     - yes
     - yes
     - **yes**
   * - ``two_component``
     - yes
     - yes
     - yes
     - yes
     - **no**

Recommended per-mode setup (template defaults)
----------------------------------------------

The four shipped templates under ``xpcsjax/config/templates/`` carry the
maintainer-tuned defaults below. They optimise for **fit robustness**. A switch
that is on takes effect only on the paths listed in the coverage table above.

.. list-table:: Recommended anti-degeneracy configuration per mode
   :header-rows: 1
   :widths: 18 16 13 13 18 13

   * - Mode
     - ``per_angle_mode``
     - L2
     - L3
     - L4 response
     - L5
   * - ``static_isotropic``
     - ``individual`` (pinned)
     - off
     - on
     - ``hierarchical``
     - n/a
   * - ``static_anisotropic``
     - ``individual`` (pinned)
     - off
     - on
     - ``hierarchical``
     - n/a
   * - ``laminar_flow``
     - ``auto``
     - **on**
     - on
     - ``hierarchical``
     - **on**
   * - ``two_component``
     - ``auto``
     - **on**
     - on
     - ``hierarchical``
     - n/a

Notes on the recommendations:

* **L1** is always the primary defense. For ``static_isotropic`` it is the
  *only* one that matters (the static modes pin ``per_angle_mode`` to
  ``"individual"``; the 3-parameter physics problem is unimodal).
* **The L4 response does not drive L2.** ``gradient_response_mode:
  "hierarchical"`` records that collapse *should* escalate into Layer 2 --
  but see the Layer 4 note above: the production callback never actually
  triggers this escalation. All four templates use the default response,
  ``hierarchical``, including the static ones with L2 off.
* **In** ``laminar_flow``, **L2 is built only for** ``individual`` **scaling.**
  When ``auto`` resolves to ``averaged``, the L2 switch has no effect.
* **L3 is inert in** ``auto``-**averaged mode.** With a single shared
  ``(contrast, offset)`` pair there is only one scaling group, so the
  cross-group CV penalty is identically zero. L3 only bites once there are
  :math:`\geq 2` groups (``individual``).
* **CMA-ES** (a separate escape path, not a layer) is rarely needed for static
  modes and more often useful for ``laminar_flow`` and ``two_component`` (14-D, wide
  parameter scales). It is off by default; enable it in the config.

Configuration
-------------

The controller is configured by an
:class:`~xpcsjax.optimization.nlsq.anti_degeneracy_controller.AntiDegeneracyConfig`
dataclass, built via ``AntiDegeneracyConfig.from_dict()`` from the mode
YAML's ``anti_degeneracy:`` block. **The YAML shape is nested** (a
sub-mapping per layer); the flat ``layer_field`` names below are the
*Python dataclass attribute*, not the YAML key:

.. code-block:: yaml

   anti_degeneracy:
     enable: true                         # -> AntiDegeneracyConfig.enable; false switches L2-L5 off on every path
     per_angle_mode: "auto"               # "individual" | "constant" | "averaged" | "auto"
     constant_scaling_threshold: 3        # Nphi cutover: auto -> "averaged" at n_phi >= threshold, else "individual"
     execute_layers: false                # L2/L3 on the >=1M stratified-LS path only; laminar_flow and two_component templates set true

     hierarchical:                        # -> hierarchical_* fields
       enable: true                       # hierarchical_enable
       max_outer_iterations: 5            # hierarchical_max_outer_iterations
       outer_tolerance: 1.0e-6            # hierarchical_outer_tolerance
       physical_max_iterations: 100       # hierarchical_physical_max_iterations
       per_angle_max_iterations: 50       # hierarchical_per_angle_max_iterations

     regularization:                      # -> regularization_* fields
       enable: true                       # false switches L3 off
       mode: "relative"                   # regularization_mode: "absolute" | "relative" | "auto" | "none"
       lambda: 1.0                        # regularization_lambda
       target_cv: 0.10                    # regularization_target_cv
       target_contribution: 0.10          # regularization_target_contribution
       auto_tune_lambda: true             # regularization_auto_tune_lambda

     gradient_monitoring:                 # -> gradient_* fields
       enable: true                       # gradient_monitoring_enable
       ratio_threshold: 0.01              # gradient_ratio_threshold
       consecutive_triggers: 5            # gradient_consecutive_triggers

     shear_weighting:                     # -> shear_weighting_* fields (laminar_flow only)
       enable: true
       min_weight: 0.3
       alpha: 1.0

The two stage limits show the ``laminar_flow`` values. The ``two_component``
template sets both to ``null``: on its stratified least-squares path
(``execute_layers``) an absent or ``null`` limit means unlimited, while hybrid
streaming falls back to 100 and 50. See :doc:`heterodyne_anti_degeneracy`.

``enable``, ``per_angle_mode``, ``constant_scaling_threshold``, and
``execute_layers`` are the only top-level (non-nested) keys; every other
layer's settings live under its own sub-mapping. The full set of fields
and their nested-key mapping is enumerated in
:meth:`AntiDegeneracyConfig.from_dict()
<xpcsjax.optimization.nlsq.anti_degeneracy_controller.AntiDegeneracyConfig.from_dict>`.

Usage
-----

The defence is wired into :func:`xpcsjax.optimization.nlsq.fit_nlsq`. Which
layers run depends on the solve path (see the coverage table above), the
per-layer enable flags and the resolved ``per_angle_mode``. A typical invocation
is:

.. code-block:: python

   from xpcsjax import fit_nlsq, load_xpcs_data

   data = load_xpcs_data("config.yaml")
   # analysis_mode ("laminar_flow") and per_angle_mode ("auto", the default)
   # are set in the config (ConfigManager / YAML), not passed as kwargs.
   result = fit_nlsq(data, "config.yaml")

The fitted parameter vector and the per-angle scaling are stored on
:class:`~xpcsjax.optimization.nlsq.results.OptimizationResult`. Diagnostics
including the gradient-monitor decisions and the per-angle CV are exposed
through the ``nlsq_diagnostics`` attribute (streaming / out-of-core and
stratified paths additionally populate ``streaming_diagnostics`` /
``stratification_diagnostics``).

When to use which mode
----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Mode
     - Recommended when
   * - ``auto``
     - Default for all production runs (\ :math:`N_\phi \geq 3`).
   * - ``constant``
     - Debugging, or when the quantile estimate is known to be reliable
       and speed matters most.
   * - ``averaged``
     - A single shared contrast/offset is adequate and you want it
       optimised rather than frozen; what ``auto`` resolves to for
       :math:`N_\phi \geq 3`.
   * - ``individual``
     - Post-hoc refinement only, initialised from an ``auto`` result.
       Never as a first attempt for :math:`N_\phi > 6`.

.. seealso::

   * :doc:`homodyne_model` -- the laminar-flow kernel that motivates the
     defence.
   * :doc:`heterodyne_model` -- the two-component kernel; Layer 5 is
     gated off in this mode.
   * :doc:`transport_coefficient` -- how :math:`J(t)` enters the residual.
   * :doc:`/advanced/anti_degeneracy` -- engineering-oriented
     companion page covering tuning and diagnostics.
   * :mod:`xpcsjax.optimization.nlsq.anti_degeneracy_controller` -- the
     orchestrator.
   * :mod:`xpcsjax.optimization.nlsq.per_angle_mode` -- Layer 1.
   * :mod:`xpcsjax.optimization.nlsq.hierarchical` -- Layer 2.
   * :mod:`xpcsjax.optimization.nlsq.adaptive_regularization` -- Layer 3.
   * :mod:`xpcsjax.optimization.nlsq.gradient_monitor` -- Layer 4.
   * :mod:`xpcsjax.optimization.nlsq.shear_weighting` -- Layer 5.
   * :doc:`citations` -- references for the underlying physics.
