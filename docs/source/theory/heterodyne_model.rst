.. _theory_heterodyne_model:

Heterodyne Model
================

When a sample contains multiple scattering populations with different
dynamics --- a flowing band and an arrested band, a sample volume and a
reference volume --- the intensity correlation function picks up
cross-correlation contributions whose oscillatory pattern encodes the
relative velocity directly. The ``two_component`` mode in
:class:`xpcsjax.core.HeterodyneModel` implements this generalisation of
the Siegert relation, following the multi-component derivation of
[He2024]_ (SI Appendix section 2.F) as restated and applied in
[He2025]_ (main text Eqs. 1--3).

This page derives the two-component kernel, lists the 14 physical parameters
together with the 2 scaling parameters, and describes the multi-angle dispatch,
which returns a single
:class:`~xpcsjax.optimization.nlsq.results.OptimizationResult` with per-angle
detail recorded under ``nlsq_diagnostics``.

.. note::

   The general :math:`N`-component reduction below (Eqs. :eq:`het_field`--
   :eq:`het_f2`) follows [He2024]_ (main text Eq. 14; SI Appendix section
   2.F, Eqs. S99, S101, S102, S106, S107, S126). [He2025]_'s own
   Materials and Methods (main text Eqs. 1--3) restates the specialised
   :math:`N=2` homodyne (Eq. 1) and heterodyne (Eq. 2, with the :math:`f^2`
   normalisation as Eq. 3) forms directly, explicitly citing [He2024]_ SI
   Appendix sections 2.E/2.F for "the complete derivation." Earlier
   revisions of this page cited only [He2025]_ with a fabricated locator
   ("SI Section F, Eqs. S-77 through S-98") -- that specific locator was
   wrong: no such section/equations exist in the [He2025]_ SI PDF as
   published (``pnas.2514216122.sapp.pdf``, verified page-by-page and by
   full-text search -- it contains only the single-component
   colloidal-yielding characterization, simulation methods, and figures
   S1--S24; no equation is labelled beyond ``[1]``--``[8]``, all in the
   main text). [He2025]_'s own main text says its SI Appendix "briefly
   derives" both the laminar-flow and shear-banding/heterodyne forms --
   that specific claim about its own SI's contents could not be confirmed
   in the SI PDF checked here. What *is* directly confirmed is that
   [He2025]_'s main text (Materials and Methods, Eqs. 1--3) legitimately
   restates the two-component formula.

Multi-component scattered field
-------------------------------

For :math:`N` distinguishable scattering components, the total scattered
field at wavevector :math:`\mathbf{q}` and time :math:`t` is ([He2024]_ SI
Appendix section 2.F; restated for :math:`N=2` in [He2025]_ Eqs. 1--3):

.. math::
   :label: het_field

   E(\mathbf{q}, t) \;=\;
   \sum_{n=1}^{N} x_n(t)\, E_n(\mathbf{q}, t),

where :math:`x_n(t)` is the field amplitude fraction of component
:math:`n` and :math:`E_n(\mathbf{q}, t)` is its scattered field. Each
component has its own transport coefficient :math:`J_n(t)` and mean
velocity :math:`\langle v_n(t)\rangle`.

Two key assumptions ([He2024]_ SI Appendix section 2.F) close the derivation:

1. **Uniform scattering contrast.** All components scatter with the same
   contrast factor, so that intensity fractions are determined solely by the
   composition :math:`x_n(t)`.
2. **No cross-composition spatial correlation.** The positions of
   particles in different components are statistically independent, and
   therefore cross-component field correlations vanish.

General N-component correlation
-------------------------------

Under the two assumptions above, the second-order two-time correlation of
the multi-component intensity is ([He2024]_ main text Eq. 14):

.. math::
   :label: het_cN

   c_2(\mathbf{q}, t_1, t_2)
   \;=\; 1 + \frac{\beta}{f^2(t_1, t_2)}
   \sum_{n=1}^N \sum_{m=1}^N
       x_n(t_1)\, x_n(t_2)\, x_m(t_1)\, x_m(t_2)\;
       A_{nm}(t_1, t_2),

where the cross-correlation amplitude is

.. math::
   :label: het_Anm

   A_{nm}(t_1, t_2)
   \;=\;
   \exp\!\left(-\tfrac{q^2}{2}\!\int_{t_1}^{t_2}
       \left[J_n(t') + J_m(t')\right] dt'\right)
   \,
   \cos\!\left(q\,\cos\varphi\!\int_{t_1}^{t_2}
       \left[\langle v_n(t')\rangle
            - \langle v_m(t')\rangle\right] dt'\right).

Here :math:`\beta` is the speckle contrast, :math:`\varphi` is the angle
between the velocity and the scattering vector, and the normalisation
factor :math:`f^2` is

.. math::
   :label: het_f2

   f^2(t_1, t_2)
   \;=\;
   \left[\sum_{n=1}^N x_n^2(t_1)\right]
   \left[\sum_{n=1}^N x_n^2(t_2)\right].

**Physical interpretation.** Each :math:`A_{nm}` is the interference between
components :math:`n` and :math:`m`. The cosine factor oscillates when the
two populations drift apart (non-zero relative velocity
:math:`\Delta v_{nm}`), producing characteristic fringes in the :math:`c_2`
matrix. Same-component terms (:math:`n = m`) have zero velocity difference
and their cosine factor is unity, so :math:`A_{nn}` is a pure diffusive
decay.

Two-component (reference + sample) kernel
-----------------------------------------

:class:`xpcsjax.core.HeterodyneModel` implements the :math:`N = 2`
specialisation with a **reference** component (:math:`r`) and a **sample**
component (:math:`s`):

* **Reference** (:math:`r`): static scatterer with transport
  :math:`J_r(t)` and zero mean velocity.
* **Sample** (:math:`s`): moving scatterer with transport :math:`J_s(t)`,
  mean velocity :math:`\langle v(t)\rangle`, and flow angle :math:`\varphi`.

The sample fraction is :math:`x_s(t) \in [0, 1]` and the reference fraction
is :math:`x_r(t) = 1 - x_s(t)`. The two-time correlation
([He2024]_ SI Appendix section 2.F; [He2025]_ Eq. 2) is

.. math::
   :label: het_c2_two_comp

   c_2(\mathbf{q}, t_1, t_2)
   \;=\; 1 + \frac{\beta}{f^2}
   \Bigl[
     \bigl[x_r(t_1)\, x_r(t_2)\bigr]^2 A_{rr}
     \;+\;
     \bigl[x_s(t_1)\, x_s(t_2)\bigr]^2 A_{ss}
     \;+\;
     2\, x_r(t_1)\, x_r(t_2)\, x_s(t_1)\, x_s(t_2)\, A_{rs}
   \Bigr],

with

.. math::

   A_{rr} &= \exp\!\left(-q^2 \!\int_{t_1}^{t_2} J_r(t')\, dt'\right), \\
   A_{ss} &= \exp\!\left(-q^2 \!\int_{t_1}^{t_2} J_s(t')\, dt'\right), \\
   A_{rs} &= \exp\!\left(-\tfrac{q^2}{2}\!\int_{t_1}^{t_2}
                \left[J_r(t') + J_s(t')\right] dt'\right)
            \cos\!\left(q\cos\varphi\!\int_{t_1}^{t_2}
                \langle v(t')\rangle\, dt'\right).

.. note::

   [He2025]_ Eq. 2 (Materials and Methods) presents this same result for
   the "static reference" case discussed in its main text
   (:math:`v_r = 0`, :math:`J_r(t) = 0`), where :math:`A_{rr} \equiv 1`
   collapses out and a single shared decay envelope
   :math:`e^{-q^2\int J(t)\,dt}` multiplies the whole bracket. The general
   form above keeps :math:`A_{rr}`, :math:`A_{ss}`, :math:`A_{rs}` as
   independent decays, matching :class:`xpcsjax.core.HeterodyneModel`,
   which fits both :math:`J_r(t)` and :math:`J_s(t)` as free branches
   (see the parameter table below) rather than pinning the reference to
   :math:`J_r \equiv 0`.

The three contributions admit a clean physical reading:

**Reference self-correlation** -- a monotonic diffusive decay set by the
internal dynamics of the reference scatterers.

**Sample self-correlation** -- a monotonic diffusive decay set by the
sample's transport coefficient; typically faster than the reference because
of flow-enhanced transport.

**Cross-correlation** -- the signature heterodyne term. The cosine factor
produces oscillations whose frequency is proportional to
:math:`q\cos\varphi\,\langle v\rangle`, the projection of the sample
velocity onto the scattering vector. The oscillation amplitude is modulated
by the geometric mean of the transport decays and is maximised when the
reference and sample fractions are balanced (:math:`x_s \approx 0.5`).

Normalisation
-------------

The factor :math:`f^2` in :eq:`het_c2_two_comp` ensures
:math:`c_2(\mathbf{q}, t, t) = 1 + \beta` on the diagonal. For the
two-component system ([He2025]_ Eq. 3),

.. math::

   f^2(t_1, t_2) \;=\;
     \left[x_s^2(t_1) + x_r^2(t_1)\right]
     \!\cdot\!
     \left[x_s^2(t_2) + x_r^2(t_2)\right].

This accounts for the fact that the total scattered intensity is *not*
simply the sum of individual intensities when the component fractions are
time-dependent.

Angle dependence
----------------

The flow angle :math:`\varphi` controls the projection of velocity onto the
scattering direction:

* :math:`\varphi = 0` (scattering vector parallel to flow): maximum velocity
  sensitivity, :math:`\cos\varphi = 1`.
* :math:`\varphi = \pi/2` (scattering vector perpendicular to flow): zero
  velocity sensitivity, :math:`\cos\varphi = 0`, and the kernel reduces to
  a purely diffusive two-component model.

Measuring at many detector angles therefore samples different projections of
the velocity and constrains the cross-term phase from many independent
observations. xpcsjax exploits this through multi-angle joint fitting; see
:ref:`het_dispatch` below.

Equilibrium projection (one-time form)
--------------------------------------

If the composition fractions, the transport coefficients, and the velocity
are all time-independent, :eq:`het_c2_two_comp` reduces to a function of
the lag :math:`\tau = t_2 - t_1` only. With the equilibrium **intensity**
sample fraction :math:`x \equiv I_s / (I_s + I_r) = x_s^2/(x_s^2+x_r^2)`
([He2024]_ SI Appendix section 2.F) -- note this is *not* the amplitude
fraction :math:`x_s(t)` used above; the substitution absorbs the
:math:`f^2` normalisation of :eq:`het_f2` exactly, which is why no explicit
:math:`f^2` term appears below:

.. math::
   :label: het_g2_eq

   g_2(q, \tau)
   \;=\; 1 + \beta
   \left[
     (1 - x)^2 \exp\!\left(-q^2 \!\int_0^\tau J_r(t')\, dt'\right)
     + x^2 \exp\!\left(-q^2 \!\int_0^\tau J_s(t')\, dt'\right)
     + 2\, x(1 - x)
       \exp\!\left(-\tfrac{q^2}{2}\!\int_0^\tau
         \left[J_r(t') + J_s(t')\right] dt'\right)
       \cos\!\left(q\cos\varphi \!\int_0^\tau
         \langle v(t')\rangle\, dt'\right)
   \right].

.. important::

   xpcsjax **always evaluates the integrals numerically**, even when the
   model parameters are time-independent. It uses cumulative trapezoidal
   integration over a grid assumed uniform with spacing ``dt``:
   :math:`\int_{t_i}^{t_j} f\,dt' \approx \Delta t \sum_{k=i}^{j-1}
   \tfrac12 (f_k + f_{k+1})`. The grid index sets the step, not the stored
   time stamps. In the heterodyne kernel:

   * :math:`J_{r,s}(t_k) = \max(D_0 t_k^\alpha + D_\mathrm{offset},\, 0)`,
     with :math:`t^\alpha` set to 0 at :math:`t = 0` for **every**
     :math:`\alpha`, including :math:`\alpha = 0`. The same rule applies to
     :math:`v_0 t^{v_\beta}` in the velocity. So :math:`J(0) = D_\mathrm{offset}`
     and :math:`\langle v(0)\rangle = v_\mathrm{offset}`, even for
     :math:`\alpha = v_\beta = 0`, where the formula gives
     :math:`D_0 + D_\mathrm{offset}` and :math:`v_0 + v_\mathrm{offset}`.
     (The homodyne kernel instead clamps :math:`t` to :math:`\Delta t/2`.)
   * Transport integrals are taken in absolute value as
     :math:`\sqrt{x^2 + 10^{-12}}`, including on the diagonal.
   * The velocity integral is signed and not floored; it enters only through
     the cosine.

   A closed form does exist for the power law:
   :math:`\int_{t_1}^{t_2} J\,dt' = D_0 (t_2^{\alpha+1} - t_1^{\alpha+1})/(\alpha+1)
   + D_\mathrm{offset}(t_2 - t_1)` for :math:`\alpha \neq -1` and
   :math:`J \geq 0`. Where :math:`J` is smooth on :math:`[t_1, t_2]` and
   :math:`t_1 > 0`, the trapezoidal sum approximates it with an
   :math:`O(\Delta t^2)` error. Near :math:`t = 0` with :math:`\alpha < 0`
   it does not converge at that rate, and for :math:`\alpha \leq -1` the
   exact integral from 0 diverges. xpcsjax keeps the trapezoidal sum.

   Because of the :math:`t = 0` rule, a time grid that starts at
   :math:`t = 0` breaks the lag-only reduction :eq:`het_g2_eq` in the first
   interval, even for time-independent parameters. In a check with
   :math:`\alpha_r = \alpha_s = v_\beta = 0` on :math:`t = 0, 1, \dots, 5`,
   :math:`c_2[0,1] = 1.4718` while :math:`c_2[1,2] = c_2[2,3] = 1.0523`.

The 14 physics parameters
-------------------------

The ``two_component`` mode separates the dynamics into a reference branch,
a sample branch, the velocity profile, and the composition history. Each
branch has the same power-law-plus-offset structure as the homodyne kernel
(:eq:`hm_Dt` and :eq:`hm_gamma_dot`):

.. list-table:: 14 physical parameters in ``two_component`` mode
   :header-rows: 1
   :widths: 22 22 56

   * - Block
     - Symbol
     - Role
   * - Reference transport
     - :math:`D_{0,r}`
     - Reference diffusion prefactor.
   * -
     - :math:`\alpha_r`
     - Reference diffusion exponent.
   * -
     - :math:`D_{\mathrm{offset},r}`
     - Reference diffusion background.
   * - Sample transport
     - :math:`D_{0,s}`
     - Sample diffusion prefactor.
   * -
     - :math:`\alpha_s`
     - Sample diffusion exponent.
   * -
     - :math:`D_{\mathrm{offset},s}`
     - Sample diffusion background.
   * - Velocity profile
     - :math:`v_0`
     - Velocity prefactor. With :math:`q` in :math:`\text{\AA}^{-1}`, its
       units are :math:`\text{\AA}\,\mathrm{s}^{-(1+v_\beta)}`, so that
       :math:`\langle v\rangle` is in :math:`\text{\AA}/\mathrm{s}`. The
       registry's :math:`\text{\AA}/\mathrm{s}` holds at :math:`v_\beta = 0`.
       Bounds :math:`[0, 10^6]`.
   * -
     - :math:`v_\beta` (:math:`\beta_v` in kernel docstrings)
     - Velocity time exponent (registry bounds :math:`[0, 2]`).
   * -
     - :math:`v_\mathrm{offset}`
     - Velocity background.
   * - Composition (sample fraction)
     - :math:`f_0`
     - Sample-fraction amplitude coefficient.
   * -
     - :math:`f_1`
     - Sample-fraction rate coefficient.
   * -
     - :math:`f_2`
     - Sample-fraction time-shift coefficient.
   * -
     - :math:`f_3`
     - Sample-fraction offset coefficient.
   * - Flow angle
     - :math:`\varphi_0` (registry name ``phi0_het``)
     - Flow-direction offset relative to the per-angle detector position
       (**degrees**, bounds :math:`[-10, 10]`).

The composition (sample-fraction) block does not use a closed-form
relaxation model. :class:`xpcsjax.core.HeterodyneModel` computes the
time-dependent sample fraction as a softplus-clipped exponential,

.. math::
   :label: het_fraction

   u(t) &= f_0\, e^{f_1 (t - f_2)} + f_3, \\
   u_\mathrm{lo}(t) &= \tfrac{1}{k}\,\ln\!\bigl(1 + e^{k u(t)}\bigr), \\
   x_s(t) &= 1 - \tfrac{1}{k}\,\ln\!\bigl(1 + e^{k (1 - u_\mathrm{lo}(t))}\bigr),
   \qquad k = 50,

implemented by ``xpcsjax.core.heterodyne_physics_kernel._fraction`` (via
``smooth_clip``; the exponent :math:`f_1 (t - f_2)` is first clipped to
:math:`\pm 700`). This is a smooth stand-in for
:math:`\mathrm{clip}(u, 0, 1)`, not equal to it. Its error is at most
:math:`\ln 2 / k \approx 0.0139`, reached at :math:`u = 0` and
:math:`u = 1`, and decays as :math:`e^{-k \min(u,\, 1-u)}/k` inside the
interval. :math:`x_s` never reaches exactly 0 or 1. The
:math:`f^2` normalisation in the kernel is floored at :math:`10^{-10}`. The
flow angle enters the cross-term phase as
:math:`\varphi = \mathrm{deg2rad}(\phi_k + \varphi_0)`, where
:math:`\phi_k` is the per-angle detector position (degrees) -- so
:math:`\varphi_0` is a small per-experiment calibration offset, not the
full angle between velocity and scattering vector.

Together with the per-angle scaling parameters
:math:`(\beta(\phi_k), c_\mathrm{offset}(\phi_k))` --- handled by the
anti-degeneracy controller exactly as in the homodyne model --- the total
optimised parameter count is mode-dependent: **14** for ``constant``
(frozen scaling), **16** for ``averaged`` (2 shared scaling parameters,
the ``auto`` default at :math:`n_\phi \geq 3`), and
:math:`14 + 2 n_\phi` for ``individual``.

.. _het_dispatch:

Multi-angle joint fitting
-------------------------

Heterodyne fits in xpcsjax share the 14 physics parameters across all
:math:`\phi` sectors while allowing the per-angle scaling to vary
according to the chosen anti-degeneracy mode (``auto``, ``constant``,
``averaged``, or ``individual``). The per-angle reparameterisation in
:mod:`xpcsjax.optimization.nlsq.per_angle_mode` collapses the per-angle
:math:`\beta(\phi)` and :math:`c_\mathrm{offset}(\phi)` scaling onto a
small, shared set of parameters, which is especially useful for heterodyne
because the oscillatory cross term carries genuine angular signal that the
controller must not smear into per-angle nuisance variation.

The dispatch returns a single
:class:`xpcsjax.optimization.nlsq.results.OptimizationResult`. Its
``nlsq_diagnostics`` records the per-angle chi-squared (``chi2_per_angle``);
``reconstruct_per_angle_scaling`` (in
:mod:`xpcsjax.optimization.nlsq.heterodyne_views`) returns the per-angle contrast
and offset. The 14 physics parameters are shared across angles by construction,
since they are jointly fit.

Oscillatory diagnostics
-----------------------

The presence of oscillatory fringes in the measured :math:`c_2(t_1, t_2)`
as a function of the lag :math:`\tau = t_2 - t_1` is a direct signature of
multi-component scattering. For constant velocities the cross term
oscillates in :math:`\tau` with frequency

.. math::

   \nu \;=\; \frac{q\,|\cos\varphi|\,|\langle v_n\rangle - \langle v_m\rangle|}{2\pi},

which gives the relative velocity between components, from which the individual
velocities can be extracted given the geometry. For time-dependent
velocities the phase is :math:`q\cos\varphi\int_{t_1}^{t_2}\Delta v\,dt'`,
and the local frequency changes with :math:`t_1`.

* **No oscillations:** single component, fit with
  :class:`xpcsjax.core.HomodyneModel`.
* **One frequency:** two-component (static + flowing) system, fit with
  :class:`xpcsjax.core.HeterodyneModel` (``two_component`` mode).
* **Multiple frequencies:** three or more components or shear banding;
  not implemented in v0.1.

.. note::

   :class:`xpcsjax.core.HeterodyneModel` is a fully public, Phase-6-complete
   lazy export (one of the seven top-level public symbols) with per-angle-mode
   parity. The physics modules under ``xpcsjax.core.heterodyne_*`` implement it.

Comparison with the homodyne model
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Feature
     - Homodyne (single component)
     - Heterodyne (two component)
   * - Physical parameters
     - 3 (static) or 7 (laminar flow)
     - 14
   * - Per-angle scaling
     - 0 (constant), 2 (averaged), 2\ :math:`N_\phi` (individual)
     - same as homodyne (controller-driven)
   * - :math:`c_2` shape
     - Monotone decay from the diagonal
     - Oscillatory cross fringes superposed on diffusive decays
   * - Applicable to
     - Homogeneous quiescent or laminar-flow sample
     - Static + flowing mixture (reference + sample geometry)
   * - Primary reference
     - [He2024]_
     - [He2024]_ (general derivation, SI 2.F); [He2025]_ (:math:`N=2`
       form restated, main text Eqs. 1--3)

.. seealso::

   * :doc:`homodyne_model` -- single-component kernel.
   * :doc:`correlation_functions` -- Siegert relation and :math:`c_2`.
   * :doc:`transport_coefficient` -- definition of :math:`J(t)`.
   * :doc:`anti_degeneracy` -- per-angle scaling and the five-layer defence.
   * :class:`xpcsjax.core.HeterodyneModel` -- JAX implementation.
   * :doc:`citations` -- including [He2024]_, [He2025]_.
