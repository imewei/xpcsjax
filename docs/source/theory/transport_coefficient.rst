.. _theory_transport_coefficient:

Transport Coefficient J(t)
==================================


The transport coefficient :math:`J(t)` is the central physical quantity in
the homodyne and heterodyne kernels implemented by xpcsjax. It encodes how
the variance of particle displacements grows in time and provides a direct
bridge between microscopic stochastic dynamics and macroscopic rheological
observables through a generalised Green--Kubo relation [He2024]_, [Kubo1966]_.
This page collects the three equivalent definitions of :math:`J(t)`, its
parameterisation in xpcsjax, the convention that links :math:`D_0` to the
Stokes--Einstein coefficient, and the way the resulting integral drives the
NLSQ residual.

Definition
----------

The transport coefficient admits three equivalent representations.

**Variance form** (definition):

.. math::
   :label: tc_J_variance

   J(t) \;=\; \frac{d}{dt}\,\mathrm{Var}\!\left[x(t)\right].

This is the instantaneous rate of growth of the mean-squared displacement
(MSD) of a particle at time :math:`t` ([He2024]_ Eq. S-38). Variance is
taken across an ensemble of particles, or equivalently across the noise
realisation of a Langevin trajectory.

**Covariance form**:

.. math::
   :label: tc_J_covariance

   J(t) \;=\; 2\,\mathrm{Cov}\!\left[x(t),\, v(t)\right],

where :math:`v(t) = \dot{x}(t)` is the instantaneous particle velocity. The
factor of 2 arises from the identity
:math:`\mathrm{Cov}[x, v] = \tfrac{1}{2}\,d\mathrm{Var}[x]/dt`.

**Green--Kubo form** (microscopic origin):

.. math::
   :label: tc_J_greenkubo

   J(t) \;=\; 2\!\int_0^t \mathrm{Cov}\!\left[v(t),\, v(t')\right] dt'.

Equation :eq:`tc_J_greenkubo` is the generalised Green--Kubo relation: the
transport coefficient is twice the integral of the velocity autocorrelation
function (VACF) from :math:`0` to :math:`t`. For a stationary process this
reduces to the classical
:math:`J = 2\!\int_0^\infty C_v(\tau)\, d\tau = 2 D`.

Physical interpretation
-----------------------

The transport coefficient :math:`J(t)` has units of
:math:`\text{length}^2 / \text{time}`, identical to a diffusion coefficient.
It measures how rapidly positional uncertainty accumulates at time
:math:`t`.

.. note::

   In equilibrium, :math:`J` is constant: :math:`J = 2 D`, where :math:`D` is
   the Stokes--Einstein diffusion coefficient. The transport-coefficient
   framework generalises this to **non-stationary** processes where
   :math:`J(t)` varies with time (aging, yielding, transient flow).

The quantity entering the correlation function (cf.
Equation :eq:`cf_c1_general` of :doc:`correlation_functions`) is

.. math::
   :label: tc_diffusion_integral

   \int_{t_1}^{t_2} J(t')\,dt'
   \;=\; \mathrm{Var}\!\left[x(t_2) - x(t_1)\right].

Integrating the variance growth rate over :math:`[t_1, t_2]` gives, by the
fundamental theorem of calculus, :math:`\mathrm{Var}[x(t_2)] -
\mathrm{Var}[x(t_1)]` exactly -- for *any* process. The further identity
with :math:`\mathrm{Var}[x(t_2) - x(t_1)]` shown above additionally
requires :math:`\mathrm{Cov}[x(t_1),\, x(t_2) - x(t_1)] = 0`, i.e. that the
increment past :math:`t_1` is uncorrelated with the state at :math:`t_1`
(a Markovian / independent-increment property). This holds for
processes of the form :math:`dx = \sqrt{J(t)}\,dW` (with :math:`x(0)`
uncorrelated with the noise), which is the model behind the xpcsjax
kernels. It fails, for example, for fractional Brownian motion and for the
Ornstein--Uhlenbeck processes in the table below. It is *not*
assumed anywhere in the numerical implementation, which only ever
evaluates the direct integral :math:`\int_{t_1}^{t_2} J(t')\,dt'`, never
a displacement-variance surrogate. This identification confirms that
:math:`J` directly controls how the
Debye--Waller factor of :math:`c_1` decays.

xpcsjax parameterisation
------------------------

xpcsjax parameterises a time-dependent diffusion rate as a power law with
offset,

.. math::
   :label: tc_D_model

   J(t) \;=\; D_0 \cdot t^\alpha + D_\mathrm{offset},

where

* :math:`D_0 > 0` is the diffusion prefactor;
* :math:`\alpha` is the anomalous exponent
  (:math:`\alpha = 0` Brownian, :math:`\alpha < 0` sub-diffusive aging,
  :math:`\alpha > 0` super-diffusive); the registry bounds it to
  :math:`[-2, 2]`, wider than the :math:`(-1, 1]` range often quoted for
  physically "ordinary" anomalous diffusion, to let the fit explore more
  extreme aging/super-diffusive regimes;
* :math:`D_\mathrm{offset}` is a constant background diffusion, bounded by
  the registry to :math:`[-10^5, 10^5]\,\text{\AA}^2/\mathrm{s}` -- not
  constrained to be non-negative (a small negative offset can absorb
  background-subtraction error in real data).

:math:`\int_{t_1}^{t_2} J(t')\,dt'` entering :math:`c_1` (and therefore
:math:`c_2` through the Siegert relation) is computed by cumulative
trapezoidal integration on a grid assumed uniform with the configured
spacing :math:`\Delta t` (``dt``):

.. math::
   :label: tc_integral_xpcsjax

   \int_{t_1}^{t_2} J(t')\, dt'
   \;\approx\;
   \Delta t \sum_{k=i}^{j-1} \tfrac{1}{2}\bigl(\tilde J_k + \tilde J_{k+1}\bigr),
   \qquad t_i = t_1,\ t_j = t_2.

The grid index sets the step. If the stored times are not spaced by
``dt``, the result is the integral over the index-spaced grid. The values
:math:`\tilde J_k` are
:math:`J(t_k)` with the floors given in :eq:`hm_trapezoid` (homodyne:
:math:`t` clamped to :math:`\max(\Delta t/2, 10^{-8})`, :math:`J` floored
at :math:`10^{-10}`) and in :doc:`heterodyne_model` (heterodyne:
:math:`t^\alpha := 0` at :math:`t = 0`, :math:`J` floored at 0). The
parameter :math:`D_\mathrm{offset}` may be negative, but the kernels never
integrate a negative :math:`J`.

The homodyne geometric factors :math:`q^2 \Delta t / 2` and
:math:`q L \Delta t / (2\pi)` are precomputed by
:mod:`xpcsjax.core.physics_factors`. The trapezoidal sum is implemented
twice: in :mod:`xpcsjax.core.physics_utils` (homodyne; ``dt`` applied
outside) and in :mod:`xpcsjax.core.heterodyne_physics_utils` (heterodyne;
``dt`` folded in). On the same grid the two compute the same rule.

.. important::

   For :math:`\alpha \neq -1` and :math:`J \geq 0` on
   :math:`[t_1, t_2]`, the integral has the exact closed form
   :math:`D_0 (t_2^{\alpha+1} - t_1^{\alpha+1})/(\alpha+1) +
   D_\mathrm{offset}(t_2 - t_1)`. For :math:`t_1 > 0` and smooth
   :math:`J`, the trapezoidal sum is an :math:`O(\Delta t^2)` approximation
   to it. Near :math:`t = 0` with :math:`\alpha < 0` the convergence is
   slower, and the result there depends on the clamp of :math:`t`. For
   :math:`\alpha \leq -1` the integral from 0, and with it the MSD of
   :eq:`tc_msd`, diverges. xpcsjax nevertheless always
   evaluates the trapezoidal sum, even when the parameters are
   time-independent.

The D_0 = 2 D_SE convention
--------------------------------------------


The xpcsjax (and homodyne / heterodyne) parameter :math:`D_0` absorbs a
factor of 2 from the formal transport coefficient. For standard Brownian
motion, the physical Stokes--Einstein diffusion coefficient is

.. math::

   D_\mathrm{SE} \;=\; \frac{k_B T}{6 \pi \eta R_h},

while xpcsjax stores :math:`D_0 = 2 D_\mathrm{SE}`. The reason is the
Siegert relation :eq:`cf_siegert`: the measured :math:`c_2` depends on
:math:`|c_1|^2 = \exp\!\left(-q^2\!\int_{t_1}^{t_2} J(t')\,dt'\right)` rather
than on :math:`c_1` itself. For the textbook equilibrium result
:math:`|c_1|^2 = \exp(-2 q^2 D_\mathrm{SE}\,\tau)` to hold, the integral
:math:`\int_{t_1}^{t_2} J(t')\,dt'` must equal :math:`2 D_\mathrm{SE}\,\tau`,
which requires :math:`D_0 = 2 D_\mathrm{SE}`.

.. warning::

   When comparing :math:`D_0` from xpcsjax to a Stokes--Einstein estimate
   computed from particle radius and solvent viscosity, divide by 2.
   Equivalently, when reporting :math:`D_\mathrm{SE}` to a rheology
   audience, use :math:`D_\mathrm{SE} = D_0 / 2`.

Mean-squared displacement
-------------------------

In the xpcsjax parameterisation (where :math:`D_0` absorbs the factor of 2;
see warning above), the mean-squared displacement is

.. math::
   :label: tc_msd

   \mathrm{MSD}(t)
   \;\equiv\; \mathrm{Var}\!\left[x(t) - x(0)\right]
   \;=\; \int_0^t J(t')\, dt'.

The effective physical (Stokes--Einstein) diffusion coefficient at time
:math:`t` is therefore half the xpcsjax integrand averaged over time:

.. math::

   D_\mathrm{SE}(t) \;=\; \frac{\mathrm{MSD}(t)}{2 t}.

For :math:`\alpha = 0` (standard Brownian motion), :math:`D_\mathrm{SE}` is
constant. For :math:`\alpha < 0` (sub-diffusion with aging), particles slow
down over time.

Transport coefficient for classical processes
---------------------------------------------

The following table summarises :math:`J(t)` for Langevin processes that
arise naturally in soft matter; in each row :math:`D` is the physical
Stokes--Einstein diffusion coefficient (xpcsjax uses :math:`D_0 = 2 D`).

.. list-table:: :math:`J(t)` for canonical Langevin processes
   :header-rows: 1
   :widths: 30 40 30

   * - Process
     - :math:`J(t)`
     - Regime
   * - Wiener (free diffusion)
     - :math:`2 D`
     - :math:`D` = constant
   * - Anomalous diffusion
     - :math:`2 D\, t^{\alpha}` (:math:`D` a generalised coefficient,
       :math:`\text{length}^2\,\mathrm{time}^{-(1+\alpha)}`; xpcsjax
       :math:`D_0 = 2D`)
     - :math:`\alpha \in [-2, 2]` (registry bounds)
   * - Ornstein--Uhlenbeck velocity (Langevin with inertia,
       :math:`v(0) = 0`)
     - :math:`2 D\!\left(1 - e^{-\gamma t}\right)^{2}`
     - :math:`J \approx 2D\gamma^2 t^2` (so :math:`\mathrm{Var}[x] \propto t^3`)
       for :math:`t \ll 1/\gamma`; free diffusion
       :math:`J \to 2D` for :math:`t \gg 1/\gamma`
       [UhlenbeckOrnstein1930]_
   * - Ornstein--Uhlenbeck position (overdamped harmonic trap,
       :math:`x(0) = 0`)
     - :math:`2 D\, e^{-2\gamma t}`
     - Confined: :math:`\mathrm{Var}[x] \to D/\gamma`, radius
       :math:`\sqrt{D/\gamma}`; here :math:`\gamma` is the relaxation rate
   * - Brownian oscillator (underdamped)
     - :math:`2 D (\gamma^2 / \omega_s^2) e^{-\gamma t} \sin^2(\omega_s t)`
     - :math:`\omega_s^2 = \omega_0^2 - \gamma^2/4 > 0`
   * - Brownian oscillator (overdamped)
     - :math:`8 D (\gamma^2 / \gamma_s^2) e^{-\gamma t} \sinh^2(\gamma_s t / 2)`
     - :math:`\gamma_s^2 = \gamma^2 - 4\omega_0^2 > 0`

Here :math:`\gamma` is the friction coefficient and :math:`\omega_0` is the
trap frequency, with :math:`\omega_s = \sqrt{\omega_0^2 - \gamma^2/4}` and
:math:`\gamma_s = \sqrt{\gamma^2 - 4\omega_0^2}`. The inertial rows (OU
velocity and both oscillators) assume :math:`\ddot x = -\gamma\dot x -
\omega_0^2 x + \gamma\sqrt{2D}\,\xi(t)` with :math:`x(0) = \dot x(0) = 0`,
where :math:`\xi` is unit white noise, so :math:`D` is the free-particle
diffusion coefficient; :math:`J = 2\,\mathrm{Cov}[x, \dot x]` follows from
the covariance equation
:math:`\dot\Sigma = A\Sigma + \Sigma A^\mathsf{T} + BB^\mathsf{T}`. The
position-OU row assumes
:math:`dx = -\gamma x\,dt + \sqrt{2D}\,dW`, for which
:math:`\mathrm{Var}[x] = (D/\gamma)(1 - e^{-2\gamma t})`.

Why J(t) drives the residual
------------------------------------


In each homodyne mode and in the heterodyne two-component kernel,
:math:`J(t)` enters the forward model *only* through the cumulative
integral :eq:`tc_diffusion_integral`. The NLSQ residual at each
:math:`(\phi_k, t_i, t_j)` therefore has the form

.. math::

   r_{kij}(\theta)
   \;=\;
   c_2^{kij,\,\mathrm{meas}}
   - c_\mathrm{offset}(\phi_k)
   - \beta(\phi_k)\, e^{-q^2\int_{t_i}^{t_j} J(t';\,\theta)\,dt'}
     \, M(\phi_k, t_i, t_j;\, \theta),

where :math:`M` is the mode-specific modulation: the shear factor
:math:`[\sin\Phi/\Phi]^4` of :eq:`hm_c2_laminar_impl` in laminar flow
(derived as a sinc\ :sup:`2`, see :ref:`hm_as_implemented`), and identity
in static modes. In ``two_component`` the form is not a single exponential
times :math:`M`. The kernel is :eq:`het_c2_two_comp`, which has two
transport integrals and an oscillatory cosine cross term. The Jacobian of the residual with respect to
:math:`(D_0, \alpha, D_\mathrm{offset})` propagates entirely through the
cumulative trapezoidal integral; the upstream NLSQ library handles this
through forward-mode automatic differentiation of the JAX-traced forward
model.

Three consequences follow:

1. The exponential of the integral means that absolute errors on
   :math:`D_0` translate to relative errors on :math:`c_2` that scale with
   :math:`q^2\!\int_{t_i}^{t_j} J(t')\,dt'`. Far from the diagonal,
   :math:`q^2\!\int_{t_i}^{t_j} J(t')\,dt'` is large, the residual saturates, and the fit
   becomes insensitive to further increases of :math:`D_0`. The informative
   data live close to the diagonal.
2. With :math:`\alpha < 0`, the integrand diverges at :math:`t = 0`.
   :func:`xpcsjax.core.physics_utils.calculate_diffusion_coefficient`
   defends against this directly -- it clamps any time value at or below
   :math:`\epsilon = \max(\Delta t/2, 10^{-8})`, with :math:`\Delta t` the
   configured ``dt`` (never inferred from the time array), up to
   :math:`\epsilon` before evaluating :math:`t^\alpha`. A zero or near-zero
   first frame therefore does not itself produce ``inf``/``NaN``. The
   heterodyne kernel instead sets :math:`t^\alpha = 0` at :math:`t = 0`. In practice the data loader also starts the time grid
   at the first frame's positive integration time, but xpcsjax does not
   rely on that convention alone for numerical safety.
3. Because the integral is monotone non-decreasing in :math:`D_0` and is
   evaluated by a vectorised cumulative-trapezoid kernel, the Jacobian is
   dense and well-behaved. This is precisely the property that the
   Levenberg--Marquardt step in NLSQ exploits, and it is why xpcsjax
   delegates the trust-region solve to the upstream library while keeping
   strategy in its own anti-degeneracy controller (see
   :doc:`anti_degeneracy`).

Connection to rheology
----------------------

The Green--Kubo form :eq:`tc_J_greenkubo` links :math:`J(t)` to the
complex shear modulus :math:`G^{*}(\omega)` of the suspending medium
through the generalised Stokes--Einstein relation,

.. math::

   D(\omega)
   \;=\;
   \frac{k_B T}{6 \pi R \,\eta^{*}(\omega)}
   \;=\;
   \frac{k_B T}{6 \pi R}\,\frac{i\omega}{G^{*}(\omega)},

where :math:`R` is the particle radius and
:math:`\eta^{*}(\omega) = G^{*}(\omega)/(i\omega)` is the complex viscosity. Measuring :math:`J(t)` from XPCS data
therefore provides a non-invasive probe of local viscoelastic properties.

For the yielding transition studied in [He2025]_, the time evolution of
:math:`J(t)` during the rheological loading protocol distinguishes:

* **Repulsive suspensions:** Andrade creep
  (\ :math:`\gamma \sim t^{1/3}`) maps to
  :math:`J(t) \propto t^{-2/3}` --- a sub-diffusive, aging transport
  coefficient [Andrade1910]_.
* **Attractive suspensions:** heterogeneous shear banding produces
  non-Gaussian displacement distributions not captured by a single
  :math:`J(t)`, motivating the heterodyne two-component model.

.. seealso::

   * :doc:`correlation_functions` -- how :math:`J(t)` enters :math:`c_1`
     and :math:`c_2`.
   * :doc:`homodyne_model` -- the kernels that use :eq:`tc_D_model`.
   * :doc:`heterodyne_model` -- the two-branch generalisation
     :math:`J_r(t), J_s(t)`.
   * :doc:`anti_degeneracy` -- the per-angle defence that keeps
     :math:`D_0` identifiable when free per-angle scaling absorbs the
     physical signal.
   * :mod:`xpcsjax.core.physics_factors` -- precomputed geometric
     prefactors and trapezoidal kernel.
   * :doc:`citations` -- references including [He2024]_, [He2025]_,
     [Kubo1966]_, [UhlenbeckOrnstein1930]_, [Andrade1910]_.
