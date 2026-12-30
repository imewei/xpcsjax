"""Hierarchical Two-Stage Optimization for Anti-Degeneracy Defense.

This module implements alternating optimization between physical and per-angle
parameters, breaking the gradient cancellation cycle that causes structural
degeneracy in streaming optimization.

Part of the Anti-Degeneracy Defense System.

Algorithm::

    Initialize: params = [per_angle_params, physical_params]

    for outer_iter in range(max_outer_iterations):

        # Stage 1: Fit PHYSICAL params only
        freeze(per_angle_params)
        result1 = L-BFGS(
            loss_fn(physical_params | frozen_per_angle),
            physical_params
        )
        physical_params = result1.x

        # Stage 2: Fit PER-ANGLE params only
        freeze(physical_params)
        result2 = L-BFGS(
            loss_fn(per_angle_params | frozen_physical),
            per_angle_params
        )
        per_angle_params = result2.x

        # Check convergence
        if converged(physical_params, previous_physical_params):
            break

    return [per_angle_params, physical_params]

Why It Works
------------
1. In Stage 1, there are NO per-angle DoF to compete with physical params
2. gamma_dot_t0 gradient CANNOT cancel (no per-angle params to absorb signal)
3. Physical params converge to true values
4. Stage 2 only cleans up residuals with physical interpretation fixed
"""

from __future__ import annotations

import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.optimize import approx_fprime

# jaxopt emits a DeprecationWarning at import time (it is no longer maintained).
# Suppress it at the callsite so -W error::DeprecationWarning in CI doesn't
# block collection. Tracked for future migration.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from jaxopt import LBFGSB

from xpcsjax.optimization.nlsq.config import safe_float, safe_int
from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)

# An unlimited block solve ends when the loss falls by less than this fraction over this many iterations.
_STALL_RTOL = 1e-9
_STALL_ITERATIONS = 20


class _OptimizeResult(NamedTuple):
    """Compatibility result object for jaxopt.LBFGSB.

    Mimics scipy.optimize.OptimizeResult interface for seamless integration.
    """

    x: np.ndarray
    fun: float
    nit: int
    success: bool
    message: str = ""


@dataclass
class HierarchicalConfig:
    """Configuration for hierarchical optimization.

    Attributes
    ----------
    enable : bool
        Whether to enable hierarchical optimization. Default True.
    max_outer_iterations : int
        Maximum outer iterations. Default 5.
    outer_tolerance : float
        Relative convergence tolerance for physical parameters
        (``‖Δp‖ / ‖p_prev‖``). Default 1e-6.
    physical_max_iterations : int
        Max iterations for Stage 1 (physical params). Default 100.
    physical_ftol : float
        Function tolerance for Stage 1. Default 1e-8.
    per_angle_max_iterations : int
        Max iterations for Stage 2 (per-angle params). Default 50.
    per_angle_ftol : float
        Function tolerance for Stage 2. Default 1e-6.
    log_stage_transitions : bool
        Whether to log stage transitions. Default True.
    save_intermediate_results : bool
        Whether to save intermediate results. Default False.
    """

    enable: bool = True
    max_outer_iterations: int = 5
    outer_tolerance: float = 1e-6

    # Stage 1: Physical parameter optimization
    physical_max_iterations: int = 100
    physical_ftol: float = 1e-8

    # Stage 2: Per-angle parameter optimization
    per_angle_max_iterations: int = 50
    per_angle_ftol: float = 1e-6

    # Callback options
    log_stage_transitions: bool = True
    save_intermediate_results: bool = False

    @classmethod
    def from_dict(cls, config_dict: dict) -> HierarchicalConfig:
        """Create config from dictionary with safe type conversion."""

        def _get(key: str, default: Any) -> Any:
            # An explicit YAML null means "unset" (same as the controller's _or_default).
            value = config_dict.get(key)
            return default if value is None else value

        return cls(
            enable=bool(_get("enable", True)),
            max_outer_iterations=safe_int(config_dict.get("max_outer_iterations"), 5),
            outer_tolerance=safe_float(config_dict.get("outer_tolerance"), 1e-6),
            physical_max_iterations=safe_int(config_dict.get("physical_max_iterations"), 100),
            physical_ftol=safe_float(config_dict.get("physical_ftol"), 1e-8),
            per_angle_max_iterations=safe_int(config_dict.get("per_angle_max_iterations"), 50),
            per_angle_ftol=safe_float(config_dict.get("per_angle_ftol"), 1e-6),
            log_stage_transitions=bool(_get("log_stage_transitions", True)),
            save_intermediate_results=bool(_get("save_intermediate_results", False)),
        )


@dataclass
class HierarchicalResult:
    """Result from hierarchical optimization.

    Attributes
    ----------
    x : np.ndarray
        Optimized parameters.
    fun : float
        Final loss value.
    success : bool
        Whether optimization succeeded.
    n_outer_iterations : int
        Number of outer iterations performed.
    history : list
        History of each outer iteration.
    total_time : float
        Total optimization time in seconds.
    message : str
        Status message.
    """

    x: np.ndarray
    fun: float
    success: bool
    n_outer_iterations: int
    history: list[dict] = field(default_factory=list)
    total_time: float = 0.0
    message: str = ""


class HierarchicalOptimizer:
    """Two-stage hierarchical optimizer for decoupled fitting.

    This optimizer breaks the gradient cancellation problem by alternating
    between physical and per-angle parameter optimization:

    Stage 1: Physical parameters only
        - Per-angle parameters are frozen
        - gamma_dot_t0 gradient cannot be cancelled by per-angle absorption
        - Physical params converge to true values

    Stage 2: Per-angle parameters only
        - Physical parameters are frozen
        - Per-angle params absorb only experimental noise
        - Cannot change the physical interpretation

    Parameters
    ----------
    config : HierarchicalConfig
        Hierarchical optimization configuration.
    n_phi : int
        Number of unique phi angles.
    n_physical : int
        Number of physical parameters.

    Examples
    --------
    >>> config = HierarchicalConfig(max_outer_iterations=5)
    >>> optimizer = HierarchicalOptimizer(config, n_phi=23, n_physical=7)
    >>> result = optimizer.fit(loss_fn, grad_fn, p0, bounds)
    """

    def __init__(
        self,
        config: HierarchicalConfig,
        n_phi: int,
        n_physical: int,
    ):
        """Initialize hierarchical optimizer.

        Parameters
        ----------
        config : HierarchicalConfig
            Configuration.
        n_phi : int
            Number of unique phi angles.
        n_physical : int
            Number of physical parameters.
        """
        self.config = config
        self.n_phi = n_phi
        self.n_physical = n_physical

        # Determine the per-angle parameter count. Every mode that runs
        # HierarchicalOptimizer is ``individual`` (averaged/constant skip L2 per
        # architecture), for which the canonical mapper returns
        # n_optimized == 2*n_phi — sourced from the single boundary authority
        # (Phase 0 seam).
        from xpcsjax.optimization.nlsq.parameter_index_mapper import (
            ParameterIndexMapper,
        )

        self.n_per_angle = ParameterIndexMapper.canonical(
            mode="individual", n_phi=n_phi, n_physics=n_physical
        ).n_optimized

        # Use numpy arrays for indices to support both NumPy and JAX array indexing
        # JAX arrays don't support Python list indexing (non-tuple sequence error)
        self.per_angle_indices: np.ndarray = np.arange(self.n_per_angle, dtype=np.intp)
        self.physical_indices: np.ndarray = np.arange(
            self.n_per_angle, self.n_per_angle + n_physical, dtype=np.intp
        )

        # Pre-allocate buffer for full parameter vector (Spec 006 - FR-002)
        # This avoids np.concatenate allocations on every loss function call,
        # providing ~10-15% speedup for L-BFGS phase
        self._full_params_buffer: np.ndarray = np.empty(
            self.n_per_angle + n_physical, dtype=np.float64
        )

        logger.debug(
            f"HierarchicalOptimizer initialized: "
            f"n_per_angle={self.n_per_angle}, n_physical={n_physical}"
        )

    def _create_physical_loss(
        self,
        frozen_per_angle: np.ndarray,
        loss_fn: Callable[[np.ndarray], float],
    ) -> Callable[[np.ndarray], float]:
        """Create physical loss function with pre-allocated buffer (FR-002).

        Uses a local buffer copy to avoid interference between closures.

        Parameters
        ----------
        frozen_per_angle : np.ndarray
            Frozen per-angle parameters.
        loss_fn : callable
            Full loss function.

        Returns
        -------
        callable
            Physical-only loss function.
        """
        # Local copy to avoid shared-buffer interference between closures
        buffer = self._full_params_buffer.copy()
        buffer[self.per_angle_indices] = frozen_per_angle

        def physical_loss(physical_params: np.ndarray) -> float:
            """Evaluate the full loss over physical params with per-angle frozen."""
            buffer[self.physical_indices] = physical_params
            return loss_fn(buffer)

        return physical_loss

    def _create_physical_grad(
        self,
        frozen_per_angle: np.ndarray,
        grad_fn: Callable[[np.ndarray], np.ndarray],
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Create physical gradient function with pre-allocated buffer (FR-002).

        Uses a local buffer copy to avoid interference between closures.

        Parameters
        ----------
        frozen_per_angle : np.ndarray
            Frozen per-angle parameters.
        grad_fn : callable
            Full gradient function.

        Returns
        -------
        callable
            Physical-only gradient function.
        """
        # Local copy to avoid shared-buffer interference between closures
        buffer = self._full_params_buffer.copy()
        buffer[self.per_angle_indices] = frozen_per_angle

        def physical_grad(physical_params: np.ndarray) -> np.ndarray:
            """Return the gradient restricted to the physical-parameter block."""
            buffer[self.physical_indices] = physical_params
            full_grad = grad_fn(buffer)
            return full_grad[self.physical_indices]

        return physical_grad

    def _create_per_angle_loss(
        self,
        frozen_physical: np.ndarray,
        loss_fn: Callable[[np.ndarray], float],
    ) -> Callable[[np.ndarray], float]:
        """Create per-angle loss function with pre-allocated buffer (FR-002).

        Uses a local buffer copy to avoid interference between closures.

        Parameters
        ----------
        frozen_physical : np.ndarray
            Frozen physical parameters.
        loss_fn : callable
            Full loss function.

        Returns
        -------
        callable
            Per-angle-only loss function.
        """
        # Local copy to avoid shared-buffer interference between closures
        buffer = self._full_params_buffer.copy()
        buffer[self.physical_indices] = frozen_physical

        def per_angle_loss(per_angle_params: np.ndarray) -> float:
            """Evaluate the full loss over per-angle params with physical frozen."""
            buffer[self.per_angle_indices] = per_angle_params
            return loss_fn(buffer)

        return per_angle_loss

    def _create_per_angle_grad(
        self,
        frozen_physical: np.ndarray,
        grad_fn: Callable[[np.ndarray], np.ndarray],
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Create per-angle gradient function with pre-allocated buffer (FR-002).

        Uses a local buffer copy to avoid interference between closures.

        Parameters
        ----------
        frozen_physical : np.ndarray
            Frozen physical parameters.
        grad_fn : callable
            Full gradient function.

        Returns
        -------
        callable
            Per-angle-only gradient function.
        """
        # Local copy to avoid shared-buffer interference between closures
        buffer = self._full_params_buffer.copy()
        buffer[self.physical_indices] = frozen_physical

        def per_angle_grad(per_angle_params: np.ndarray) -> np.ndarray:
            """Return the gradient restricted to the per-angle-parameter block."""
            buffer[self.per_angle_indices] = per_angle_params
            full_grad = grad_fn(buffer)
            return full_grad[self.per_angle_indices]

        return per_angle_grad

    def fit(
        self,
        loss_fn: Callable[[np.ndarray], float],
        grad_fn: Callable[[np.ndarray], np.ndarray] | None,
        p0: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        outer_iteration_callback: Callable[[np.ndarray, int], None] | None = None,
    ) -> HierarchicalResult:
        """Run hierarchical optimization.

        Parameters
        ----------
        loss_fn : callable
            Loss function f(params) -> scalar.
        grad_fn : callable or None
            Gradient function g(params) -> gradient array. If None, uses
            finite differences.
        p0 : np.ndarray
            Initial parameters.
        bounds : tuple
            (lower_bounds, upper_bounds).
        outer_iteration_callback : callable or None
            Optional callback called at the start of each outer iteration.
            Signature: callback(current_params, outer_iter). Used for updating
            shear-sensitivity weights based on current phi0 estimate.

        Returns
        -------
        HierarchicalResult
            Optimization result with diagnostics.
        """
        start_time = time.perf_counter()
        current_params = p0.copy()
        history = []

        initial_loss = loss_fn(current_params)
        logger.info("=" * 60)
        logger.info("HIERARCHICAL OPTIMIZATION")
        logger.info("=" * 60)
        logger.info(f"Initial loss: {initial_loss:.6e}")
        logger.info(f"Parameter split: {self.n_per_angle} per-angle + {self.n_physical} physical")

        converged = False
        stage_rejected = False

        for outer_iter in range(self.config.max_outer_iterations):
            # Call outer iteration callback if provided (e.g., for shear weight updates)
            if outer_iteration_callback is not None:
                outer_iteration_callback(current_params, outer_iter)

            previous_physical = current_params[self.physical_indices].copy()
            iter_start = time.perf_counter()

            if self.config.log_stage_transitions:
                logger.info("-" * 40)
                logger.info(f"Outer iteration {outer_iter + 1}")

            # Stage 1: Fit physical parameters
            stage1_result = self._fit_physical_stage(
                loss_fn, grad_fn, current_params, bounds, outer_iter
            )
            if np.all(np.isfinite(stage1_result.x)):
                current_params = stage1_result.x.copy()
            else:
                logger.warning(
                    f"Outer iteration {outer_iter + 1}: Stage 1 (physical) produced "
                    "non-finite parameters; keeping previous parameters for this stage"
                )
                stage_rejected = True

            if self.config.log_stage_transitions:
                logger.info(
                    f"  Stage 1 (physical): loss={stage1_result.fun:.6e}, iters={stage1_result.nit}"
                )

            # Stage 2: Fit per-angle parameters
            stage2_result = self._fit_per_angle_stage(
                loss_fn, grad_fn, current_params, bounds, outer_iter
            )
            if np.all(np.isfinite(stage2_result.x)):
                current_params = stage2_result.x.copy()
            else:
                logger.warning(
                    f"Outer iteration {outer_iter + 1}: Stage 2 (per-angle) produced "
                    "non-finite parameters; keeping previous parameters for this stage"
                )
                stage_rejected = True

            if self.config.log_stage_transitions:
                logger.info(
                    f"  Stage 2 (per-angle): loss={stage2_result.fun:.6e}, "
                    f"iters={stage2_result.nit}"
                )

            iter_time = time.perf_counter() - iter_start

            # Record history
            history.append(
                {
                    "outer_iter": outer_iter,
                    "stage1_loss": float(stage1_result.fun),
                    "stage1_iterations": stage1_result.nit,
                    "stage2_loss": float(stage2_result.fun),
                    "stage2_iterations": stage2_result.nit,
                    "physical_params": current_params[self.physical_indices].copy(),
                    "time": iter_time,
                }
            )

            # A rejected stage leaves parameters unchanged, which would otherwise
            # read as zero change == converged. Stages are deterministic, so stop.
            if stage_rejected:
                break

            # Check convergence
            physical_change = np.linalg.norm(
                current_params[self.physical_indices] - previous_physical
            )
            relative_change = physical_change / (np.linalg.norm(previous_physical) + 1e-10)

            if self.config.log_stage_transitions:
                logger.info(
                    f"  Physical param change: {physical_change:.6e} "
                    f"(relative: {relative_change:.6e})"
                )

            # Gate on the RELATIVE change: physical parameters span 6+ orders of
            # magnitude, so an absolute 1e-6 threshold is unreachable whenever the
            # vector carries an O(1e3) parameter, leaving success permanently False.
            # ponytail: whole-vector norm, so the largest parameter dominates and a
            # small one can still be moving; go component-wise if that ever bites.
            if relative_change < self.config.outer_tolerance:
                converged = True
                logger.info(
                    f"Converged at outer iteration {outer_iter + 1} "
                    f"(relative change {relative_change:.6e} "
                    f"< tol {self.config.outer_tolerance})"
                )
                break

        total_time = time.perf_counter() - start_time
        final_loss = loss_fn(current_params)

        logger.info("=" * 60)
        logger.info("HIERARCHICAL OPTIMIZATION COMPLETE")
        logger.info(f"  Converged: {converged}")
        logger.info(f"  Outer iterations: {len(history)}")
        logger.info(f"  Final loss: {final_loss:.6e}")
        if initial_loss != 0.0:
            logger.info(f"  Improvement: {100 * (1 - final_loss / initial_loss):.2f}%")
        else:
            logger.info("  Improvement: N/A (initial_loss=0)")
        logger.info(f"  Total time: {total_time:.2f}s")
        logger.info("=" * 60)

        return HierarchicalResult(
            x=current_params,
            fun=final_loss,
            success=converged,
            n_outer_iterations=len(history),
            history=history,
            total_time=total_time,
            message=(
                "Converged"
                if converged
                else "Stage failed: non-finite parameters"
                if stage_rejected
                else "Max iterations reached"
            ),
        )

    def _fit_physical_stage(
        self,
        loss_fn: Callable,
        grad_fn: Callable | None,
        current_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        outer_iter: int = 0,
    ) -> _OptimizeResult:
        """Stage 1: Optimize physical parameters with per-angle frozen.

        Thin wrapper around :meth:`_fit_block_stage` — see its docstring for
        the shared mechanics. ``outer_iter`` is accepted for call-site
        compatibility (logging happens in the caller) and is otherwise unused.
        """
        return self._fit_block_stage(
            loss_fn,
            grad_fn,
            current_params,
            bounds,
            block_indices=self.physical_indices,
            frozen_indices=self.per_angle_indices,
            make_loss=self._create_physical_loss,
            make_grad=self._create_physical_grad,
            maxiter=self.config.physical_max_iterations,
            tol=self.config.physical_ftol,
        )

    def _fit_per_angle_stage(
        self,
        loss_fn: Callable,
        grad_fn: Callable | None,
        current_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        outer_iter: int = 0,
    ) -> _OptimizeResult:
        """Stage 2: Optimize per-angle parameters with physical frozen.

        Thin wrapper around :meth:`_fit_block_stage` — see its docstring for
        the shared mechanics. ``outer_iter`` is accepted for call-site
        compatibility (logging happens in the caller) and is otherwise unused.
        """
        return self._fit_block_stage(
            loss_fn,
            grad_fn,
            current_params,
            bounds,
            block_indices=self.per_angle_indices,
            frozen_indices=self.physical_indices,
            make_loss=self._create_per_angle_loss,
            make_grad=self._create_per_angle_grad,
            maxiter=self.config.per_angle_max_iterations,
            tol=self.config.per_angle_ftol,
        )

    def _fit_block_stage(
        self,
        loss_fn: Callable,
        grad_fn: Callable | None,
        current_params: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
        *,
        block_indices: np.ndarray,
        frozen_indices: np.ndarray,
        make_loss: Callable,
        make_grad: Callable,
        maxiter: int,
        tol: float,
    ) -> _OptimizeResult:
        """Optimize one parameter block with the other block frozen.

        Shared mechanics behind ``_fit_physical_stage``/``_fit_per_angle_stage``
        (previously two ~100-line copies differing only in which index set is
        the block vs. the frozen set, which loss/grad factory to use, and
        which ``physical_*``/``per_angle_*`` config knobs to read).

        Performance Optimization (Spec 006 - FR-002): uses pre-allocated
        buffer and in-place updates to avoid np.concatenate allocations on
        every loss/gradient call (inside ``make_loss``/``make_grad``).

        Uses jaxopt.LBFGSB for JAX-native bounded L-BFGS optimization.

        Parameters
        ----------
        loss_fn, grad_fn : callable
            Full loss/gradient functions (``grad_fn`` may be ``None``).
        current_params : np.ndarray
            Current full parameter vector.
        bounds : tuple
            Full parameter bounds.
        block_indices : np.ndarray
            Indices of the parameters to optimize in this stage.
        frozen_indices : np.ndarray
            Indices of the parameters held fixed during this stage.
        make_loss, make_grad : callable
            ``self._create_physical_loss``/``_grad`` or
            ``self._create_per_angle_loss``/``_grad``.
        maxiter, tol : int, float
            Solver iteration cap and tolerance for this block.

        Returns
        -------
        _OptimizeResult
            Optimization result with x containing full parameter vector.
        """
        frozen_values = current_params[frozen_indices].copy()

        # Use helper methods with pre-allocated buffer (FR-002 optimization)
        block_loss = make_loss(frozen_values, loss_fn)
        block_grad = None
        if grad_fn is not None:
            block_grad = make_grad(frozen_values, grad_fn)

        # Extract block bounds for jaxopt (lower, upper) tuple format
        block_lower = jnp.asarray(bounds[0][block_indices])
        block_upper = jnp.asarray(bounds[1][block_indices])
        block_bounds = (block_lower, block_upper)

        # Create loss function with optional gradient for jaxopt
        if block_grad is not None:
            # jaxopt expects (value, grad) when value_and_grad=True
            def value_and_grad_fn(x: jnp.ndarray) -> tuple[float, jnp.ndarray]:
                """Return ``(loss, grad)`` for this block (jaxopt adapter)."""
                return block_loss(np.asarray(x)), jnp.asarray(block_grad(np.asarray(x)))

            solver = LBFGSB(
                fun=value_and_grad_fn,
                value_and_grad=True,
                maxiter=maxiter,
                tol=tol,
                jit=False,  # Disable JIT for NumPy compatibility
            )
        else:
            # grad_fn is None: fall back to finite differences (per fit()'s
            # documented contract). jaxopt autodiff is NOT viable here — the
            # loss closure round-trips through np.asarray(x), which raises
            # TracerArrayConversionError the moment jaxopt traces it.
            def value_and_grad_fn(x: jnp.ndarray) -> tuple[float, jnp.ndarray]:
                """Return ``(loss, finite-diff grad)`` for this block."""
                x_np = np.asarray(x)
                val = block_loss(x_np)
                grad = approx_fprime(x_np, block_loss, np.sqrt(np.finfo(np.float64).eps))
                return val, jnp.asarray(grad)

            solver = LBFGSB(
                fun=value_and_grad_fn,
                value_and_grad=True,
                maxiter=maxiter,
                tol=tol,
                jit=False,
            )

        # Run L-BFGS-B on this block only
        x0 = jnp.asarray(current_params[block_indices])
        params, state = x0, solver.init_state(x0, bounds=block_bounds)
        best_loss, best_iter = float(state.value), 0
        stalled = False
        # jaxopt stops only on the gradient error or maxiter. Rounding can keep that error above
        # tol forever, so an unlimited stage also stops once the loss no longer decreases.
        unlimited = maxiter == sys.maxsize
        while state.error > tol and state.iter_num < maxiter and not stalled:
            params, state = solver.update(params, state, bounds=block_bounds)
            loss, n_iterations = float(state.value), int(state.iter_num)
            if best_loss - loss > _STALL_RTOL * abs(loss):
                best_loss, best_iter = loss, n_iterations
            stalled = unlimited and n_iterations - best_iter >= _STALL_ITERATIONS

        # Convert jaxopt result to compatible format
        optimized_params = np.asarray(params)
        final_loss = float(state.value)
        n_iterations = int(state.iter_num)
        converged = state.error <= tol

        # Update full params
        full_result_x = current_params.copy()
        full_result_x[block_indices] = optimized_params

        return _OptimizeResult(
            x=full_result_x,
            fun=final_loss,
            nit=n_iterations,
            success=converged,
            message=(
                "Converged"
                if converged
                else "Loss no longer decreasing"
                if stalled
                else "Max iterations reached"
            ),
        )

    def get_diagnostics(self) -> dict:
        """Get optimizer diagnostics.

        Returns
        -------
        dict
            Diagnostic information.
        """
        return {
            "enabled": self.config.enable,
            "n_phi": self.n_phi,
            "n_physical": self.n_physical,
            "n_per_angle": self.n_per_angle,
            "max_outer_iterations": self.config.max_outer_iterations,
            "outer_tolerance": self.config.outer_tolerance,
        }
