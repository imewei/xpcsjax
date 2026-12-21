"""Parallel chunk accumulation for NLSQ streaming optimizer.

Reduces per-chunk J^T J, J^T r, chi2 accumulators (in-process, in a fixed
round-robin partition order). Per-chunk compute is parallelised by
``OOCComputePool``.

Also provides ``create_ooc_kernels`` factory and ``OOCComputePool``
for parallelizing the per-chunk JIT compute across persistent workers.

Floating-point addition is not associative: the partitioned reduction can
differ from the plain sequential sum in the last bits, but is deterministic.
"""

from __future__ import annotations

import multiprocessing
import multiprocessing.shared_memory
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from xpcsjax.utils.logging import get_logger

logger = get_logger(__name__)

_MIN_CHUNKS_FOR_PARALLEL = 10
_MIN_CHUNKS_FOR_PARALLEL_COMPUTE = 10

# Base per-batch budget plus a per-chunk allowance for as_completed(timeout=...).
# A flat 300s budget for the WHOLE batch (regardless of chunk count) spuriously
# times out large (>=1M point, many-chunk) accumulation passes under normal,
# non-hung execution -- scale with len(futures) so the budget tracks the
# actual amount of work being waited on.
_BATCH_TIMEOUT_BASE_S = 300.0
_BATCH_TIMEOUT_PER_CHUNK_S = 10.0

# Size bound for the workers' persistent JAX compilation cache (JAX default: unbounded).
_WORKER_JAX_CACHE_MAX_BYTES = 1 << 30


def _batch_timeout(n_futures: int) -> float:
    """Return the as_completed() timeout budget for ``n_futures`` chunks."""
    return _BATCH_TIMEOUT_BASE_S + _BATCH_TIMEOUT_PER_CHUNK_S * n_futures


def _gather_in_submission_order(futures: list[Any]) -> list[Any]:
    """Return ``future.result()`` for each future in submission order.

    Waits with the batch timeout via ``as_completed`` (so a hung worker still
    raises ``TimeoutError`` and worker errors surface promptly), but hands the
    results back in submission order so floating-point reductions are
    run-to-run reproducible for a fixed partitioning.
    """
    from concurrent.futures import as_completed

    for future in as_completed(futures, timeout=_batch_timeout(len(futures))):
        future.result()
    return [future.result() for future in futures]


def should_use_parallel_accumulation(n_chunks: int) -> bool:
    """Determine if parallel accumulation is worthwhile.

    Parameters
    ----------
    n_chunks : int
        Number of chunks to accumulate.

    Returns
    -------
    bool
        True if n_chunks >= threshold for parallel accumulation.
    """
    return n_chunks >= _MIN_CHUNKS_FOR_PARALLEL


def accumulate_chunks_sequential(
    chunks: list[tuple[np.ndarray, np.ndarray, float | np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, float | np.ndarray, int]:
    """Accumulate chunk results sequentially.

    Parameters
    ----------
    chunks : list of (JtJ, Jtr, chi2) tuples
        Each tuple contains:
        - JtJ: (n_params, n_params) symmetric matrix
        - Jtr: (n_params,) vector
        - chi2: scalar cost contribution

    Returns
    -------
    total_JtJ : np.ndarray
        Sum of all JtJ matrices.
    total_Jtr : np.ndarray
        Sum of all Jtr vectors.
    total_chi2 : float
        Sum of all chi2 values.
    count : int
        Number of chunks accumulated.
    """
    total_JtJ: np.ndarray | None = None
    total_Jtr: np.ndarray | None = None
    # A float, or the array [cost, stationary_sq, ssr, *metric] of a robust loss (summed per item).
    total_chi2: float | np.ndarray = 0.0
    count = 0

    for JtJ, Jtr, chi2 in chunks:
        if total_JtJ is None:
            total_JtJ = np.zeros_like(JtJ)
            total_Jtr = np.zeros_like(Jtr)
        total_JtJ += JtJ
        total_Jtr += Jtr
        total_chi2 += chi2
        count += 1

    if total_JtJ is None or total_Jtr is None:
        raise ValueError("Cannot accumulate empty chunks list")
    return total_JtJ, total_Jtr, total_chi2, count


def accumulate_chunks_parallel(
    chunks: list[tuple[np.ndarray, np.ndarray, float | np.ndarray]],
    n_workers: int = 4,
) -> tuple[np.ndarray, np.ndarray, float | np.ndarray, int]:
    """Accumulate chunk results with a round-robin partitioned reduction.

    The chunk results are small ``(n_params, n_params)`` matrices already in
    host memory, so summing them costs microseconds; spawning a process pool
    (and re-importing JAX in each worker) per call cost orders of magnitude
    more. The partial sums are therefore computed in-process, in round-robin
    partitions reduced in partition order, so results are run-to-run
    reproducible. Per-chunk evaluation stays parallel in ``OOCComputePool``.

    Parameters
    ----------
    chunks : list of (JtJ, Jtr, chi2) tuples
        Each tuple contains:
        - JtJ: (n_params, n_params) symmetric matrix
        - Jtr: (n_params,) vector
        - chi2: scalar cost contribution
    n_workers : int
        Number of partitions for the partial sums (``< 1`` or fewer than
        ``_MIN_CHUNKS_FOR_PARALLEL`` chunks reduces sequentially).

    Returns
    -------
    total_JtJ : np.ndarray
        Sum of all JtJ matrices.
    total_Jtr : np.ndarray
        Sum of all Jtr vectors.
    total_chi2 : float
        Sum of all chi2 values.
    count : int
        Number of chunks accumulated.
    """
    if n_workers < 1 or len(chunks) < _MIN_CHUNKS_FOR_PARALLEL:
        return accumulate_chunks_sequential(chunks)

    # Round-robin partitions; empty ones are skipped (as the pooled path did).
    partials = [
        accumulate_chunks_sequential(chunks[w::n_workers])
        for w in range(n_workers)
        if chunks[w::n_workers]
    ]

    total_JtJ, total_Jtr, total_chi2, _ = accumulate_chunks_sequential([p[:3] for p in partials])
    return total_JtJ, total_Jtr, total_chi2, len(chunks)


# ============================================================================
# OOC Parallel Compute: Factory, shared memory, and worker pool
# ============================================================================


def should_use_parallel_compute(n_chunks: int) -> bool:
    """Determine if parallel chunk COMPUTE is worthwhile.

    Parameters
    ----------
    n_chunks : int
        Number of chunks in the out-of-core iteration.

    Returns
    -------
    bool
        True if n_chunks >= threshold for parallel compute.
    """
    return n_chunks >= _MIN_CHUNKS_FOR_PARALLEL_COMPUTE


def chunk_normal_equations(r: Any, J: Any, loss: str) -> tuple[Any, Any, Any]:
    """``(JtJ, Jtr, chi2)`` of one chunk's residual ``r`` and Jacobian ``J`` (traceable).

    The per-chunk rule of ``create_ooc_kernels``' accumulator; ``loss`` is a Python string.
    Under a non-linear loss ``chi2`` is ``[cost, stationary_sq, ssr, *metric]``: ``metric`` is
    the damping metric ``sum_i w_i J_ik**2`` (``w`` = ``robust_loss.damping_weights``) and
    ``stationary_sq = sum_i (rho'_i r_i)**2 / w_i``, its Cauchy-Schwarz partner for the
    gradient ``J^T (rho' r)``: ``|g_k| <= sqrt(metric_k * stationary_sq)``. (``sum(f_scaled**2)``
    is not: a row whose curvature ``robust_scale`` floors to eps inflates it by ``1/eps``.)
    """
    import jax.numpy as jnp

    from xpcsjax.optimization.nlsq.robust_loss import (
        _rho_derivatives,
        damping_weights,
        robust_scale,
    )

    if loss == "linear":
        return J.T @ J, J.T @ r, jnp.sum(r**2)
    # Masked rows (r == 0, J row == 0) scale by 1 and add nothing to cost, JtJ or the metric.
    r_s, J_s, cost = robust_scale(r, J, loss)
    w = damping_weights(r, loss)
    metric = w @ (J * J)
    # A row with w == 0 (rho' underflowed) has rho' r == 0: it adds nothing.
    first = _rho_derivatives(loss, r * r)[0] * r
    positive = w > 0
    stationary_sq = jnp.sum(jnp.where(positive, first**2 / jnp.where(positive, w, 1.0), 0.0))
    return (
        J_s.T @ J_s,
        J_s.T @ r_s,
        jnp.concatenate([jnp.stack([cost, stationary_sq, jnp.sum(r**2)]), metric]),
    )


def create_ooc_kernels(
    per_angle_scaling: bool,
    n_phi: int,
    phi_unique: Any,
    t1_unique_global: Any,
    t2_unique_global: Any,
    n_t1: int,
    n_t2: int,
    q_val: float,
    L_val: float,
    dt_val: float,
    loss: str = "linear",
) -> tuple[Callable, Callable]:
    """Create JIT-compiled OOC chunk kernels from physics constants.

    This is the single source of truth for the chunk accumulators and chi2
    kernels used by both sequential and parallel OOC paths.

    Parameters
    ----------
    per_angle_scaling : bool
        Whether per-angle contrast/offset arrays are used.
    n_phi : int
        Number of unique phi angles.
    phi_unique : jnp.ndarray
        Sorted unique phi values.
    t1_unique_global, t2_unique_global : jnp.ndarray
        Sorted unique time arrays.
    n_t1, n_t2 : int
        Sizes of t1 and t2 unique arrays.
    q_val, L_val, dt_val : float
        Physics constants (wavevector, thickness, time step).
    loss : str
        Robust loss (a Python string closed over, not traced). ``"linear"`` runs the plain
        least-squares kernels unchanged. Any other loss scales each chunk's residual and Jacobian
        with ``robust_scale`` (as nlsq does), so the returned ``JtJ`` / ``Jtr`` are the scaled
        normal equations and the chi2 slot becomes the array ``[cost, stationary_sq, ssr, *metric]``
        (see Returns).

    Returns
    -------
    compute_chunk_accumulators : callable
        JIT kernel: ``(p, phi_c, t1_c, t2_c, g2_c, sigma) -> (JtJ, Jtr, chi2)``. Under a
        non-linear ``loss`` the third item is the array ``[cost, stationary_sq, ssr, *metric]``:
        the cost drives step acceptance, ``ssr`` is the plain sum of squares, ``metric`` (one
        entry per parameter) scales and damps the step and, with ``stationary_sq``, bounds the
        gradient for the stationarity test (``chunk_normal_equations``).
    compute_chunk_chi2 : callable
        JIT kernel: ``(p, phi_c, t1_c, t2_c, g2_c, sigma) -> chi2`` (the cost under a robust loss).
    """
    import jax
    import jax.numpy as jnp

    from xpcsjax.core.jax_backend import _compute_g1_total_core
    from xpcsjax.core.physics_utils import PI
    from xpcsjax.optimization.exceptions import NLSQTimeAxisError
    from xpcsjax.optimization.nlsq.data_prep import same_time_axis
    from xpcsjax.optimization.nlsq.robust_loss import robust_cost

    if loss not in ("linear", "soft_l1", "huber", "cauchy", "arctan"):
        raise ValueError(f"unknown robust loss {loss!r}")

    # The elementwise kernels read one time axis for t1 and t2 (as every other entry does).
    if not same_time_axis(t1_unique_global, t2_unique_global, dt_val):
        raise NLSQTimeAxisError(
            "out-of-core kernels need one time axis for t1 and t2: they hold different times"
        )

    time_grid = jnp.asarray(t1_unique_global)
    phi_grid = jnp.asarray(phi_unique)
    wavevector_q_squared_half_dt = 0.5 * (q_val**2) * dt_val
    sinc_prefactor = 0.5 / PI * q_val * L_val * dt_val

    def residual_fn(p: Any, phi_c: Any, t1_c: Any, t2_c: Any, g2_c: Any, sigma: Any) -> Any:
        """Weighted residuals of one chunk, evaluated only at its own rows.

        Each row's theory comes from the elementwise g1 cores with the full checked time grid
        closed over (one cumulative integral of length ``n_t``), so a chunk costs
        ``O(chunk + n_t)`` instead of building the ``n_phi * n_t1 * n_t2`` grid.
        """
        if per_angle_scaling:
            angle_idx = jnp.clip(jnp.searchsorted(phi_grid, phi_c), 0, n_phi - 1)
            contrast = p[:n_phi][angle_idx]
            offset = p[n_phi : 2 * n_phi][angle_idx]
            physical_params = p[2 * n_phi :]
        else:
            contrast, offset, physical_params = p[0], p[1], p[2:]
        g1 = _compute_g1_total_core(
            physical_params,
            t1_c,
            t2_c,
            phi_c,
            wavevector_q_squared_half_dt,
            sinc_prefactor,
            dt_val,
            time_grid=time_grid,
        )
        g2_theory = offset + contrast * g1**2
        # Guard sigma<=0 (mirrors heterodyne_stratified_data.py): an unguarded 1/sigma turns one
        # degenerate chunk into inf/nan that poisons J.T @ J for the WHOLE out-of-core
        # accumulation. sigma=+inf is the deliberate mask sentinel: weight 0.
        w = jnp.where(sigma > 0, 1.0 / sigma, 1.0)
        res = (g2_c - g2_theory) * w
        return jnp.where(jnp.abs(t1_c - t2_c) > 1e-15, res, 0.0)

    @jax.jit
    def compute_chunk_accumulators(
        p: Any, phi_c: Any, t1_c: Any, t2_c: Any, g2_c: Any, sigma: Any
    ) -> Any:
        """Compute J^T J, J^T r, and chi2 for a chunk."""

        def chunk_residual(curr_p: Any) -> Any:
            return residual_fn(curr_p, phi_c, t1_c, t2_c, g2_c, sigma)

        r = chunk_residual(p)
        return chunk_normal_equations(r, jax.jacfwd(chunk_residual)(p), loss)

    @jax.jit
    def compute_chunk_chi2(p: Any, phi_c: Any, t1_c: Any, t2_c: Any, g2_c: Any, sigma: Any) -> Any:
        """Compute chi2 (the robust cost under a non-linear loss) for a chunk (no Jacobian)."""
        r = residual_fn(p, phi_c, t1_c, t2_c, g2_c, sigma)
        if loss == "linear":
            return jnp.sum(r**2)
        return robust_cost(r, loss)

    return compute_chunk_accumulators, compute_chunk_chi2


# ---- OOC Worker globals (set by _ooc_worker_init) ----
_w_phi: np.ndarray | None = None
_w_t1: np.ndarray | None = None
_w_t2: np.ndarray | None = None
_w_g2: np.ndarray | None = None
_w_sigma: np.ndarray | None = None
_w_chunk_boundaries: list[tuple[int, int]] = []
_w_compute_accumulators: Callable | None = None
_w_compute_chi2: Callable | None = None
_w_shm_handles: list[multiprocessing.shared_memory.SharedMemory] = []


def _ooc_worker_cleanup() -> None:
    """Close shared memory handles on worker exit."""
    for shm in _w_shm_handles:
        try:
            shm.close()
        except (OSError, ValueError):
            pass


def _ooc_worker_init(
    shm_refs: dict[str, dict[str, Any]],
    physics_config: dict[str, Any],
    chunk_boundaries: list[tuple[int, int]],
    threads_per_worker: int,
) -> None:
    """Initialize a persistent OOC compute worker.

    Sets up JAX/OMP, attaches to shared memory (zero-copy views),
    and creates JIT kernels from physics constants.
    """
    import atexit

    global _w_phi, _w_t1, _w_t2, _w_g2, _w_sigma
    global _w_chunk_boundaries, _w_compute_accumulators
    global _w_compute_chi2, _w_shm_handles

    # Thread pinning
    os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_worker)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)
    os.environ.pop("OMP_PROC_BIND", None)
    os.environ.pop("OMP_PLACES", None)

    # JAX float64 before import (CLAUDE.md rule #8)
    os.environ["JAX_ENABLE_X64"] = "1"  # canonical value, matches xpcsjax/__init__.py

    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    # Persistent compilation cache. xpcsjax-specific default
    # dir (never the upstream homodyne package's), JAX's normal min-compile-time
    # threshold (sub-second compiles are not worth persisting), and a bounded size
    # unless the user set one explicitly.
    cache_dir = os.environ.get(
        "JAX_COMPILATION_CACHE_DIR",
        str(Path(os.path.expanduser("~/.cache/xpcsjax/jax_cache"))),
    )
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    if "JAX_COMPILATION_CACHE_MAX_SIZE" not in os.environ:
        jax.config.update("jax_compilation_cache_max_size", _WORKER_JAX_CACHE_MAX_BYTES)

    # Attach to shared memory arrays (zero-copy)
    _w_shm_handles = []
    arrays: dict[str, np.ndarray] = {}
    for name, ref in shm_refs.items():
        shm = multiprocessing.shared_memory.SharedMemory(name=ref["shm_name"], create=False)
        _w_shm_handles.append(shm)
        arrays[name] = np.ndarray(ref["shape"], dtype=ref["dtype"], buffer=shm.buf)

    # Register cleanup to close shared memory handles on worker exit
    atexit.register(_ooc_worker_cleanup)

    _w_phi = arrays["phi"]
    _w_t1 = arrays["t1"]
    _w_t2 = arrays["t2"]
    _w_g2 = arrays["g2"]
    _w_sigma = arrays.get("sigma")
    _w_chunk_boundaries = chunk_boundaries

    # Create JIT kernels from physics config
    phi_unique = jnp.asarray(physics_config["phi_unique"])
    t1_unique = jnp.asarray(physics_config["t1_unique"])
    t2_unique = jnp.asarray(physics_config["t2_unique"])

    _w_compute_accumulators, _w_compute_chi2 = create_ooc_kernels(
        per_angle_scaling=physics_config["per_angle_scaling"],
        n_phi=physics_config["n_phi"],
        phi_unique=phi_unique,
        t1_unique_global=t1_unique,
        t2_unique_global=t2_unique,
        n_t1=physics_config["n_t1"],
        n_t2=physics_config["n_t2"],
        q_val=physics_config["q"],
        L_val=physics_config["L"],
        dt_val=physics_config["dt"],
        # physics_config always carries the loss (set in out_of_core.py); the "linear" fallback
        # exists only for direct callers that build the dict themselves.
        loss=physics_config.get("loss", "linear"),
    )


def _ooc_compute_chunk(
    args: tuple[np.ndarray, int],
) -> tuple[np.ndarray, np.ndarray, float | np.ndarray]:
    """Compute JtJ, Jtr, chi2 for a single chunk using worker globals.

    Parameters
    ----------
    args : (params_np, chunk_id)
        params_np: current parameter values as numpy array.
        chunk_id: index into _w_chunk_boundaries.

    Returns
    -------
    JtJ, Jtr, chi2 as numpy arrays and float.
    """
    import jax.numpy as jnp

    params_np, chunk_id = args
    start, end = _w_chunk_boundaries[chunk_id]

    phi_c = _w_phi[start:end]  # type: ignore[index]
    t1_c = _w_t1[start:end]  # type: ignore[index]
    t2_c = _w_t2[start:end]  # type: ignore[index]
    g2_c = _w_g2[start:end]  # type: ignore[index]
    sigma_c = _w_sigma[start:end] if _w_sigma is not None else 1.0

    p = jnp.asarray(params_np)
    JtJ, Jtr, chi2 = _w_compute_accumulators(  # type: ignore[misc]
        p,
        jnp.asarray(phi_c),
        jnp.asarray(t1_c),
        jnp.asarray(t2_c),
        jnp.asarray(g2_c),
        jnp.asarray(sigma_c) if isinstance(sigma_c, np.ndarray) else sigma_c,
    )
    chi2_np = np.asarray(chi2)
    # A robust loss returns [cost, stationary_sq, ssr, *metric]; plain least squares one float.
    return np.asarray(JtJ), np.asarray(Jtr), chi2_np if chi2_np.ndim else float(chi2_np)


def _ooc_compute_chi2_chunk(
    args: tuple[np.ndarray, int],
) -> float:
    """Compute chi2 for a single chunk using worker globals (no Jacobian).

    Parameters
    ----------
    args : (params_np, chunk_id)
        params_np: current parameter values as numpy array.
        chunk_id: index into _w_chunk_boundaries.

    Returns
    -------
    chi2 as float.
    """
    import jax.numpy as jnp

    params_np, chunk_id = args
    start, end = _w_chunk_boundaries[chunk_id]

    phi_c = _w_phi[start:end]  # type: ignore[index]
    t1_c = _w_t1[start:end]  # type: ignore[index]
    t2_c = _w_t2[start:end]  # type: ignore[index]
    g2_c = _w_g2[start:end]  # type: ignore[index]
    sigma_c = _w_sigma[start:end] if _w_sigma is not None else 1.0

    p = jnp.asarray(params_np)
    chi2 = _w_compute_chi2(  # type: ignore[misc]
        p,
        jnp.asarray(phi_c),
        jnp.asarray(t1_c),
        jnp.asarray(t2_c),
        jnp.asarray(g2_c),
        jnp.asarray(sigma_c) if isinstance(sigma_c, np.ndarray) else sigma_c,
    )
    return float(chi2)


class OOCSharedArrays:
    """Shared memory manager for OOC flat data arrays.

    Parameters
    ----------
    phi_flat, t1_flat, t2_flat, g2_flat : np.ndarray
        Flat data arrays for the OOC iteration.
    sigma_flat : np.ndarray or None
        Per-point uncertainty weights.
    chunk_boundaries : list of (start, end) tuples
        Index boundaries for each chunk (using sorted/stratified indices).
    """

    def __init__(
        self,
        phi_flat: np.ndarray,
        t1_flat: np.ndarray,
        t2_flat: np.ndarray,
        g2_flat: np.ndarray,
        sigma_flat: np.ndarray | None,
        chunk_boundaries: list[tuple[int, int]],
    ) -> None:
        self._shm_blocks: list[multiprocessing.shared_memory.SharedMemory] = []
        self._refs: dict[str, dict[str, Any]] = {}
        self._chunk_boundaries = chunk_boundaries

        # Validate here (non-JIT) rather than in the JIT kernels below: those
        # kernels can only *substitute* a degenerate sigma (jnp.where(sigma>0,
        # 1/sigma, 1.0)) since raising inside a trace isn't possible, which would
        # silently launder corrupted uncertainty data into unit weights. Match
        # core.py's fit_nlsq_cmaes contract: fail loudly before the fit starts.
        if sigma_flat is not None:
            # +inf is the deliberate mask sentinel (zero weight, counted as masked by the serial
            # kernel and the DOF count), so only NaN is rejected as non-finite here.
            if np.any(np.isnan(sigma_flat)):
                raise ValueError("sigma values must be finite (+inf marks a masked point)")
            if np.any(sigma_flat <= 0):
                raise ValueError("sigma values must be strictly positive")

        try:
            for name, arr in [
                ("phi", phi_flat),
                ("t1", t1_flat),
                ("t2", t2_flat),
                ("g2", g2_flat),
            ]:
                self._create_shm(name, arr)

            if sigma_flat is not None:
                self._create_shm("sigma", sigma_flat)
        except BaseException:
            # A later _create_shm failing must not leak the shm blocks already
            # created by earlier calls — the caller's `ooc_shared is not None`
            # cleanup guard can't run because __init__ never returned.
            self.cleanup()
            raise

    def _create_shm(self, name: str, arr: np.ndarray) -> None:
        shm = multiprocessing.shared_memory.SharedMemory(create=True, size=arr.nbytes)
        buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
        buf[:] = arr
        self._shm_blocks.append(shm)
        self._refs[name] = {
            "shm_name": shm.name,
            "shape": arr.shape,
            "dtype": str(arr.dtype),
        }

    def get_refs(self) -> dict[str, dict[str, Any]]:
        """Get picklable shared memory references."""
        return self._refs

    def cleanup(self) -> None:
        """Close and unlink all shared memory blocks."""
        for shm in self._shm_blocks:
            try:
                shm.close()
                shm.unlink()
            except (OSError, ValueError):
                pass
        self._shm_blocks.clear()

    def __enter__(self) -> OOCSharedArrays:
        """Enter the context manager, returning self."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit the context manager, unlinking all shared memory blocks."""
        self.cleanup()


class OOCComputePool:
    """Persistent process pool for parallel OOC chunk computation.

    Workers share flat data arrays via shared memory and cache JIT kernels.
    The pool persists across L-M iterations (JIT compile once, reuse).

    Parameters
    ----------
    n_workers : int
        Number of parallel compute workers.
    shared_arrays : OOCSharedArrays
        Shared memory manager with data arrays.
    physics_config : dict
        Physics constants for JIT kernel creation.
    chunk_boundaries : list of (start, end)
        Index boundaries for each chunk.
    threads_per_worker : int
        OMP/MKL threads per worker process.
    """

    def __init__(
        self,
        n_workers: int,
        shared_arrays: OOCSharedArrays,
        physics_config: dict[str, Any],
        chunk_boundaries: list[tuple[int, int]],
        threads_per_worker: int = 1,
    ) -> None:
        from concurrent.futures import ProcessPoolExecutor

        self._n_workers = n_workers
        self._n_chunks = len(chunk_boundaries)
        self._shutdown = False

        ctx = multiprocessing.get_context("spawn")
        self._executor = ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_ooc_worker_init,
            initargs=(
                shared_arrays.get_refs(),
                physics_config,
                chunk_boundaries,
                threads_per_worker,
            ),
        )
        logger.info(
            "OOCComputePool started: %d workers, %d chunks",
            n_workers,
            self._n_chunks,
        )

    def compute_accumulators(
        self, params: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, float | np.ndarray]]:
        """Dispatch all chunks to workers and collect (JtJ, Jtr, chi2) tuples.

        Parameters
        ----------
        params : np.ndarray
            Current parameter values.

        Returns
        -------
        list of (JtJ, Jtr, chi2) tuples, one per chunk.
        """
        futures = [
            self._executor.submit(_ooc_compute_chunk, (params, chunk_id))
            for chunk_id in range(self._n_chunks)
        ]
        # Returned in chunk order so callers' reductions are reproducible.
        return self._gather(futures)

    def _gather(self, futures: list[Any]) -> list[Any]:
        """Gather batch results, remembering a timeout so shutdown can kill the workers."""
        try:
            return _gather_in_submission_order(futures)
        except TimeoutError:
            self._stalled = True
            raise

    def compute_chi2(self, params: np.ndarray, stride: int = 1) -> float:
        """Dispatch chi2-only computation across workers (no Jacobian).

        Parameters
        ----------
        params : np.ndarray
            Current parameter values.
        stride : int
            Chunk stride for subsampling (1 = all chunks).

        Returns
        -------
        Estimated total chi2 (scaled if stride > 1).
        """
        chunk_ids = list(range(0, self._n_chunks, stride))
        futures = [
            self._executor.submit(_ooc_compute_chi2_chunk, (params, cid)) for cid in chunk_ids
        ]

        total_chi2 = 0.0
        for chi2 in self._gather(futures):
            total_chi2 += chi2

        if stride > 1 and len(chunk_ids) > 0:
            total_chi2 *= self._n_chunks / len(chunk_ids)
        return total_chi2

    def shutdown(self) -> None:
        """Shut down the pool. Idempotent."""
        if self._shutdown:
            return
        self._shutdown = True
        # wait=False: after an as_completed timeout a stalled worker would
        # otherwise hang the fit here (same hazard the sibling pool documents).
        stalled = getattr(self, "_stalled", False)
        # shutdown(wait=False) leaves a hung worker running (and joined at interpreter exit),
        # so after a batch timeout the workers must be killed explicitly.
        workers = list((getattr(self._executor, "_processes", None) or {}).values())
        self._executor.shutdown(wait=False, cancel_futures=True)
        if stalled:
            if hasattr(self._executor, "kill_workers"):  # Python 3.14+
                self._executor.kill_workers()
            for worker in workers:
                worker.kill()
        logger.info("OOCComputePool shut down")

    def __enter__(self) -> OOCComputePool:
        """Enter the context manager, returning self."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit the context manager, shutting down the worker pool."""
        self.shutdown()
