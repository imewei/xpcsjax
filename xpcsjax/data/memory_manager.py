"""Memory pressure monitoring and GC-pressure response for large XPCS fits.

This module provides:

- Real-time memory pressure monitoring (:class:`MemoryPressureMonitor`) with
  WARNING/CRITICAL logging and a live-array-regime demotion so a large
  in-memory NLSQ solve doesn't get treated as a leak.
- :class:`AdvancedMemoryManager`, which wires that monitor to a
  pressure-triggered GC response: rate-limited ``gc.collect()``, GC
  threshold tuning, and a cooldown-gated ``jax.clear_caches()`` skip that
  fixes a real regression (repeatedly clearing the JIT cache under live
  JAX-array pressure forced XLA recompiles mid-solve, which spiked memory
  and time instead of freeing anything — see
  ``tests/data/test_memory_manager_cache_gating.py``).

The multi-level cache / memory pool / virtual-memory-backed allocation
machinery this module used to also carry (``MemoryPool``,
``get_memory_stats``, ``optimize_for_workload``, ``cleanup_virtual_memory``)
had no caller that ever populated it, so it always acted on empty state; it
was removed in the 2026-09-15 review (finding B2).
"""

import atexit
import gc
import logging
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar, overload

import psutil

# Core dependencies
try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None  # type: ignore[assignment]

# JAX for array and memory management
try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    HAS_JAX = False
    jnp = np  # type: ignore[misc]


# V2 system integration
try:
    from xpcsjax.utils.logging import (
        get_logger,
        log_calls,
        log_exception,
        log_once,
        log_performance,
        logged_errors,
    )

    HAS_V2_LOGGING = True
except ImportError:
    from contextlib import contextmanager as _contextmanager

    HAS_V2_LOGGING = False

    def get_logger(name):  # type: ignore[no-untyped-def,misc]
        return logging.getLogger(name)

    def log_performance(*args, **kwargs):  # type: ignore[no-untyped-def,misc]
        return lambda f: f

    def log_calls(*args, **kwargs):  # type: ignore[no-untyped-def,misc]
        return lambda f: f

    def log_exception(*args, **kwargs):  # type: ignore[no-untyped-def,misc]
        return None

    def log_once(*args, **kwargs):  # type: ignore[no-untyped-def,misc]
        return None

    @_contextmanager  # type: ignore[misc]
    def logged_errors(*args, **kwargs):  # type: ignore[no-untyped-def,misc]
        # Fallback when the Phase-1 helper is unavailable.  Matches the real
        # helper's policy contract: "reraise" re-raises, "suppress" swallows.
        policy = kwargs.get("policy", "suppress")
        try:
            yield
        except Exception:
            if policy == "reraise":
                raise


logger = get_logger(__name__)

T = TypeVar("T")

# Global registry of active MemoryPressureMonitor instances to prevent threads running on exit
_active_monitors: weakref.WeakSet[Any] = weakref.WeakSet()


def _cleanup_active_monitors() -> None:
    """Clean up all active memory pressure monitors on interpreter exit."""
    # Runs only at interpreter shutdown (atexit). By now a test harness or host
    # application may have already closed the stream backing the root logger's
    # handlers, so the best-effort log calls reached below (e.g. stop_monitoring's
    # "monitoring stopped" info line) would trip logging.Handler.handleError and
    # print a spurious "--- Logging error --- / I/O operation on closed file" to
    # stderr. There is no consumer for log records during shutdown, so silence
    # that exception reporting for the remainder of the process. Deliberately not
    # restored: the interpreter is exiting and this handler has no other caller.
    logging.raiseExceptions = False
    for monitor in list(_active_monitors):
        with logged_errors(
            logger,
            "atexit_stop_monitoring",
            policy="suppress",
            level=logging.DEBUG,
            once_key=f"{id(monitor)}:memmgr:atexit_stop_monitoring",
        ):
            monitor.stop_monitoring()


atexit.register(_cleanup_active_monitors)


@overload
def _as_weak_callable(fn: Callable[..., Any]) -> Callable[..., Any]: ...
@overload
def _as_weak_callable(fn: None) -> None: ...
def _as_weak_callable(fn: Callable[..., Any] | None) -> Callable[..., Any] | None:
    """Wrap a bound method so holding it doesn't keep its owner alive.

    Callers commonly register bound methods of the object that owns a
    :class:`MemoryPressureMonitor` (e.g. ``AdvancedMemoryManager`` registering
    its own ``_handle_memory_warning``). A strong reference back creates an
    owner<->monitor cycle that refcounting can't break, so the owner's
    ``__del__`` (which stops the monitor's daemon thread) only runs once the
    cyclic GC happens to sweep it -- arbitrarily late. In test suites this
    lets the thread outlive the log handlers of the test that created it,
    logging into an already-closed stream. Weakly wrapping bound methods lets
    plain refcounting collect the owner as soon as the caller drops its
    reference, so cleanup (and thread shutdown) happens promptly. Non-method
    callables are returned unchanged since they don't create this cycle.

    Callers must keep their own strong reference to a registered bound
    method's owner -- once it is collected, the wrapper below raises
    ``ReferenceError`` on every subsequent call, which every caller in this
    module treats as non-fatal (logged, not propagated).
    """
    if fn is None or getattr(fn, "__self__", None) is None:
        return fn
    try:
        weak_method = weakref.WeakMethod(fn)
    except TypeError:
        # Not every "has __self__" callable is weakly referenceable (e.g.
        # builtin bound methods like list.append, or bound methods of a
        # __slots__ class without __weakref__). Such callables can't form the
        # owner<->monitor cycle this helper exists to break anyway (their
        # __self__ isn't AdvancedMemoryManager), so fall back to a strong ref.
        return fn

    def _resolved(*args: Any, **kwargs: Any) -> Any:
        bound = weak_method()
        if bound is None:
            raise ReferenceError("callback target was garbage collected")
        return bound(*args, **kwargs)

    return _resolved


class _GCThresholdOwner:
    """Single process-wide owner of the temporary GC-threshold tightening.

    ``gc.set_threshold`` is process state, so several managers must not each save and
    restore their own copy (the second would save the first's tightened values and
    "restore" them). The first requester records the baseline; the effective thresholds
    are that baseline divided by the strongest active request; the last release puts the
    baseline back.
    """

    def __init__(self) -> None:
        # Reentrant: a cyclic-GC pass inside request()/release() can finalize another
        # manager whose __del__ calls release() on this same thread.
        self._lock = threading.RLock()
        self._baseline: tuple[int, ...] | None = None
        self._divisors: dict[int, float] = {}

    def request(self, owner: object, divisor: float) -> None:
        """Tighten the thresholds on behalf of ``owner`` (``divisor`` > 1)."""
        with self._lock:
            if not self._divisors:
                self._baseline = gc.get_threshold()
            self._divisors[id(owner)] = divisor
            assert self._baseline is not None
            strongest = max(self._divisors.values())
            # Clamp to >=1 so a generation is never disabled (0 turns collection off).
            gc.set_threshold(*(max(1, int(t / strongest)) for t in self._baseline))

    def release(self, owner: object) -> None:
        """Drop ``owner``'s request; restore the baseline when none remain."""
        with self._lock:
            if self._divisors.pop(id(owner), None) is None:
                return
            assert self._baseline is not None
            if self._divisors:
                strongest = max(self._divisors.values())
                gc.set_threshold(*(max(1, int(t / strongest)) for t in self._baseline))
            else:
                gc.set_threshold(*self._baseline)
                self._baseline = None


_GC_THRESHOLDS = _GCThresholdOwner()


@dataclass
class MemoryStats:
    """Comprehensive memory statistics and monitoring."""

    total_memory_gb: float = 0.0
    available_memory_gb: float = 0.0
    used_memory_gb: float = 0.0
    memory_pressure: float = 0.0  # 0.0-1.0 scale

    # Pool statistics
    allocated_pools: int = 0
    active_pools: int = 0
    pool_memory_gb: float = 0.0
    pool_efficiency: float = 0.0

    # Allocation patterns
    allocation_rate: float = 0.0  # allocations per second
    deallocation_rate: float = 0.0  # deallocations per second
    fragmentation_ratio: float = 0.0  # 0.0-1.0, higher = more fragmented

    # System pressure indicators
    swap_usage_gb: float = 0.0
    page_faults_per_sec: float = 0.0
    gc_collections_per_min: float = 0.0

    # Performance impact
    allocation_latency_ms: float = 0.0
    memory_throughput_mbps: float = 0.0

    def update_system_stats(self) -> None:
        """Refresh the system memory fields from :mod:`psutil` in place."""
        memory_info = psutil.virtual_memory()
        swap_info = psutil.swap_memory()

        self.total_memory_gb = memory_info.total / (1024**3)
        self.available_memory_gb = memory_info.available / (1024**3)
        self.used_memory_gb = memory_info.used / (1024**3)
        self.memory_pressure = memory_info.percent / 100.0
        self.swap_usage_gb = swap_info.used / (1024**3)


class MemoryPressureMonitor:
    """Real-time memory pressure monitoring with adaptive responses.

    Monitors system memory usage and triggers appropriate responses
    to prevent out-of-memory conditions.
    """

    def __init__(
        self,
        warning_threshold: float = 0.75,
        critical_threshold: float = 0.9,
        monitoring_interval: float = 1.0,
        live_array_regime_check: Callable[[], bool] | None = None,
    ):
        """Initialize the memory pressure monitor.

        Parameters
        ----------
        warning_threshold : float, optional
            Memory pressure (0.0-1.0) at which warning responses fire.
        critical_threshold : float, optional
            Memory pressure (0.0-1.0) at which critical responses fire.
        monitoring_interval : float, optional
            Polling interval in seconds for the background loop.
        live_array_regime_check : callable, optional
            Zero-arg predicate returning ``True`` when the resident pressure is
            held by *live* JAX/NumPy arrays (GC freeing nothing) rather than
            reclaimable garbage. When it returns ``True`` the pressure events are
            not actionable, so they are logged calmly (warning -> DEBUG, critical
            -> WARNING with a "live arrays, no action" framing) instead of as
            actionable WARNING/CRITICAL. Defaults to "never a live-array regime"
            (preserving standalone behavior).
        """
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.monitoring_interval = monitoring_interval
        self._live_array_regime_check = _as_weak_callable(live_array_regime_check)

        self.stats = MemoryStats()
        self._monitoring_active = False
        self._monitoring_thread: threading.Thread | None = None
        self._shutdown_event = threading.Event()

        # Pressure response callbacks
        self._warning_callbacks: list[Callable] = []
        self._critical_callbacks: list[Callable] = []
        self._recovery_callbacks: list[Callable] = []

        # Pressure state tracking to prevent duplicate logs
        self._last_pressure_state: str = "normal"  # "normal", "warning", "critical"
        self._recovery_logged: bool = False  # Track if recovery was already logged
        self._warning_logged: bool = False  # Track if warning was already logged
        self._critical_logged: bool = False  # Track if critical was already logged

        # GC rate limiting to avoid wasteful calls
        self._last_gc_freed: int = -1  # Objects freed in last GC (-1 = never run)
        self._consecutive_zero_gc: int = 0  # Count of consecutive GC calls that freed 0

        # Register this monitor
        _active_monitors.add(self)

        logger.info(
            f"Memory pressure monitor initialized: warning={warning_threshold}, "
            f"critical={critical_threshold}",
        )

    def start_monitoring(self) -> None:
        """Start background memory pressure monitoring."""
        if self._monitoring_active:
            logger.warning("Memory monitoring already active")
            return
        previous = self._monitoring_thread
        if previous is not None and previous.is_alive():
            # stop_monitoring() timed out joining it; clearing the shared shutdown event now
            # would let the old worker keep running next to the new one.
            logger.warning("Previous memory monitor thread is still stopping; not restarting")
            return

        self._monitoring_active = True
        self._shutdown_event.clear()

        # Register this monitor in active list
        _active_monitors.add(self)

        self._monitoring_thread = threading.Thread(
            target=self._monitoring_loop,
            name="MemoryPressureMonitor",
            daemon=True,
        )
        self._monitoring_thread.start()

        logger.info("Memory pressure monitoring started")

    def stop_monitoring(self) -> None:
        """Stop memory pressure monitoring."""
        self._monitoring_active = False
        self._shutdown_event.set()
        _active_monitors.discard(self)

        with logged_errors(
            logger, "join_monitoring_thread", policy="suppress", level=logging.DEBUG
        ):
            if self._monitoring_thread and self._monitoring_thread.is_alive():
                self._monitoring_thread.join(timeout=2.0)

        logger.info("Memory pressure monitoring stopped")

    def _monitoring_loop(self) -> None:
        """Run the background monitoring loop until shutdown is requested.

        Repeatedly refreshes statistics and checks pressure levels at
        :attr:`monitoring_interval`. Errors are rate-limited to one WARNING per
        ~5-minute window per instance, with a longer back-off wait after a
        failure.
        """
        while self._monitoring_active and not self._shutdown_event.is_set():
            try:
                self._update_stats()
                self._check_pressure_levels()
                self._shutdown_event.wait(self.monitoring_interval)
            except Exception as exc:
                # Time-windowed key (one record per ~5-min window per instance) at
                # WARNING, not a single stable DEBUG key. A stable key permanently
                # silenced the loop after its first error — a persistently broken
                # monitor (stuck psutil, repeatedly-raising callback) then went
                # invisible at every default log level. The window re-surfaces a
                # continuing fault while still bounding log volume.
                _window = int(time.monotonic()) // 300
                log_once(
                    logger,
                    logging.WARNING,
                    f"{id(self)}:memmgr:monitoring_loop:{_window}",
                    "Memory monitoring error: %s",
                    exc,
                )
                with logged_errors(
                    logger,
                    "monitoring_loop_backoff_wait",
                    policy="suppress",
                    level=logging.DEBUG,
                ):
                    self._shutdown_event.wait(5.0)  # Longer wait on error

    def _update_stats(self) -> None:
        """Update memory statistics."""
        with logged_errors(
            logger,
            "update_stats",
            policy="suppress",
            level=logging.DEBUG,
            once_key=f"{id(self)}:memmgr:update_stats",
        ):
            self.stats.update_system_stats()

    def _check_pressure_levels(self) -> None:
        """Check memory pressure levels and trigger responses.

        Only logs state transitions to avoid log spam. Callbacks are triggered
        on state entry only, not every monitoring cycle.
        """
        current_pressure = self.stats.memory_pressure
        # Preserve prior state (and its latch flags) in the hysteresis dead-zone
        # between warning_threshold*0.8 and warning_threshold, where no branch
        # fires; only the recovery branch below transitions to "normal".
        new_state = self._last_pressure_state

        if current_pressure >= self.critical_threshold:
            new_state = "critical"
            # Only trigger on state transition to critical
            if not self._critical_logged:
                self._trigger_critical_response()
                self._critical_logged = True
                self._warning_logged = False  # Reset warning flag
            self._recovery_logged = False  # Reset recovery flag
        elif current_pressure >= self.warning_threshold:
            new_state = "warning"
            # Only trigger on state transition to warning
            if not self._warning_logged:
                self._trigger_warning_response()
                self._warning_logged = True
                self._critical_logged = False  # Reset critical flag
            self._recovery_logged = False  # Reset recovery flag
        elif current_pressure < self.warning_threshold * 0.8:  # Recovery threshold
            new_state = "normal"
            # Only trigger recovery callback on state transition (not every cycle)
            if self._last_pressure_state in ("warning", "critical") and not self._recovery_logged:
                self._trigger_recovery_response()
                self._recovery_logged = True
            # Reset warning/critical flags when recovered
            self._warning_logged = False
            self._critical_logged = False

        # Update state
        self._last_pressure_state = new_state

    def _live_array_regime(self) -> bool:
        """Whether the current pressure is live JAX/NumPy arrays (not garbage).

        Delegates to the injected ``live_array_regime_check`` predicate; returns
        ``False`` (the actionable default) when no predicate was supplied or it
        raises. See :meth:`__init__`.
        """
        if self._live_array_regime_check is None:
            return False
        try:
            return bool(self._live_array_regime_check())
        except Exception as exc:
            # Mirrors the DEBUG log_once used by the callback trigger paths
            # below -- without it, a garbage-collected weakly-wrapped check
            # target (see _as_weak_callable) fails completely silently here,
            # unlike every other consumer of a weak-wrapped callable in this
            # class.
            log_once(
                logger,
                logging.DEBUG,
                f"{id(self)}:memmgr:live_array_regime_check",
                "live_array_regime_check failed, defaulting to False: %s",
                exc,
            )
            return False

    def _trigger_warning_response(self) -> None:
        """Trigger warning-level memory pressure response.

        In the live-array regime the warning is not actionable (nothing the
        manager does can free a live working set), so it is logged at DEBUG with
        an explicit "no action" note instead of an alarming WARNING — these fits
        legitimately run hot and the pressure is transient, not a leak.
        """
        if self._live_array_regime():
            logger.debug(
                "Memory pressure %.1f%% (available: %.1fGB) - live JAX/NumPy "
                "arrays, no action available (GC freeing 0; not a leak).",
                self.stats.memory_pressure * 100.0,
                self.stats.available_memory_gb,
            )
        else:
            logger.warning(
                f"Memory pressure warning: {self.stats.memory_pressure:.1%} "
                f"(available: {self.stats.available_memory_gb:.1f}GB)",
            )

        for callback in self._warning_callbacks:
            try:
                callback(self.stats)
            except Exception as exc:
                log_once(
                    logger,
                    logging.DEBUG,
                    f"{id(self)}:memmgr:warning_callback:{id(callback)}",
                    "Warning callback failed: %s",
                    exc,
                )

    def _trigger_critical_response(self) -> None:
        """Trigger critical-level memory pressure response.

        In the live-array regime the event is logged at WARNING (not CRITICAL):
        the 90%+ state stays *visible* in case it is a genuine OOM climb, but is
        reframed as best-effort-only since emergency cleanup cannot free a live
        working set. Outside the regime the original CRITICAL is preserved.
        """
        if self._live_array_regime():
            logger.warning(
                "Memory pressure %.1f%% (available: %.1fGB) - live JAX/NumPy "
                "arrays (GC freeing 0); emergency cleanup is best-effort only. "
                "Not a leak; watch for sustained climb toward OOM.",
                self.stats.memory_pressure * 100.0,
                self.stats.available_memory_gb,
            )
        else:
            logger.critical(
                f"Critical memory pressure: {self.stats.memory_pressure:.1%} "
                f"(available: {self.stats.available_memory_gb:.1f}GB)",
            )

        for callback in self._critical_callbacks:
            try:
                callback(self.stats)
            except Exception as exc:
                log_once(
                    logger,
                    logging.DEBUG,
                    f"{id(self)}:memmgr:critical_callback:{id(callback)}",
                    "Critical callback failed: %s",
                    exc,
                )

    def _trigger_recovery_response(self) -> None:
        """Trigger recovery-level response when pressure decreases."""
        for callback in self._recovery_callbacks:
            try:
                callback(self.stats)
            except Exception as exc:
                log_once(
                    logger,
                    logging.DEBUG,
                    f"{id(self)}:memmgr:recovery_callback:{id(callback)}",
                    "Recovery callback failed: %s",
                    exc,
                )

    def register_warning_callback(
        self,
        callback: Callable[[MemoryStats], None],
    ) -> None:
        """Register a callback invoked when warning pressure is entered.

        Parameters
        ----------
        callback : callable
            Function receiving the current :class:`MemoryStats`. If this is a
            bound method, only a weak reference to its owner is kept (see
            :func:`_as_weak_callable`); once the owner is garbage collected
            the callback silently stops firing (logged once at DEBUG)
            instead of keeping the owner alive.
        """
        self._warning_callbacks.append(_as_weak_callable(callback))

    def register_critical_callback(
        self,
        callback: Callable[[MemoryStats], None],
    ) -> None:
        """Register a callback invoked when critical pressure is entered.

        Parameters
        ----------
        callback : callable
            Function receiving the current :class:`MemoryStats`. If this is a
            bound method, only a weak reference to its owner is kept (see
            :func:`_as_weak_callable`); once the owner is garbage collected
            the callback silently stops firing (logged once at DEBUG)
            instead of keeping the owner alive.
        """
        self._critical_callbacks.append(_as_weak_callable(callback))

    def register_recovery_callback(
        self,
        callback: Callable[[MemoryStats], None],
    ) -> None:
        """Register a callback invoked when pressure recovers to normal.

        Parameters
        ----------
        callback : callable
            Function receiving the current :class:`MemoryStats`. If this is a
            bound method, only a weak reference to its owner is kept (see
            :func:`_as_weak_callable`); once the owner is garbage collected
            the callback silently stops firing (logged once at DEBUG)
            instead of keeping the owner alive.
        """
        self._recovery_callbacks.append(_as_weak_callable(callback))

    def __del__(self) -> None:
        """Destructor to ensure cleanup when garbage collected."""
        # Plain try/except: at interpreter shutdown module globals (logged_errors, logger) may
        # already be torn down, and a context-manager wrapper would raise out of __del__.
        try:
            self.stop_monitoring()
        except Exception:
            pass


class AdvancedMemoryManager:
    """Advanced memory manager with intelligent allocation strategies.

    Provides dynamic memory allocation, pool management, pressure monitoring,
    and optimization strategies for massive XPCS datasets.
    """

    @log_calls(include_args=False)
    def __init__(self, config: dict[str, Any] | None = None):
        """Initialize the advanced memory manager.

        Reads the ``"memory"`` sub-dict of ``config`` for thresholds, GC, and
        virtual-memory settings, wires up the pressure-response callbacks, and
        starts the pressure monitor unless monitoring is disabled.

        Parameters
        ----------
        config : dict or None, optional
            Memory management configuration.
        """
        self.config = config or {}
        self.memory_config = self.config.get("memory") or {}

        # Memory pressure monitoring
        # Explicit YAML nulls fall back to the defaults (``.get(k, d)`` only covers missing keys).
        def _cfg(key: str, default: float) -> float:
            value = self.memory_config.get(key)
            return default if value is None else value

        warning_threshold = _cfg("warning_threshold", 0.75)
        critical_threshold = _cfg("critical_threshold", 0.9)
        monitoring_interval = _cfg("monitoring_interval", 1.0)

        self.pressure_monitor = MemoryPressureMonitor(
            warning_threshold,
            critical_threshold,
            monitoring_interval,
            # Teach the monitor when pressure is unactionable (live arrays) so it
            # logs calmly instead of crying WARNING/CRITICAL every cycle. Bound
            # method reads the GC signal defensively (it is set just below).
            live_array_regime_check=self._in_live_array_regime,
        )

        # Register pressure response callbacks
        self.pressure_monitor.register_warning_callback(self._handle_memory_warning)
        self.pressure_monitor.register_critical_callback(self._handle_memory_critical)
        self.pressure_monitor.register_recovery_callback(self._handle_memory_recovery)

        # Garbage collection optimization
        gc_optimization = self.memory_config.get("gc_optimization")
        self._gc_optimization_enabled = True if gc_optimization is None else gc_optimization
        self._gc_threshold_multiplier = 2.0  # Reduce GC frequency under pressure

        # Process GC thresholds are tightened/restored through the shared _GC_THRESHOLDS owner.
        # `_gc_closed` (set by shutdown under the lock) stops a monitor callback that was
        # still in flight from re-tightening them after this manager released its request.
        self._gc_closed = False
        self._gc_close_lock = threading.Lock()

        # GC rate limiting (owned by this class, not by pressure_monitor).
        # Guarded by `_gc_state_lock`: `_emergency_memory_cleanup` can run on a
        # foreground allocation thread while the monitor's critical callback
        # runs the same code on the daemon thread, so the read-modify-write of
        # these counters (and the cache-clear cooldown check-then-act) must be
        # serialized.
        self._gc_state_lock = threading.Lock()
        self._consecutive_zero_gc: int = 0
        self._last_gc_freed: int = 0
        self._probe_gc_on_next_warning: bool = False

        # JAX compilation-cache-clear gating (see _maybe_clear_jax_caches).
        # Clearing the JIT cache mid-solve evicts compiled XLA executables and
        # forces a recompile on the next solver step (these fits are
        # cold-compile-dominated), so it is gated on a cooldown and on whether
        # GC is actually freeing anything. Baseline -inf so the FIRST clear is
        # always allowed (monotonic() can be < cooldown on a freshly booted box).
        self._last_jax_cache_clear: float = float("-inf")
        self._jax_cache_clear_cooldown_s: float = float(_cfg("jax_cache_clear_cooldown_s", 60.0))

        # Start monitoring
        enable_monitoring = self.memory_config.get("enable_monitoring")
        if True if enable_monitoring is None else enable_monitoring:
            self.pressure_monitor.start_monitoring()

        logger.info("Advanced memory manager initialized")

    def _in_live_array_regime(self) -> bool:
        """Whether recent GC freed nothing => pressure is live JAX/NumPy arrays.

        Reuses the same ``_consecutive_zero_gc >= 3`` signal that gates the GC
        skip and the JAX cache-clear: when three consecutive collections free
        nothing, the resident memory is a live working set (e.g. an active NLSQ
        solve), not reclaimable garbage. In that regime memory-pressure events
        are not actionable, so the monitor and these callbacks log them calmly.
        Read defensively via ``getattr`` because the monitor (which calls this)
        is constructed before ``_consecutive_zero_gc`` is assigned.
        """
        return getattr(self, "_consecutive_zero_gc", 0) >= 3

    def _record_gc_result(self, collected: int) -> None:
        """Update the live-array-regime counters from a ``gc.collect()`` result.

        Single locked writer for ``_consecutive_zero_gc`` / ``_last_gc_freed`` so
        the monitor's critical callback (daemon thread) and foreground allocation
        threads cannot race the read-modify-write. ALL gc.collect() sites route
        through here. A productive collection (``collected > 0``) resets the
        regime — this is how the live-array state self-heals once memory becomes
        reclaimable again (e.g. after a solve frees its working set), without
        flickering the warning demotion on every transient recovery.
        """
        with self._gc_state_lock:
            if collected == 0:
                self._consecutive_zero_gc += 1
            else:
                self._consecutive_zero_gc = 0
            self._last_gc_freed = collected

    def _tighten_gc(self, divisor: float) -> None:
        """Ask the shared owner to tighten GC thresholds, unless this manager is shut down."""
        with self._gc_close_lock:
            if not self._gc_closed:
                _GC_THRESHOLDS.request(self, divisor)

    def _handle_memory_warning(self, stats: MemoryStats) -> None:
        """Handle memory pressure warning.

        Includes GC rate-limiting to avoid wasteful calls when GC cannot
        free memory (e.g., during JAX/NumPy-heavy workloads where memory
        is actively referenced).

        Note: the live-array demotion below reflects the regime established by
        PRIOR cycles — on the very event that establishes the 3rd zero-GC the
        log may still read as actionable while the cache-clear gate (which runs
        after this cycle's collect) already treats it as live. This one-cycle
        lag is intentional and harmless; the regime is a hysteresis signal.
        """
        if self._in_live_array_regime():
            logger.debug(
                "Memory pressure (live JAX/NumPy arrays) - monitoring only, no "
                "effective optimization available."
            )
        else:
            logger.warning("Memory pressure warning - triggering optimization")

        # Trigger garbage collection with rate-limiting
        # Skip GC if previous calls consistently freed 0 objects (JAX/NumPy workload)
        if self._gc_optimization_enabled:
            # Skip GC if we've had 3+ consecutive zero-result collections
            # This indicates memory is in use by JAX/NumPy, not collectable
            # The first warning after a recovery probes with a real collection so the latch
            # can reset once memory is reclaimable again (callbacks fire on state entry only,
            # and only critical events collected before, so a warning-only workload stayed
            # latched forever).
            skip = self._consecutive_zero_gc >= 3
            if skip:
                with self._gc_state_lock:
                    if self._probe_gc_on_next_warning:
                        self._probe_gc_on_next_warning = False
                        skip = False
            if skip:
                logger.debug(
                    "Skipping GC - previous calls freed 0 objects "
                    "(memory likely in JAX/NumPy arrays)"
                )
            else:
                collected = gc.collect()
                logger.debug(f"Garbage collection freed {collected} objects")
                self._record_gc_result(collected)

        # Adjust GC thresholds to be more aggressive (divide from the captured
        # baseline, not the current value, so repeated warnings don't compound
        # the thresholds toward 0). Clamp to >=1 so a generation is never
        # disabled (a 0 gen0 threshold turns off automatic collection).
        if self._gc_optimization_enabled:
            with logged_errors(
                logger, "warning_gc_threshold", policy="suppress", level=logging.DEBUG
            ):
                self._tighten_gc(self._gc_threshold_multiplier)

    def _handle_memory_critical(self, stats: MemoryStats) -> None:
        """Handle critical memory pressure."""
        if self._in_live_array_regime():
            logger.debug(
                "Critical memory pressure (live JAX/NumPy arrays) - running "
                "best-effort cleanup (expected no-op; not a leak)."
            )
        else:
            logger.critical("Critical memory pressure - performing emergency cleanup")

        with logged_errors(logger, "emergency_cleanup", policy="suppress", level=logging.DEBUG):
            self._emergency_memory_cleanup()

        # More aggressive GC threshold adjustment (from the captured baseline,
        # clamped to >=1 — see _handle_memory_warning).
        if self._gc_optimization_enabled:
            with logged_errors(
                logger, "critical_gc_threshold", policy="suppress", level=logging.DEBUG
            ):
                self._tighten_gc(self._gc_threshold_multiplier * 2)

    def _handle_memory_recovery(self, stats: MemoryStats) -> None:
        """Handle memory pressure recovery."""
        logger.info("Memory pressure recovered - restoring normal operation")
        # Arm one GC probe for the next warning (see _handle_memory_warning).
        with self._gc_state_lock:
            self._probe_gc_on_next_warning = True

        # Release this manager's tightening; the shared owner restores the baseline it recorded
        # when the first manager tightened them (not a hardcoded (700, 10, 10)).
        if self._gc_optimization_enabled:
            with logged_errors(
                logger, "recovery_gc_threshold", policy="suppress", level=logging.DEBUG
            ):
                _GC_THRESHOLDS.release(self)

    def _emergency_memory_cleanup(self) -> None:
        """Perform emergency memory cleanup.

        Under an active JAX/NumPy workload (e.g. a large NLSQ solve) the resident
        memory is held by *live* device/host arrays — not Python garbage and not
        pooled buffers. ``gc.collect()`` then frees nothing, and
        ``jax.clear_caches()`` cannot free the live working set either; it only
        evicts compiled XLA executables, forcing a recompile on the next solver
        step (these fits are cold-compile-dominated). Repeatedly clearing the
        cache mid-solve is a feedback loop that *raises* peak memory and
        wall-time while reclaiming nothing. So both responses are gated on
        whether they can plausibly help instead of fired unconditionally.
        """
        if self._in_live_array_regime():
            logger.debug("Performing emergency memory cleanup (live arrays; best-effort)")
        else:
            logger.warning("Performing emergency memory cleanup")

        # One collection — and stop if it frees nothing (live arrays, not
        # garbage). Looping 3× when the first pass already freed 0 is pure waste
        # and floods the log under sustained pressure.
        with logged_errors(logger, "emergency_gc", policy="suppress", level=logging.DEBUG):
            collected = gc.collect()
            logger.debug(f"Emergency GC collected {collected} objects")
            self._record_gc_result(collected)

        # JAX cache clear: only when it can plausibly help and not too often.
        if HAS_JAX and hasattr(jax, "clear_caches"):
            self._maybe_clear_jax_caches()
        elif HAS_JAX:
            logger.debug("JAX clear_caches() not available (older JAX version)")

    def _maybe_clear_jax_caches(self) -> None:
        """Clear JAX's compilation cache only when it can plausibly free memory.

        Skips the clear when (a) recent GC passes freed nothing — a reliable
        signal that the pressure is live JAX/NumPy arrays a cache-clear cannot
        release — or (b) a clear already happened within the cooldown window.
        Clearing the JIT cache mid-solve forces XLA recompilation (extra memory
        and time) without touching the live working set, so suppressing it
        during an active fit is strictly beneficial. When memory is genuinely
        reclaimable (GC productive) and the cooldown has elapsed, the clear
        proceeds exactly as before.

        The regime check and the cooldown check-then-set run under
        ``_gc_state_lock`` so two threads (the daemon monitor's critical
        callback and a foreground allocation) cannot both pass the cooldown and
        issue duplicate ``jax.clear_caches()`` calls. The actual (slow) clear
        runs outside the lock once this thread has claimed the cooldown slot.
        """
        if not HAS_JAX:  # self-safe even if called directly without the guard
            return

        # Decide under the lock; act outside it. `skip_reason` carries the
        # decision out so logging/clearing happen without holding the lock.
        skip_reason: str | None = None
        with self._gc_state_lock:
            if self._consecutive_zero_gc >= 3:
                skip_reason = "live"
            else:
                now = time.monotonic()
                if (now - self._last_jax_cache_clear) < self._jax_cache_clear_cooldown_s:
                    skip_reason = "cooldown"
                else:
                    # Claim the slot before releasing so a concurrent caller
                    # sees the advanced timestamp and skips.
                    self._last_jax_cache_clear = now

        if skip_reason == "live":
            log_once(
                logger,
                logging.DEBUG,
                f"{id(self)}:memmgr:skip_jax_cache_clear_live",
                "Skipping jax.clear_caches() - pressure is live JAX/NumPy arrays "
                "(GC freed 0); clearing would force recompiles without freeing the "
                "working set.",
            )
            return
        if skip_reason == "cooldown":
            logger.debug(
                "Skipping jax.clear_caches() - within %.0fs cooldown "
                "(avoids mid-solve recompile thrashing).",
                self._jax_cache_clear_cooldown_s,
            )
            return

        with logged_errors(logger, "jax_memory_cleanup", policy="suppress", level=logging.DEBUG):
            jax.clear_caches()
            logger.debug("Cleared JAX compilation cache")

    def shutdown(self) -> None:
        """Shutdown memory manager and cleanup resources."""
        logger.info("Shutting down advanced memory manager")

        # Stop monitoring
        with logged_errors(
            logger, "shutdown_stop_monitoring", policy="suppress", level=logging.DEBUG
        ):
            self.pressure_monitor.stop_monitoring()

        # Restore process-wide GC thresholds if pressure handling altered them.
        # Only _handle_memory_recovery did this before, so a shutdown that
        # happens while thresholds are still degraded (no intervening
        # recovery event) left gc.get_threshold() permanently changed for the
        # rest of the process.
        with logged_errors(logger, "shutdown_restore_gc", policy="suppress", level=logging.DEBUG):
            with self._gc_close_lock:
                self._gc_closed = True
                _GC_THRESHOLDS.release(self)  # no-op when this manager never tightened them

        # Final garbage collection
        with logged_errors(logger, "shutdown_gc", policy="suppress", level=logging.DEBUG):
            gc.collect()

        logger.info("Advanced memory manager shutdown complete")

    def __enter__(self) -> "AdvancedMemoryManager":
        """Enter the context manager.

        Returns
        -------
        AdvancedMemoryManager
            This instance.
        """
        return self

    def __exit__(self, exc_type, _exc_val, _exc_tb) -> None:  # type: ignore[no-untyped-def]
        """Exit the context manager, releasing resources via :meth:`shutdown`."""
        self.shutdown()

    def __del__(self) -> None:
        """Destructor to ensure cleanup when garbage collected."""
        try:  # see MemoryPressureMonitor.__del__: no module-global helpers at shutdown
            self.shutdown()
        except Exception:
            pass


# Export main classes and functions
__all__ = [
    "AdvancedMemoryManager",
    "MemoryPressureMonitor",
    "MemoryStats",
]
