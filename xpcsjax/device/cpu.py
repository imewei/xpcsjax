"""CPU-primary optimization strategies for high-performance computing.

Optimized for 36/128-core HPC nodes with intelligent thread management and
JAX CPU configuration.

Key Features:
- CPU core detection and optimal thread allocation
- JAX CPU-specific optimizations for HPC environments
- Memory-efficient processing strategies
- NUMA-aware configuration
- Intel/AMD architecture detection and optimization

HPC Environment Support:
- 36-core HPC nodes (typical cluster setup)
- 128-core HPC nodes (high-end clusters)
- Multi-socket NUMA systems
- Intel Xeon and AMD EPYC processors
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess  # nosec B404
from typing import Any

import psutil

from xpcsjax.utils.logging import get_logger, log_exception

logger = get_logger(__name__)


def _jax_backend_initialized() -> bool:
    """Return True if a JAX backend is already live.

    XLA reads ``XLA_FLAGS`` exactly once, when the backend is first initialized.
    After that, mutating the env var has no effect. Checking the live-backend
    registry (best-effort across JAX versions, with a ``sys.modules`` fallback)
    lets ``configure_cpu_jax`` warn instead of silently writing ignored flags.
    """
    try:
        from jax._src import xla_bridge

        return bool(getattr(xla_bridge, "_backends", None))
    except Exception as exc:
        import sys

        log_exception(
            logger,
            exc,
            context={
                "operation": "jax_backend_live_probe",
                "fallback": "sys.modules",
            },
            level=logging.DEBUG,
        )
        return "jax" in sys.modules


# JAX imports with fallback
try:
    import jax

    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    jax = None  # type: ignore[assignment]


def _allowed_cpu_count(default: int) -> int:
    """Return the number of CPUs this process is allowed to use, else ``default``."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):  # not available on macOS/Windows
        return default


def detect_cpu_info() -> dict[str, Any]:
    """Detect CPU architecture and capabilities for optimization.

    Returns
    -------
    dict
        CPU information including cores, architecture, and optimization hints
    """
    info: dict[str, Any] = {
        "physical_cores": psutil.cpu_count(logical=False) or 1,
        "logical_cores": psutil.cpu_count(logical=True) or 1,
        # Logical CPUs this process may actually run on (taskset/cgroup cpuset/SLURM); equals
        # logical_cores where the platform has no affinity API.
        "available_cores": _allowed_cpu_count(psutil.cpu_count(logical=True) or 1),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "numa_nodes": 1,  # Default
        "cpu_brand": "Unknown",
        "supports_avx": False,
        "supports_avx512": False,
        "optimization_flags": [],
    }

    try:
        # Try to get CPU brand information
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                cpuinfo = f.read()
                for line in cpuinfo.split("\n"):
                    parts = line.split(":", 1)
                    if len(parts) != 2:
                        continue
                    if "model name" in line and info["cpu_brand"] == "Unknown":
                        info["cpu_brand"] = parts[1].strip()
                    elif "flags" in line or "Features" in line:
                        flags = parts[1].strip().split()
                        if not info["supports_avx"]:
                            info["supports_avx"] = "avx" in flags
                        if not info["supports_avx512"]:
                            info["supports_avx512"] = any("avx512" in flag for flag in flags)

        # Detect NUMA topology
        try:
            lscpu_path = shutil.which("lscpu")
            if lscpu_path:
                result = subprocess.run(  # nosec B603
                    [lscpu_path],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5.0,
                )
                if result.returncode == 0:
                    for line in result.stdout.split("\n"):
                        if "NUMA node(s):" in line:
                            info["numa_nodes"] = int(line.split(":")[1].strip())
                            break
        except (subprocess.SubprocessError, FileNotFoundError, ValueError) as exc:
            # ValueError: a non-integer "NUMA node(s):" value must not escape to
            # the outer handler, which would skip the optimization-flags block
            # below and leave Intel CPUs without MKL thread configuration.
            logger.debug("NUMA detection via lscpu failed: %s", exc)

        # Set optimization recommendations
        cpu_brand = info["cpu_brand"]
        optimization_flags = info["optimization_flags"]
        if not isinstance(cpu_brand, str):
            raise TypeError(f"Expected str for cpu_brand, got {type(cpu_brand).__name__}")
        if not isinstance(optimization_flags, list):
            raise TypeError(
                f"Expected list for optimization_flags, got {type(optimization_flags).__name__}"
            )
        if "Intel" in cpu_brand:
            optimization_flags.append("intel_mkl")
        elif "AMD" in cpu_brand:
            optimization_flags.append("amd_blis")

        if info["supports_avx512"]:
            optimization_flags.append("avx512")
        elif info["supports_avx"]:
            optimization_flags.append("avx2")

    except (OSError, UnicodeDecodeError, ValueError) as e:
        logger.warning(f"Could not detect full CPU information: {e}")

    return info


def configure_cpu_hpc(
    num_threads: int | None = None,
    enable_hyperthreading: bool = False,
    numa_policy: str = "auto",
    memory_optimization: str = "standard",
    enable_onednn: bool = False,
) -> dict[str, Any]:
    """Configure JAX and system for HPC CPU optimization.

    Optimizes thread allocation, memory usage, and computational efficiency
    for HPC environments with 36/128-core nodes.

    Parameters
    ----------
    num_threads : int, optional
        Number of threads to use. If None, auto-detects optimal count.
    enable_hyperthreading : bool, default False
        Whether to use hyperthreading. Usually disabled for HPC.
    numa_policy : str, default "auto"
        NUMA memory policy ("auto", "local", "interleave")
    memory_optimization : str, default "standard"
        Memory optimization level ("minimal", "standard", "aggressive")
    enable_onednn : bool, default False
        Enable Intel oneDNN optimizations for matrix operations.
        Only recommended for Intel CPUs with matrix-heavy workloads.
        XPCS analysis is element-wise dominated, so benefit is minimal.
        Set to True to benchmark potential improvements.

    Returns
    -------
    dict
        Configuration summary and performance hints
    """
    logger.info("Configuring CPU optimization for HPC environment")

    cpu_info = detect_cpu_info()

    # Determine optimal thread count
    concurrency = 1
    if num_threads is None:
        if enable_hyperthreading:
            num_threads = cpu_info["logical_cores"]
        else:
            num_threads = cpu_info["physical_cores"]
        # Never plan for more threads than the affinity mask allows (explicit counts are
        # left alone: the caller asked for them).
        num_threads = max(1, min(num_threads, cpu_info.get("available_cores", num_threads)))

        # For HPC environments, often better to leave some cores for system
        if num_threads >= 32:
            num_threads -= 4  # Reserve 4 cores for system
        elif num_threads >= 16:
            num_threads -= 2  # Reserve 2 cores for system

        # Split the remaining cores across concurrent fits. This function runs
        # once per fit *process*, and the production multistart pool
        # (memory.set_fit_concurrency_env) / pytest-xdist advertise their worker
        # count via env-vars — so without this, N workers each pin
        # OMP/MKL/OpenBLAS to the whole node (8 x 124 threads on a 128-core box).
        # Mirrors the concurrency division the memory budget and the XLA host
        # device count already apply. Reserve-then-divide: OS headroom is taken
        # once from the host total, then the rest is split N ways.
        #
        # Read the env vars directly instead of importing
        # xpcsjax.optimization.nlsq.memory: that import drags in JAX/NumPy
        # (and device.cpu is imported *by* that package, via core.py), which
        # would initialize BLAS threading before the env vars below are set —
        # defeating this function's whole purpose on a cold process.
        for _env_var in ("XPCSJAX_FIT_CONCURRENCY", "PYTEST_XDIST_WORKER_COUNT"):
            _raw = os.environ.get(_env_var)
            if _raw:
                try:
                    concurrency = max(1, int(_raw))
                    break
                except ValueError:
                    logger.debug("Ignoring non-integer %s=%r", _env_var, _raw)

        if concurrency > 1:
            num_threads = max(1, num_threads // concurrency)

    # Explicit counts are otherwise left alone, but 0/negative would be written verbatim
    # to OMP/MKL/OpenBLAS (0 means "library default"; negative is undefined).
    num_threads = max(1, int(num_threads))

    if concurrency > 1:
        logger.info(
            f"Using {num_threads} threads on {cpu_info['physical_cores']} physical cores "
            f"(divided across {concurrency} concurrent fits)",
        )
    else:
        logger.info(
            f"Using {num_threads} threads on {cpu_info['physical_cores']} physical cores",
        )

    # Configure environment variables for optimal performance
    env_vars = _set_cpu_environment_variables(
        num_threads,
        cpu_info,
        numa_policy,
        memory_optimization,
        concurrency=concurrency,
    )

    # Build configuration summary with proper typing
    config_summary: dict[str, Any] = dict(env_vars)

    # Configure JAX for CPU optimization
    if JAX_AVAILABLE:
        jax_config = _configure_jax_cpu(num_threads, cpu_info, enable_onednn)
        config_summary.update(jax_config)

    config_summary.update(
        {
            "cpu_info": cpu_info,
            "threads_configured": num_threads,
            "hyperthreading_enabled": enable_hyperthreading,
            "numa_policy": numa_policy,
            "memory_optimization": memory_optimization,
            "onednn_enabled": enable_onednn,
        },
    )

    logger.info(
        f"HPC CPU configuration completed: {num_threads} threads, "
        f"{cpu_info['numa_nodes']} NUMA nodes",
    )

    return config_summary


def _set_cpu_environment_variables(
    num_threads: int,
    cpu_info: dict[str, Any],
    numa_policy: str,
    memory_optimization: str,
    concurrency: int = 1,
) -> dict[str, str]:
    """Set environment variables for optimal CPU performance.

    Mutates ``os.environ`` in place (OpenMP, MKL, OpenBLAS thread counts,
    glibc malloc trim/mmap thresholds, and NUMA policy) and returns the
    subset of variables echoed into the configuration summary.

    Call this before any BLAS/OpenMP work happens in the process: libgomp, MKL,
    OpenBLAS and Accelerate latch their thread counts when their pool first
    initializes, so a later write is a silent no-op. There is no in-process
    signal for "already latched" (unlike JAX's backend registry), so the
    returned values report what was requested, not what the runtime honoured.

    Parameters
    ----------
    num_threads
        Thread count to pin across the OpenMP/MKL/BLAS knobs.
    cpu_info
        CPU description from :func:`detect_cpu_info`; ``optimization_flags``
        gates the Intel MKL block and ``numa_nodes`` gates the NUMA policy.
    numa_policy
        ``"local"`` or ``"interleave"`` sets ``NUMA_POLICY`` when more than one
        NUMA node is present; any other value leaves it unset.
    memory_optimization
        ``"aggressive"`` or ``"standard"`` selects the glibc malloc thresholds.
    concurrency
        Number of concurrent fit processes sharing the node. OpenMP binding
        (``OMP_PROC_BIND`` / ``OMP_PLACES``) is set only when this is 1: concurrent
        workers inherit the same affinity mask, so each would pin its threads to the
        same leading cores.

    Returns
    -------
    dict
        The thread-count environment variables that were set (a subset of the
        full mutation, used for the configuration summary).
    """
    env_vars = {}

    # OpenMP configuration
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    if concurrency <= 1:
        if "OMP_PROC_BIND" not in os.environ:
            os.environ["OMP_PROC_BIND"] = "true"
        if "OMP_PLACES" not in os.environ:
            os.environ["OMP_PLACES"] = "cores"
    env_vars["OMP_NUM_THREADS"] = str(num_threads)

    # Intel MKL configuration (if Intel CPU). detect_cpu_info() emits flags such
    # as "intel_mkl", so test for any flag containing "intel" rather than exact
    # membership of the bare string "intel" (which never matched, so MKL thread
    # vars were silently never set on Intel CPUs).
    if any("intel" in str(flag) for flag in cpu_info.get("optimization_flags", [])):
        os.environ["MKL_NUM_THREADS"] = str(num_threads)
        os.environ["MKL_DOMAIN_NUM_THREADS"] = f"MKL_BLAS={num_threads}"
        env_vars["MKL_NUM_THREADS"] = str(num_threads)

    # BLAS configuration
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_threads)
    env_vars["OPENBLAS_NUM_THREADS"] = str(num_threads)

    # Memory optimization. Clear the non-matching branch's vars so a later
    # call with a different value doesn't leave a stale threshold from an
    # earlier call in effect (e.g. "aggressive" then "standard"/"minimal").
    if memory_optimization == "aggressive":
        os.environ["MALLOC_TRIM_THRESHOLD_"] = "65536"
        os.environ["MALLOC_MMAP_THRESHOLD_"] = "65536"
    elif memory_optimization == "standard":
        os.environ["MALLOC_TRIM_THRESHOLD_"] = "131072"
        os.environ.pop("MALLOC_MMAP_THRESHOLD_", None)
    else:
        os.environ.pop("MALLOC_TRIM_THRESHOLD_", None)
        os.environ.pop("MALLOC_MMAP_THRESHOLD_", None)

    # NUMA policy. Same staleness concern as above.
    if numa_policy == "local" and cpu_info["numa_nodes"] > 1:
        os.environ["NUMA_POLICY"] = "local"
    elif numa_policy == "interleave" and cpu_info["numa_nodes"] > 1:
        os.environ["NUMA_POLICY"] = "interleave"
    else:
        os.environ.pop("NUMA_POLICY", None)

    return env_vars


def _configure_jax_cpu(
    num_threads: int,
    cpu_info: dict[str, Any],
    enable_onednn: bool = False,
) -> dict[str, Any]:
    """Configure JAX for optimal CPU performance.

    Parameters
    ----------
    num_threads : int
        Number of threads to use
    cpu_info : dict
        CPU information from detect_cpu_info()
    enable_onednn : bool, default False
        Enable Intel oneDNN optimizations (experimental for XPCS workloads)

    Returns
    -------
    dict
        JAX configuration summary
    """
    jax_config: dict[str, Any] = {}

    try:
        # Force CPU platform. xpcsjax is CPU-only; a GPU is not required.
        #
        # Decision record: docs/source/development/cpu_gpu_decision.rst.
        # Summary: the fit's wall time is COMPILE-dominated (~47% cold XLA
        # compile vs ~1.6% warm numeric loop on C044/1.55M pts), so by Amdahl
        # a GPU -- which only accelerates the warm loop -- buys ~2% at best,
        # and GPU compile is typically slower. float64's 1:64 ratio on consumer
        # GPUs (RTX 4090 ~1.3 TFLOPS) erases any compute edge; a clear win
        # needs datacenter GPUs (A100/H100, 1:2). NOTE: the NLSQ trust-region
        # solve is pure JAX (lax.while_loop under @jit, no C extension, no
        # per-iteration host<->device transfer), so enabling GPU is an
        # install + device-flag change, NOT an optimizer rewrite. The pin is a
        # workload decision, not an engineering barrier -- see the record.
        #
        # Like XLA_FLAGS (see H-1 below), JAX_PLATFORMS is read once at backend
        # init, so writing it afterwards is a silent no-op. The device pin that
        # does take effect at any time is the jax_default_device update below.
        backend_live = _jax_backend_initialized()
        if backend_live:
            # The write would be a no-op either way, but only WARN when the
            # live backend actually diverges from cpu -- xpcsjax's own
            # __init__.py already sets JAX_PLATFORMS=cpu before any JAX
            # import, so the common case here is a harmless redundant call,
            # not a misconfiguration. NOTE: default_backend() is a cached
            # read here, not a fresh probe -- it's only reached when
            # backend_live is True, i.e. a backend already exists. In the
            # rare case `_jax_backend_initialized()` fell back to its
            # imprecise `"jax" in sys.modules` check (no backend actually
            # live yet), this call *would* force real initialization -- but
            # jax.devices("cpu") below does that unconditionally anyway a
            # few lines later, so no new side effect is introduced overall.
            if jax.default_backend() != "cpu":
                logger.warning(
                    "JAX backend already initialized; JAX_PLATFORMS cannot take "
                    "effect (read once, at init). Skipping env mutation.",
                )
            jax_config["jax_platforms_applied"] = False
        else:
            os.environ["JAX_PLATFORMS"] = "cpu"
            jax_config["jax_platforms_applied"] = True
        jax_config["platform"] = "cpu"

        # x64 precision is expected to be enabled by nlsq import (when imported
        # before JAX) -- see xpcsjax/__init__.py and
        # https://nlsq.readthedocs.io/en/latest/guides/advanced_features.html.
        # Report the live JAX config rather than assuming the import order
        # held, so a violated ordering surfaces here instead of being masked.
        jax_config["x64_enabled"] = bool(jax.config.read("jax_enable_x64"))

        # Disable traceback filtering for better error debugging (NLSQ recommendation)
        jax.config.update("jax_traceback_filtering", "off")
        jax_config["traceback_filtering"] = "off"

        # Build XLA flags based on CPU capabilities and user preferences
        # NOTE: The constant_folding pass is disabled in xpcsjax/__init__.py
        # BEFORE JAX import to prevent slow_operation_alarm for large datasets.
        # Additional CPU-specific flags are set here.
        xla_flags = [
            "--xla_cpu_multi_thread_eigen=true",
        ]

        # No XLA fast-math on any CPU: it reorders float64 arithmetic, so AVX-512
        # hosts would no longer reproduce other machines. Callers may opt in
        # through XLA_FLAGS.

        # Add oneDNN optimization if requested (experimental for XPCS)
        if enable_onednn:
            # Only enable on Intel CPUs where it's likely to help
            if "Intel" in cpu_info.get("cpu_brand", ""):
                xla_flags.append("--xla_cpu_use_onednn=true")
                jax_config["onednn"] = "enabled"
                logger.info(
                    "Intel oneDNN enabled (experimental for XPCS workloads). "
                    "Benchmark to verify performance improvements."
                )
            else:
                logger.warning("oneDNN requested but CPU is not Intel. Skipping oneDNN.")
                jax_config["onednn"] = "skipped_non_intel"
        else:
            jax_config["onednn"] = "disabled"

        # Merge CPU-specific XLA flags into existing flags (preserving
        # device_count and other flags set by xpcsjax/__init__.py).
        # CRITICAL: Do NOT overwrite — __init__.py sets
        # --xla_force_host_platform_device_count and
        # --xla_disable_hlo_passes which must be preserved.
        # H-1: XLA parses XLA_FLAGS once at backend init. If the backend is
        # already live (an earlier JAX call in the process, e.g.
        # jax.devices() or a jitted computation -- a bare `import jax` does
        # NOT initialize a backend by itself, and xpcsjax/__init__.py itself
        # does NOT import jax, it only pre-sets env vars for whenever JAX
        # does get imported), writing the env var here is silently ignored. Warn and
        # skip rather than write stale flags and imply success. Unlike the
        # JAX_PLATFORMS check above, the CPU-specific oneDNN flag is NOT
        # pre-set by __init__.py, so this warning
        # reflects a real loss of optimization, not just redundant work.
        existing_flags = os.environ.get("XLA_FLAGS", "")
        if backend_live:
            # Only warn about flags that genuinely aren't already in effect.
            # xpcsjax/__init__.py pre-sets the always-applicable CPU flags
            # (e.g. xla_cpu_multi_thread_eigen) before the first JAX import,
            # so a redundant call here -- backend already live, but the
            # requested flags already match -- is harmless, not a lost
            # optimization. Only the CPU-model-dependent oneDNN flag, which
            # can't be known until this runtime probe runs, can actually
            # still be missing at this point.
            #
            # Exact-token match (not a flag-name substring check): a flag
            # NAME present with a DIFFERENT value already latched (e.g. a
            # user's XLA_FLAGS carrying "...=false" while this call wants
            # "...=true") is a real, still-worth-warning-about
            # misconfiguration, not a redundant no-op -- a substring check
            # on the name alone would misreport it as already applied.
            existing_tokens = existing_flags.split()
            missing_flags = [f for f in xla_flags if f not in existing_tokens]
            if missing_flags:
                logger.warning(
                    "JAX backend already initialized; CPU XLA flags %s cannot take "
                    "effect (XLA_FLAGS is read once, at init). Set them before "
                    "importing xpcsjax/JAX. Skipping env mutation.",
                    missing_flags,
                )
                jax_config["xla_flags_applied"] = False
            else:
                jax_config["xla_flags_applied"] = True
        else:
            # Token-based merge (not a substring check on the whole string):
            # a substring match can both false-positive on an unrelated
            # longer flag name and fail to notice a same-named flag already
            # present with a conflicting value. Drop any existing token that
            # shares this flag's name, then re-append the wanted one, so a
            # stale conflicting value is overwritten rather than left stale.
            existing_tokens = existing_flags.split()
            for flag in xla_flags:
                flag_name = flag.split("=")[0]
                existing_tokens = [t for t in existing_tokens if t.split("=")[0] != flag_name]
                existing_tokens.append(flag)
            os.environ["XLA_FLAGS"] = " ".join(existing_tokens).strip()
            jax_config["xla_flags_applied"] = True

        # Memory optimization
        jax.config.update("jax_default_device", jax.devices("cpu")[0])

        logger.info("JAX CPU configuration completed successfully")

    except (OSError, ValueError, RuntimeError, AttributeError) as e:
        logger.warning(f"JAX CPU configuration failed: {e}")
        jax_config["error"] = str(e)

    return jax_config


def configure_cpu_threading(num_threads: int | None = None) -> dict[str, Any]:
    """Configure CPU threading for NLSQ optimization.

    Performance Optimization (Spec 001 - FR-005, T024): Simplified threading
    configuration for NLSQ initialization. Calls configure_cpu_hpc() with
    sensible defaults for optimization workloads.

    Parameters
    ----------
    num_threads : int, optional
        Number of threads to use. If None, auto-detects optimal count
        based on physical cores.

    Returns
    -------
    dict
        Configuration summary including thread count and XLA settings.
    """
    return configure_cpu_hpc(
        num_threads=num_threads,
        enable_hyperthreading=False,  # Physical cores only for HPC
        numa_policy="auto",
        memory_optimization="standard",
        enable_onednn=False,  # Disabled by default for XPCS workloads
    )
