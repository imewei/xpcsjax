# xpcsjax Package Makefile
# ========================
# Unified JAX-native XPCS NLSQ fitting (homodyne + heterodyne)

.PHONY: help install dev dev-install env-info deps-check version info \
        test test-smoke test-ci test-ci-full test-coverage test-coverage-parallel \
        test-parallel test-all-parallel test-heavy-serial \
        test-core test-optimization test-heterodyne test-characterization test-property \
        test-viz test-nlsq test-quick test-full-local \
        format lint type-check check quality quick pre-commit install-hooks completion \
        security perf-baseline perf-compare \
        benchmark profile-nlsq \
        docs docs-clean \
        clean clean-all clean-pyc clean-build clean-test clean-cache clean-venv \
        build release package ci ci-full watch stats verify-nlsq \
        verify verify-fast

# Configuration
PYTHON := python
PYTEST := pytest
RUFF := ruff
PACKAGE_NAME := xpcsjax
SRC_DIR := xpcsjax
TEST_DIR := tests

# HEAVY_NODES: individually-deselected slow/flaky nodes that share a file with
# cheap tests (so the whole file can't be wholesale-ignored). They are dropped
# from every parallel pass and run SERIALLY via `make test-heavy-serial`.
#
# The real-data live-fit oracles (C020 / Simon / C044, upstream-homodyne A/B and
# characterization) were REMOVED, so HEAVY_FILES / ENV_GATED_FILES are now empty.
# The per-fit memory budget is also concurrency-aware (get_adaptive_memory_threshold
# divides `available * fraction` by PYTEST_XDIST_WORKER_COUNT / XPCSJAX_FIT_CONCURRENCY),
# so a heavy synthetic fit landing on a busy xdist worker self-limits to streaming.
HEAVY_NODES := \
  tests/optimization/test_heterodyne_joint_escapes.py::test_individual_cmaes_escape_returns_scaling_first \
  tests/gui/test_worker_handle.py::test_handle_synthesizes_died_on_abnormal_exit \
  tests/optimization/test_fixed_parameters_integration.py::test_fixed_parameter_survives_stratified_ls_fit \
  tests/optimization/test_multistart_stalled_worker.py::test_stalled_workers_are_terminated_on_timeout \
  tests/optimization/test_unified_loss_reference.py::test_reference_matrix \
  tests/optimization/test_unified_loss_reference.py::test_noise_only_soft_l1_stays_within_noise_of_linear \
  tests/optimization/test_unified_loss_matrix.py::test_route_loss_matrix \
  tests/optimization/test_unified_loss_stage2.py::test_real_laminar_layer2_reaches_the_direct_minimum_of_its_objective \
  tests/optimization/test_unified_loss_stage2.py::test_real_two_component_layer2_reaches_the_direct_minimum_of_its_objective \
  tests/optimization/test_unified_loss_matrix.py::test_noise_only_streaming_layer2_stays_within_noise_of_linear
HEAVY_FILES :=
ENV_GATED_FILES :=
#
PARALLEL_DESELECT := \
  $(foreach n,$(HEAVY_NODES),--deselect "$(n)") \
  $(foreach f,$(HEAVY_FILES) $(ENV_GATED_FILES),--ignore=$(f))
DOCS_DIR := docs
VENV := .venv

# Platform detection
UNAME_S := $(shell uname -s 2>/dev/null || echo "Windows")
ifeq ($(UNAME_S),Linux)
    PLATFORM := linux
else ifeq ($(UNAME_S),Darwin)
    PLATFORM := macos
else
    PLATFORM := windows
endif

# Package manager detection (prioritize uv > conda/mamba > pip)
# xpcsjax standardizes on uv (see CLAUDE.md); fallbacks kept for portability.
UV_AVAILABLE := $(shell command -v uv 2>/dev/null)
CONDA_PREFIX := $(shell echo $$CONDA_PREFIX)
MAMBA_AVAILABLE := $(shell command -v mamba 2>/dev/null)

ifdef UV_AVAILABLE
    PKG_MANAGER := uv
    PIP := uv pip
    UNINSTALL_CMD := uv pip uninstall -y
    INSTALL_CMD := uv pip install
    RUN_CMD := uv run
else ifdef CONDA_PREFIX
    ifdef MAMBA_AVAILABLE
        PKG_MANAGER := mamba (using pip for JAX)
    else
        PKG_MANAGER := conda (using pip for JAX)
    endif
    PIP := pip
    UNINSTALL_CMD := pip uninstall -y
    INSTALL_CMD := pip install
    RUN_CMD :=
else
    PKG_MANAGER := pip
    PIP := pip
    UNINSTALL_CMD := pip uninstall -y
    INSTALL_CMD := pip install
    RUN_CMD :=
endif

# Colors for output
BOLD := \033[1m
RESET := \033[0m
BLUE := \033[34m
GREEN := \033[32m
YELLOW := \033[33m
RED := \033[31m
CYAN := \033[36m

# Default target
.DEFAULT_GOAL := help

# ===================
# Help target
# ===================
help:
	@echo "$(BOLD)$(BLUE)xpcsjax Package - Development Commands$(RESET)"
	@echo ""
	@echo "$(BOLD)Usage:$(RESET) make $(CYAN)<target>$(RESET)"
	@echo ""
	@echo "$(BOLD)$(GREEN)ENVIRONMENT$(RESET)"
	@echo "  $(CYAN)env-info$(RESET)         Show detailed environment information"
	@echo "  $(CYAN)info$(RESET)             Show project and environment info"
	@echo "  $(CYAN)version$(RESET)          Show package version"
	@echo "  $(CYAN)deps-check$(RESET)       Check core dependencies status"
	@echo ""
	@echo "$(BOLD)$(GREEN)INSTALLATION$(RESET)"
	@echo "  $(CYAN)install$(RESET)          Install package in editable mode (CPU-only)"
	@echo "  $(CYAN)dev$(RESET)              Install with development dependencies"
	@echo "  $(CYAN)dev-install$(RESET)      Install dev deps + pre-commit hooks"
	@echo ""
	@echo "$(BOLD)$(GREEN)TESTING$(RESET)"
	@echo "  $(CYAN)test$(RESET)                   Run all tests"
	@echo "  $(CYAN)test-smoke$(RESET)             Run smoke tests (critical tests, fast)"
	@echo "  $(CYAN)test-ci$(RESET)                Run CI test suite (matches GitHub Actions)"
	@echo "  $(CYAN)test-ci-full$(RESET)           Run full CI suite with coverage"
	@echo "  $(CYAN)test-parallel$(RESET)          Run tests in parallel (2-4x faster)"
	@echo "  $(CYAN)test-all-parallel$(RESET)      Run full test suite in parallel"
	@echo "  $(CYAN)test-heavy-serial$(RESET)      Run the HEAVY_NODES (slow/flaky synthetic fits) serially, no xdist"
	@echo "  $(CYAN)test-coverage$(RESET)          Run tests with coverage report"
	@echo "  $(CYAN)test-coverage-parallel$(RESET) Run coverage with parallel execution"
	@echo "  $(CYAN)test-core$(RESET)              Run core/model tests only"
	@echo "  $(CYAN)test-optimization$(RESET)      Run optimization (NLSQ) tests only"
	@echo "  $(CYAN)test-heterodyne$(RESET)        Run heterodyne tests only"
	@echo "  $(CYAN)test-characterization$(RESET)  Run characterization (heterodyne residual-parity) tests"
	@echo "  $(CYAN)test-property$(RESET)          Run property-based tests (Hypothesis)"
	@echo "  $(CYAN)test-viz$(RESET)               Run viz tests with pytest-mpl snapshot comparison"
	@echo "  $(CYAN)test-nlsq$(RESET)              Alias for test-optimization"
	@echo "  $(CYAN)test-quick$(RESET)             Quick tests with minimal output"
	@echo "  $(CYAN)test-full-local$(RESET)        Full suite + forced synthetic parity gates (CPU-microarch goldens)"
	@echo ""
	@echo "$(BOLD)$(GREEN)CODE QUALITY$(RESET)"
	@echo "  $(CYAN)format$(RESET)           Format code with ruff"
	@echo "  $(CYAN)lint$(RESET)             Run linting checks (ruff)"
	@echo "  $(CYAN)type-check$(RESET)       Run type checking (mypy)"
	@echo "  $(CYAN)check$(RESET)            Run all checks (format + lint + type)"
	@echo "  $(CYAN)quality$(RESET)          Run all quality checks"
	@echo "  $(CYAN)quick$(RESET)            Fast iteration: format + smoke tests"
	@echo "  $(CYAN)pre-commit$(RESET)       Run pre-commit hooks"
	@echo ""
	@echo "$(BOLD)$(GREEN)PRE-PUSH VERIFICATION$(RESET)"
	@echo "  $(CYAN)verify$(RESET)           Full local CI verification (lint + type-check + smoke tests)"
	@echo "  $(CYAN)verify-fast$(RESET)      Quick verification (lint + type-check only, no tests)"
	@echo ""
	@echo "$(BOLD)$(GREEN)PERFORMANCE$(RESET)"
	@echo "  $(CYAN)benchmark$(RESET)        Run tests/benchmarks once (no baseline save/compare)"
	@echo "  $(CYAN)perf-baseline$(RESET)    Pin wall-clock baseline in .benchmarks/"
	@echo "  $(CYAN)perf-compare$(RESET)     Fail on >25% mean regression vs baseline"
	@echo "  $(CYAN)profile-nlsq$(RESET)     Check fit_nlsq imports, ready for profiling"
	@echo ""
	@echo "$(BOLD)$(GREEN)BUILD & RELEASE$(RESET)"
	@echo "  $(CYAN)build$(RESET)            Build distribution packages"
	@echo "  $(CYAN)release$(RESET)          Prepare for release (test + quality + build)"
	@echo ""
	@echo "$(BOLD)$(GREEN)DOCUMENTATION$(RESET)"
	@echo "  $(CYAN)docs$(RESET)             Build Sphinx HTML docs (strict; -W treats warnings as errors)"
	@echo "  $(CYAN)docs-clean$(RESET)       Remove generated HTML output (docs/_build/)"
	@echo ""
	@echo "$(BOLD)$(GREEN)CLEANUP$(RESET)"
	@echo "  $(CYAN)clean$(RESET)            Remove build artifacts and caches (preserves venv, .claude)"
	@echo "  $(CYAN)clean-all$(RESET)        Deep clean of all caches (preserves venv, .claude)"
	@echo "  $(CYAN)clean-venv$(RESET)       Remove virtual environment (use with caution)"
	@echo ""
	@echo "$(BOLD)Environment Detection:$(RESET)"
	@echo "  Platform: $(PLATFORM)"
	@echo "  Package manager: $(PKG_MANAGER)"
	@echo ""

# ===================
# Installation targets
# ===================
install:
	@echo "$(BOLD)$(BLUE)Installing $(PACKAGE_NAME) in editable mode (CPU-only)...$(RESET)"
	@$(INSTALL_CMD) -e .
	@echo "$(BOLD)$(GREEN)✓ Package installed!$(RESET)"

dev:
	@echo "$(BOLD)$(BLUE)Installing development dependencies...$(RESET)"
	@$(INSTALL_CMD) -e ".[dev]"
	@echo "$(BOLD)$(GREEN)✓ Dev dependencies installed!$(RESET)"
	@echo "  Platform: $(PLATFORM)"
	@echo "  Python: $(shell $(PYTHON) --version 2>&1)"
	@echo "  JAX: $(shell $(PYTHON) -c 'import jax; print(jax.__version__)' 2>/dev/null || echo 'not installed')"

dev-install: dev install-hooks
	@echo "$(BOLD)$(GREEN)✓ Development environment ready!$(RESET)"

# ===================
# Environment info targets
# ===================
env-info:
	@echo "$(BOLD)$(BLUE)xpcsjax Environment Information$(RESET)"
	@echo "================================"
	@echo ""
	@echo "$(BOLD)Platform Detection:$(RESET)"
	@echo "  OS: $(UNAME_S)"
	@echo "  Platform: $(PLATFORM)"
	@echo ""
	@echo "$(BOLD)Python Environment:$(RESET)"
	@echo "  Python: $(shell $(PYTHON) --version 2>&1 || echo 'not found')"
	@echo "  Python path: $(shell which $(PYTHON) 2>/dev/null || echo 'not found')"
	@echo ""
	@echo "$(BOLD)Package Manager Detection:$(RESET)"
	@echo "  Active manager: $(PKG_MANAGER)"
ifdef UV_AVAILABLE
	@echo "  ✓ uv detected: $(UV_AVAILABLE)"
	@echo "    Install command: $(INSTALL_CMD)"
else
	@echo "  ✗ uv not found"
endif
ifdef CONDA_PREFIX
	@echo "  ✓ Conda environment detected"
	@echo "    CONDA_PREFIX: $(CONDA_PREFIX)"
ifdef MAMBA_AVAILABLE
	@echo "    Mamba available: $(MAMBA_AVAILABLE)"
endif
else
	@echo "  ✗ Not in conda environment"
endif
	@echo ""
	@echo "$(BOLD)Core Dependencies:$(RESET)"
	@echo "  JAX:       $(shell $(PYTHON) -c 'import jax; print(jax.__version__)' 2>/dev/null || echo 'not installed')"
	@echo "  NLSQ:      $(shell $(PYTHON) -c 'import nlsq; print(nlsq.__version__)' 2>/dev/null || echo 'not installed')"
	@echo "  evosax:    $(shell $(PYTHON) -c 'import importlib.metadata as m; print(m.version("evosax"))' 2>/dev/null || echo 'not installed')"
	@echo "  jaxopt:    $(shell $(PYTHON) -c 'import importlib.metadata as m; print(m.version("jaxopt"))' 2>/dev/null || echo 'not installed')"
	@echo "  NumPy:     $(shell $(PYTHON) -c 'import numpy; print(numpy.__version__)' 2>/dev/null || echo 'not installed')"
	@echo ""

deps-check:
	@echo "$(BOLD)$(BLUE)Checking xpcsjax core dependencies...$(RESET)"
	@$(PYTHON) -c "import importlib.util as u; \
		mods = ['jax', 'jaxlib', 'jaxopt', 'nlsq', 'evosax', \
		        'numpy', 'scipy', 'h5py', 'yaml', 'filelock', 'psutil', 'tqdm', \
		        'matplotlib', 'PIL', 'datashader', 'xarray', 'colorcet', \
		        'PySide6', 'pyqtgraph', 'packaging']; \
		print('Core deps:'); \
		[print(f'  {m:12s} = ' + ('OK' if u.find_spec(m) else 'MISSING')) for m in mods]; \
		missing = [m for m in mods if not u.find_spec(m)]; \
		raise SystemExit(f'Missing dependencies: {missing}' if missing else 0)"

info:
	@echo "$(BOLD)$(BLUE)Project Information$(RESET)"
	@echo "===================="
	@echo "Project: $(PACKAGE_NAME)"
	@echo "Python: $(shell $(PYTHON) --version 2>&1)"
	@echo "Platform: $(PLATFORM)"
	@echo "Package manager: $(PKG_MANAGER)"
	@echo ""
	@echo "$(BOLD)$(BLUE)Directory Structure$(RESET)"
	@echo "===================="
	@echo "Source: $(SRC_DIR)/"
	@echo "Tests:  $(TEST_DIR)/"
	@echo "Docs:   $(DOCS_DIR)/"
	@echo ""
	@echo "$(BOLD)$(BLUE)JAX Configuration$(RESET)"
	@echo "=================="
	@$(PYTHON) -c "import jax; print('JAX version:', jax.__version__); print('Default backend:', jax.default_backend())" 2>/dev/null || echo "JAX not installed"

version:
	@$(PYTHON) -c "import $(PACKAGE_NAME); print($(PACKAGE_NAME).__version__)" 2>/dev/null || \
		echo "$(BOLD)$(RED)Error: Package not installed. Run 'make install' first.$(RESET)"

# ===================
# Testing targets
# ===================
test:
	@echo "$(BOLD)$(BLUE)Running all tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) -v --tb=short

test-smoke:
	@echo "$(BOLD)$(BLUE)Running smoke tests (critical tests, fast)...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) -n auto -v --tb=short -x -q $(PARALLEL_DESELECT)
	@echo "$(BOLD)$(GREEN)✓ Smoke tests passed!$(RESET)"

test-parallel:
	@echo "$(BOLD)$(BLUE)Running tests in parallel (2-4x speedup)...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) -n auto -v --tb=short $(PARALLEL_DESELECT)

test-all-parallel:
	@echo "$(BOLD)$(BLUE)Running full test suite in parallel...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) -n auto -v --tb=short $(PARALLEL_DESELECT)
	@$(MAKE) test-heavy-serial
	@echo "$(BOLD)$(GREEN)✓ Full test suite passed!$(RESET)"

# The HEAVY_NODES (slow/flaky SYNTHETIC nodes deselected from the parallel pass)
# run SERIALLY here (never under xdist) so they never overlap a parallel run.
# HEAVY_FILES is empty (the real-data oracles were removed) but is kept in the
# invocation as a no-op seam for any future heavy file.
test-heavy-serial:
	@echo "$(BOLD)$(BLUE)Running heavy (slow/flaky) nodes SERIALLY (no xdist)...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(HEAVY_NODES) $(HEAVY_FILES) -p no:xdist -v --tb=short -rs

test-ci:
	@echo "$(BOLD)$(BLUE)Running CI test suite (matches GitHub Actions)...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) -n auto -v --tb=short $(PARALLEL_DESELECT)
	@echo "$(BOLD)$(GREEN)✓ CI test suite passed!$(RESET)"

test-ci-full:
	@echo "$(BOLD)$(BLUE)Running full CI test suite with coverage...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) -n auto -v --cov=$(PACKAGE_NAME) --cov-report=html --cov-report=term $(PARALLEL_DESELECT)
	@echo "$(BOLD)$(GREEN)✓ Full CI test suite passed!$(RESET)"

test-coverage:
	@echo "$(BOLD)$(BLUE)Running tests with coverage report...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) --cov=$(PACKAGE_NAME) --cov-report=term-missing --cov-report=html --cov-report=xml
	@echo "$(BOLD)$(GREEN)✓ Coverage report generated!$(RESET)"
	@echo "View HTML report: open htmlcov/index.html"

test-coverage-parallel:
	@echo "$(BOLD)$(BLUE)Running tests with coverage in parallel...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) -n auto --cov=$(PACKAGE_NAME) --cov-report=term-missing --cov-report=html --cov-report=xml $(PARALLEL_DESELECT)
	@echo "$(BOLD)$(GREEN)✓ Coverage report generated!$(RESET)"
	@echo "View HTML report: open htmlcov/index.html"

test-core:
	@echo "$(BOLD)$(BLUE)Running core/model tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR)/core -v --tb=short

test-optimization:
	@echo "$(BOLD)$(BLUE)Running optimization (NLSQ) tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR)/optimization -v --tb=short

test-heterodyne:
	@echo "$(BOLD)$(BLUE)Running heterodyne tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR)/heterodyne -v --tb=short

test-characterization:
	@echo "$(BOLD)$(BLUE)Running characterization tests (heterodyne residual parity)...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR)/characterization -v --tb=short

test-property:
	@echo "$(BOLD)$(BLUE)Running property-based tests (Hypothesis)...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR)/property -v --tb=short

test-viz:
	@echo "$(BOLD)$(BLUE)Running viz module tests (pytest-mpl snapshot comparison)...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR)/viz -v --mpl

test-nlsq: test-optimization

test-quick:
	@echo "$(BOLD)$(BLUE)Running quick tests...$(RESET)"
	$(RUN_CMD) $(PYTEST) $(TEST_DIR) -v -x --tb=no -q

# FULL run that also forces the CPU-microarch-gated SYNTHETIC parity tests the
# default suite skips on CI (engine-route strict-numeric parity + the end-to-end
# golden value compare in test_homodyne_engine_preservation). These need no
# datasets and no upstream homodyne; they self-skip on CI unless forced because
# their golden values are recorded on a specific CPU. `-rs` reports anything that
# still skips so zero-skip is verifiable. (The real-data live oracles that used
# to need XPCSJAX_RUN_AB_PARITY / XPCSJAX_DATA_ROOT were removed.)
test-full-local:
	@echo "$(BOLD)$(BLUE)Running FULL suite + forced synthetic parity gates...$(RESET)"
	@XPCSJAX_RUN_CHARACTERIZATION=1 XPCSJAX_RUN_ENGINE_PARITY=1 \
		$(RUN_CMD) $(PYTEST) $(TEST_DIR) -rs --tb=short
	@echo "$(BOLD)$(GREEN)✓ Full suite complete$(RESET)"

# ===================
# Code quality targets
# ===================
format:
	@echo "$(BOLD)$(BLUE)Formatting code with ruff...$(RESET)"
	$(RUN_CMD) $(RUFF) format $(SRC_DIR) $(TEST_DIR)
	$(RUN_CMD) $(RUFF) check --fix $(SRC_DIR) $(TEST_DIR)
	@echo "$(BOLD)$(GREEN)✓ Code formatted!$(RESET)"

lint:
	@echo "$(BOLD)$(BLUE)Running linting checks...$(RESET)"
	$(RUN_CMD) $(RUFF) check .
	@echo "$(BOLD)$(GREEN)✓ No linting errors!$(RESET)"

type-check:
	@echo "$(BOLD)$(BLUE)Running type checks...$(RESET)"
	$(RUN_CMD) mypy $(SRC_DIR) --show-error-codes
	@echo "$(BOLD)$(GREEN)✓ Type checking passed!$(RESET)"

check: format lint type-check
	@echo "$(BOLD)$(GREEN)✓ All checks passed!$(RESET)"

quality: format lint type-check
	@echo "$(BOLD)$(GREEN)✓ All quality checks passed!$(RESET)"

quick: format test-smoke
	@echo "$(BOLD)$(GREEN)✓ Quick iteration complete!$(RESET)"

# bandit policy lives in [tool.bandit] of pyproject.toml — running with -c
# picks up the project's B101/B110/B403/B404/B603 skip list. Without -c, every
# type-narrowing assert in the hot paths trips B101.
security:
	@echo "$(BOLD)$(BLUE)Running SAST (bandit) + dependency CVE scan (pip-audit)...$(RESET)"
	@$(RUN_CMD) bandit -c pyproject.toml -r $(SRC_DIR) -q
	@uv export --format requirements-txt --no-hashes --extra dev -o requirements-audit.txt 2>/dev/null
	@$(RUN_CMD) pip-audit --requirement requirements-audit.txt --desc --skip-editable
	@echo "$(BOLD)$(GREEN)✓ Security scan clean!$(RESET)"

# Perf-regression suite (tests/benchmarks). It is NOT gated: the default suite
# runs it too, as ordinary tests (pytest-benchmark disables itself under xdist).
# These targets run it alone with a timeout and save/compare a baseline JSON in
# .benchmarks/.
#   make perf-baseline      → pin current wall-clocks as the baseline
#   make perf-compare       → run and fail on >25% mean regression
perf-baseline:
	@echo "$(BOLD)$(BLUE)Running performance regression suite (baseline)...$(RESET)"
	@$(RUN_CMD) $(PYTEST) tests/benchmarks/ \
		--benchmark-save=baseline --timeout=300 -v
	@echo "$(BOLD)$(GREEN)✓ Baseline pinned in .benchmarks/$(RESET)"

perf-compare:
	@echo "$(BOLD)$(BLUE)Running performance regression suite (compare to baseline)...$(RESET)"
	@$(RUN_CMD) $(PYTEST) tests/benchmarks/ \
		--benchmark-compare=baseline --benchmark-compare-fail=mean:25% \
		--timeout=300 -v
	@echo "$(BOLD)$(GREEN)✓ Within 25% of baseline$(RESET)"

pre-commit:
	@echo "$(BOLD)$(BLUE)Running pre-commit hooks...$(RESET)"
	$(RUN_CMD) pre-commit run --all-files

install-hooks:
	@echo "$(BOLD)$(BLUE)Installing pre-commit hooks...$(RESET)"
	$(RUN_CMD) pre-commit install
	@echo "$(BOLD)$(GREEN)✓ Hooks installed!$(RESET)"

completion:  ## Regenerate the shell completion script from the CLI parsers
	$(RUN_CMD) $(PYTHON) -m xpcsjax.runtime.shell.generate_completion

# ===================
# Pre-push verification
# ===================
verify:
	@echo "$(BOLD)$(BLUE)======================================$(RESET)"
	@echo "$(BOLD)$(BLUE)  FULL LOCAL CI VERIFICATION$(RESET)"
	@echo "$(BOLD)$(BLUE)======================================$(RESET)"
	@echo ""
	@echo "$(BOLD)Step 1/3: Linting$(RESET)"
	@$(RUN_CMD) $(RUFF) check . || (echo "$(RED)Lint check failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)Step 2/3: Type checking (advisory)$(RESET)"
	@$(RUN_CMD) mypy $(SRC_DIR) --no-error-summary 2>&1 | tail -1 || true
	@echo "$(YELLOW)Note: Type checking is advisory. See 'make type-check' for full report.$(RESET)"
	@echo ""
	@echo "$(BOLD)Step 3/3: Smoke tests$(RESET)"
	@$(RUN_CMD) $(PYTEST) $(TEST_DIR) -n auto -v --tb=short -x -q $(PARALLEL_DESELECT) || (echo "$(RED)Smoke tests failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)$(GREEN)======================================$(RESET)"
	@echo "$(BOLD)$(GREEN)  ALL CHECKS PASSED - SAFE TO PUSH$(RESET)"
	@echo "$(BOLD)$(GREEN)======================================$(RESET)"

verify-fast:
	@echo "$(BOLD)$(BLUE)======================================$(RESET)"
	@echo "$(BOLD)$(BLUE)  QUICK LOCAL CI VERIFICATION$(RESET)"
	@echo "$(BOLD)$(BLUE)======================================$(RESET)"
	@echo ""
	@echo "$(BOLD)Step 1/2: Linting$(RESET)"
	@$(RUN_CMD) $(RUFF) check . || (echo "$(RED)Lint check failed!$(RESET)" && exit 1)
	@echo ""
	@echo "$(BOLD)Step 2/2: Type checking (advisory)$(RESET)"
	@$(RUN_CMD) mypy $(SRC_DIR) --no-error-summary 2>&1 | tail -1 || true
	@echo "$(YELLOW)Note: Type checking is advisory. See 'make type-check' for full report.$(RESET)"
	@echo ""
	@echo "$(BOLD)$(GREEN)======================================$(RESET)"
	@echo "$(BOLD)$(GREEN)  QUICK CHECKS PASSED$(RESET)"
	@echo "$(BOLD)$(GREEN)======================================$(RESET)"

# ===================
# Performance targets
# ===================
# No `performance` marker exists; select the suite by path.
benchmark:
	@echo "$(BOLD)$(BLUE)Running performance benchmarks...$(RESET)"
	@$(RUN_CMD) $(PYTEST) tests/benchmarks/ --timeout=300 -v --tb=short

profile-nlsq:
	@echo "$(BOLD)$(BLUE)Profiling NLSQ optimization...$(RESET)"
	$(RUN_CMD) $(PYTHON) -c "from xpcsjax.optimization import fit_nlsq; print('✓ fit_nlsq importable, ready for profiling')"

# ===================
# Documentation targets
# ===================
# `make docs` runs Sphinx with -W so warnings (dangling autodoc refs,
# broken cross-references, malformed RST) fail the build. This is the
# canonical local equivalent of the docs-gate in CI.
docs: docs-clean
	@echo "$(BOLD)$(BLUE)Building Sphinx HTML docs (strict; -W)...$(RESET)"
	$(RUN_CMD) sphinx-build -W --keep-going $(DOCS_DIR)/source $(DOCS_DIR)/_build/html
	@echo "$(BOLD)$(GREEN)✓ Docs built (zero warnings) in $(DOCS_DIR)/_build/html/$(RESET)"

docs-clean:
	@echo "$(BOLD)$(BLUE)Removing generated docs output...$(RESET)"
	@rm -rf $(DOCS_DIR)/_build
	@echo "$(BOLD)$(GREEN)✓ docs/_build cleaned.$(RESET)"

# ===================
# Cleanup targets
# ===================
clean-build:
	@echo "$(BOLD)$(BLUE)Removing build artifacts...$(RESET)"
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .benchmarks/
	find . -type d -name "*.egg-info" \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg" \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true

clean-pyc:
	@echo "$(BOLD)$(BLUE)Removing Python file artifacts...$(RESET)"
	find . -type d -name __pycache__ \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true
	find . -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*~" \) \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-delete 2>/dev/null || true

clean-test:
	@echo "$(BOLD)$(BLUE)Removing test and coverage artifacts...$(RESET)"
	find . -type d -name .pytest_cache \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .nlsq_cache \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .hypothesis \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true
	rm -rf .coverage coverage.xml .coverage.* test-results.xml
	rm -rf xpcsjax_results/ .xpcsjax_cache/ tmp/ .ultra-think/
	rm -f .research-log.jsonl.tmp .research-log.jsonl pyrightconfig.json

clean-cache:
	@echo "$(BOLD)$(BLUE)Removing additional caches...$(RESET)"
	find . -type d -name '.cache' \
		-not -path "./.venv/*" \
		-not -path "./venv/*" \
		-not -path "./.claude/*" \
		-not -path "./.codex/*" \
		-not -path "./.gemini/*" \
		-not -path "./.agent/*" \
		-exec rm -rf {} + 2>/dev/null || true

clean: clean-build clean-pyc clean-test
	@echo "$(BOLD)$(GREEN)✓ Cleaned!$(RESET)"
	@echo "$(BOLD)Protected directories preserved:$(RESET) .venv/, venv/, .claude/, .codex/, .gemini/, .agent/"

clean-all: clean clean-cache
	@echo "$(BOLD)$(BLUE)Performing deep clean...$(RESET)"
	rm -rf data/test_* .tox/ .nox/ .eggs/
	@echo "$(BOLD)$(GREEN)✓ Deep clean complete!$(RESET)"
	@echo "$(BOLD)Protected directories preserved:$(RESET) .venv/, venv/, .claude/, .codex/, .gemini/, .agent/"

clean-venv:
	@echo "$(BOLD)$(YELLOW)WARNING: This will remove the virtual environment!$(RESET)"
	@echo "$(BOLD)You will need to recreate it manually (e.g. 'uv sync').$(RESET)"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		echo "$(BOLD)$(BLUE)Removing virtual environment...$(RESET)"; \
		rm -rf $(VENV) venv; \
		echo "$(BOLD)$(GREEN)✓ Virtual environment removed!$(RESET)"; \
	else \
		echo "Cancelled."; \
	fi

# ===================
# Build and release targets
# ===================
build: clean
	@echo "$(BOLD)$(BLUE)Building distribution packages...$(RESET)"
	$(RUN_CMD) $(PYTHON) -m build
	@echo "$(BOLD)$(GREEN)✓ Build complete!$(RESET)"
	@echo "Distributions in dist/"

release: test quality build
	@echo "$(BOLD)$(BLUE)Checking package...$(RESET)"
	$(RUN_CMD) $(PYTHON) -m twine check dist/* 2>/dev/null || echo "Run 'make dev' (installs twine) for package validation"
	@echo "$(BOLD)$(GREEN)✓ Package ready for release!$(RESET)"

package:  ## Build the GUI app bundle (PyInstaller; per-OS, maintainer/CI)
	$(RUN_CMD) pyinstaller packaging/xpcsjax-gui.spec --noconfirm

# ===================
# Example/Demo targets
# ===================
# ===================
# CI targets
# ===================
ci: clean test lint
	@echo "$(BOLD)$(GREEN)✓ CI checks passed!$(RESET)"

ci-full: clean install test-ci-full quality docs
	@echo "$(BOLD)$(GREEN)✓ Full CI checks passed!$(RESET)"

# ===================
# Development shortcuts
# ===================
watch:
	@echo "$(BOLD)$(BLUE)Watching for changes (requires entr)...$(RESET)"
	find $(SRC_DIR) $(TEST_DIR) -name "*.py" | entr -c make test-quick

# ===================
# Project statistics
# ===================
stats:
	@echo "$(BOLD)$(BLUE)xpcsjax Project Statistics$(RESET)"
	@echo "==========================="
	@echo "Lines of code:"
	@find $(SRC_DIR) -name "*.py" -exec wc -l {} + | tail -n 1
	@echo "Python files: $(shell find $(SRC_DIR) -name '*.py' | wc -l)"
	@echo "Test files:   $(shell find $(TEST_DIR) -name 'test_*.py' | wc -l)"

# ===================
# Verify NLSQ integration
# ===================
verify-nlsq:
	@echo "$(BOLD)$(BLUE)Verifying NLSQ integration...$(RESET)"
	@$(RUN_CMD) $(PYTHON) -c "from xpcsjax.optimization import fit_nlsq; print('✓ fit_nlsq imported from xpcsjax.optimization')"
	@$(RUN_CMD) $(PYTHON) -c "import nlsq; print(f'✓ NLSQ version: {nlsq.__version__}')" 2>/dev/null || echo "✗ NLSQ version check failed"
	@$(RUN_CMD) $(PYTHON) -c "import evosax, importlib.metadata as m; print(f'✓ evosax version: {m.version(\"evosax\")}')" 2>/dev/null || echo "✗ evosax version check failed"
	@echo "$(BOLD)$(GREEN)✓ NLSQ integration verified!$(RESET)"
