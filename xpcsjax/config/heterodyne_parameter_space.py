"""Parameter space definition with bounds for heterodyne NLSQ optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from xpcsjax.config.heterodyne_parameter_names import (
    ALL_PARAM_NAMES,
    ALL_PARAM_NAMES_WITH_SCALING,
    SCALING_PARAMS,
)
from xpcsjax.config.parameter_registry import DEFAULT_REGISTRY
from xpcsjax.config.types import PARAMETER_NAME_MAPPING, coerce_finite_float
from xpcsjax.utils.logging import get_logger

if TYPE_CHECKING:
    import jax.numpy as jnp

logger = get_logger(__name__)

# The heterodyne kernel names the flow angle "phi0" and the velocity exponent
# "beta", but the registry stores those as separate "phi0_het" / "v_beta" entries
# to avoid colliding with homodyne's "phi0" / "beta" (which carry different
# bounds and defaults). Map the kernel names to the disambiguated registry
# entries so bounds/defaults are sourced from the heterodyne-specific entries.
#   phi0  -> phi0_het : degrees [-10, 10], default 0.0
#   beta  -> v_beta   : velocity exponent v(t)=v0*t^beta, bounds [0, 2], default 1.0
# Without the "beta" alias the velocity exponent would inherit homodyne's beta
# (default 0.5, bounds [-2, 2]) — a physically wrong window (v_beta < 0 diverges
# as t -> 0) and the wrong start value.
_REGISTRY_ALIAS: dict[str, str] = {"phi0": "phi0_het", "beta": "v_beta"}


def registry_info(name: str):
    """Return the ``DEFAULT_REGISTRY`` entry for a heterodyne kernel-name param.

    Resolves kernel names (``beta``, ``phi0``) to their disambiguated registry
    entries (``v_beta``, ``phi0_het``) via :data:`_REGISTRY_ALIAS` so every
    bounds/default lookup is consistent across the parameter space and manager.
    """
    return DEFAULT_REGISTRY[_REGISTRY_ALIAS.get(name, name)]


# Public template names (``v_beta``, ``phi0_het``) disambiguate the heterodyne
# velocity exponent and flow angle from homodyne's ``beta``/``phi0``. The parameter space,
# kernel, and registry-group lookups all use the canonical kernel names, so
# inbound ``initial_parameters`` names are translated here. Kept heterodyne-
# local (not added to the global PARAMETER_NAME_MAPPING) so homodyne's distinct
# ``beta``/``phi0`` and manager-side canonicalization are unaffected.
_INBOUND_NAME_ALIAS: dict[str, str] = {"v_beta": "beta", "phi0_het": "phi0"}


def _parse_vary(value: Any, context: str) -> bool:
    """Parse a ``vary`` flag, rejecting strings such as ``"false"`` that ``bool()`` mis-reads."""
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | float) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{context}: expected a boolean, got {value!r}")


def _merge_bounds_override(
    entry: dict[str, Any], current: tuple[float, float], context: str
) -> tuple[float, float] | None:
    """Merge an optional ``min`` / ``max`` override into ``current`` (homodyne parity).

    Either endpoint may be given alone; an absent or null endpoint keeps the current
    one. Returns ``None`` when neither endpoint is supplied. Raises ``ValueError`` for
    a non-finite endpoint or when the merged ``min`` exceeds ``max``.
    """
    lo, hi = current
    if entry.get("min") is not None:
        lo = coerce_finite_float(entry["min"], context=f"{context}.min")
    if entry.get("max") is not None:
        hi = coerce_finite_float(entry["max"], context=f"{context}.max")
    if entry.get("min") is None and entry.get("max") is None:
        return None
    if lo > hi:
        raise ValueError(f"{context}: min {lo} exceeds max {hi}.")
    return lo, hi


def _canonical(name: str) -> str:
    """Map a user-facing parameter name to its canonical kernel name.

    Composes the global :data:`~xpcsjax.config.types.PARAMETER_NAME_MAPPING`
    (cross-mode legacy synonyms, e.g. ``"phi_0"`` -> ``"phi0"``) with this
    module's local :data:`_INBOUND_NAME_ALIAS` (heterodyne template aliases,
    e.g. ``"v_beta"`` -> ``"beta"``). Order matters: PARAMETER_NAME_MAPPING
    runs first, so a legacy name that maps to a heterodyne-aliased target
    (there are none today, but the composition order is load-bearing) would
    still resolve correctly.
    """
    mapped = PARAMETER_NAME_MAPPING.get(str(name), str(name))
    return _INBOUND_NAME_ALIAS.get(mapped, mapped)


@dataclass
class HeterodyneParameterSpace:
    """Complete parameter space for heterodyne model optimization.

    Manages parameter values, bounds, vary flags, and priors.
    """

    values: dict[str, float] = field(default_factory=dict)
    vary: dict[str, bool] = field(default_factory=dict)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    tied: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Initialize with defaults from registry."""
        for name in ALL_PARAM_NAMES_WITH_SCALING:
            info = registry_info(name)
            if name not in self.values:
                self.values[name] = info.default
            if name not in self.vary:
                self.vary[name] = info.vary_default
            if name not in self.bounds:
                self.bounds[name] = (info.min_bound, info.max_bound)

    @property
    def n_varying(self) -> int:
        """Number of parameters that vary in optimization."""
        return len(self.varying_names)

    @property
    def varying_names(self) -> list[str]:
        """Names of parameters that vary (physics + scaling)."""
        return [name for name in ALL_PARAM_NAMES_WITH_SCALING if self.vary.get(name, False)]

    @property
    def varying_physics_names(self) -> list[str]:
        """Names of varying physics parameters (excludes scaling)."""
        return [name for name in ALL_PARAM_NAMES if self.vary.get(name, False)]

    @property
    def scaling_values(self) -> dict[str, float]:
        """Get contrast and offset values."""
        return {name: self.values[name] for name in SCALING_PARAMS}

    def get_initial_array(self) -> np.ndarray:
        """Get initial values as a numpy array in canonical order.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(14,)`` with the physics parameter values in
            :data:`ALL_PARAM_NAMES` order.
        """
        return np.array([self.values[name] for name in ALL_PARAM_NAMES])

    def to_config(self) -> dict[str, Any]:
        """Serialize this space to a dict compatible with :meth:`from_config`.

        Produces the ``initial_parameters`` flat-format understood by
        :func:`_apply_initial_parameters`.  Bounds and priors are not
        serialized — workers rebuild them from the registry defaults.
        Values, ``active_parameters`` (vary flags), and ``tied_parameters``
        are round-tripped.

        Returns
        -------
        dict
            Config dict that :meth:`from_config` can reconstruct into an
            equivalent ParameterSpace (same values, ``varying_names``, and
            ``tied``).
        """
        return {
            "initial_parameters": {
                "parameter_names": list(ALL_PARAM_NAMES_WITH_SCALING),
                "values": [float(self.values[name]) for name in ALL_PARAM_NAMES_WITH_SCALING],
                "active_parameters": list(self.varying_names),
                "tied_parameters": dict(self.tied),
            }
        }

    def get_bounds_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Get bounds as numpy arrays.

        Returns
        -------
        tuple of numpy.ndarray
            ``(lower_bounds, upper_bounds)``, each of shape ``(14,)`` in
            canonical parameter order.
        """
        lower = np.array([self.bounds[name][0] for name in ALL_PARAM_NAMES])
        upper = np.array([self.bounds[name][1] for name in ALL_PARAM_NAMES])
        return lower, upper

    def array_to_dict(self, arr: np.ndarray | jnp.ndarray) -> dict[str, float]:
        """Convert a parameter array to a dictionary.

        Parameters
        ----------
        arr : numpy.ndarray or jax.numpy.ndarray
            Array of shape ``(14,)`` in canonical parameter order.

        Returns
        -------
        dict
            Mapping from parameter name to (float) value.

        Raises
        ------
        ValueError
            If ``arr`` does not have exactly ``len(ALL_PARAM_NAMES)`` entries.
        """
        if len(arr) != len(ALL_PARAM_NAMES):
            raise ValueError(f"Expected {len(ALL_PARAM_NAMES)} values, got {len(arr)}")
        return {name: float(arr[i]) for i, name in enumerate(ALL_PARAM_NAMES)}

    def update_from_dict(self, params: dict[str, float]) -> None:
        """Update parameter values from a dictionary.

        Parameters
        ----------
        params : dict
            Mapping with parameter names as keys and new values.

        Raises
        ------
        ValueError
            If a key does not match any known parameter.
        """
        for name in params:
            if name not in self.values:
                raise ValueError(
                    f"Unknown parameter '{name}'. Valid parameters: {list(ALL_PARAM_NAMES)}"
                )
        self.values.update(params)

    def validate(self) -> list[str]:
        """Validate the parameter space configuration.

        Returns
        -------
        list of str
            Validation error messages; empty if every parameter has a value and
            bounds and lies within those bounds.
        """
        errors = []

        for name in ALL_PARAM_NAMES_WITH_SCALING:
            value = self.values.get(name)
            bounds = self.bounds.get(name)

            if value is None:
                errors.append(f"Missing value for {name}")
                continue

            if bounds is None:
                errors.append(f"Missing bounds for {name}")
                continue

            low, high = bounds
            if not (low <= value <= high):
                errors.append(f"{name}={value} outside bounds [{low}, {high}]")

        return errors

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ParameterSpace:
        """Create a ParameterSpace from a configuration dictionary.

        Two input formats are supported (homodyne parity):

        1. **Grouped format** (preferred) — ``parameters.{group}.{param}``:

           .. code-block:: yaml

               parameters:   # grouped format root key
                 reference:
                   D0_ref:
                     value: 5000.0
                     min: 200.0
                     max: 50000.0
                     vary: true

        2. **Flat format** — ``initial_parameters.parameter_names`` + ``values``::

               initial_parameters:
                 parameter_names: [D0_ref, alpha_ref]
                 values: [5000.0, 0.5]
                 active_parameters: [D0_ref]   # optional vary subset

        When both are present, grouped format takes precedence (it is applied
        second so its values overwrite flat-format values).

        Independently of the value format, a list-format
        ``parameter_space.bounds`` block (``[{name, min, max, value?, vary?}, ...]``)
        is applied as a bounds overlay via ``_apply_parameter_space_bounds``
        — homodyne parity, used to opt a parameter out of its conservative
        registry default (e.g. a negative ``v_beta`` window). See the
        "Overriding bounds" section of the Configuration user guide.

        Parameters
        ----------
        config : dict
            Config dict with ``'parameters'`` and/or ``'initial_parameters'``
            sections.

        Returns
        -------
        ParameterSpace
            Configured parameter space.
        """
        space = cls()

        # --- Flat format: initial_parameters (homodyne parity) ---------------
        _apply_initial_parameters(space, config)

        # --- List format: parameter_space.bounds (homodyne parity) ----------
        # Mirrors homodyne ParameterManager._load_config_bounds: explicit
        # per-parameter ``min``/``max`` (and optional ``value``/``vary``) under
        # ``parameter_space.bounds``. Without this the heterodyne path silently
        # ignored config bounds and fell back to registry defaults — which broke
        # C044 once the ``beta``->``v_beta`` registry alias narrowed the default
        # window to [0, 2] and clamped the config's intended v_beta∈[-2, 2].
        _apply_parameter_space_bounds(space, config)

        # --- Grouped format: parameters.{group}.{param} (primary) -----------
        params_config = config.get("parameters") or {}
        if not isinstance(params_config, dict):
            raise ValueError(
                f"'parameters' must be a mapping of groups, got {type(params_config).__name__}"
            )

        group_map = {
            "reference": ["D0_ref", "alpha_ref", "D_offset_ref"],
            "sample": ["D0_sample", "alpha_sample", "D_offset_sample"],
            "velocity": ["v0", "beta", "v_offset"],
            "fraction": ["f0", "f1", "f2", "f3"],
            "angle": ["phi0"],
            "scaling": ["contrast", "offset"],
        }

        unknown_groups = set(params_config) - set(group_map)
        if unknown_groups:
            raise ValueError(
                f"Unknown parameter group(s) {sorted(unknown_groups)} under "
                f"'parameters'. Valid groups: {list(group_map)}"
            )

        for group_name, param_names in group_map.items():
            # Translate public template names (v_beta, phi0_het) to internal
            # kernel names, mirroring the flat ``initial_parameters``,
            # list-format ``parameter_space.bounds``, and ``tied_parameters``
            # ingestion paths elsewhere in this module. Unlike those paths
            # (which silently last-wins on a collision), fail loudly here:
            # before this alias translation existed, specifying an alias
            # (e.g. v_beta) in grouped format was a hard ValueError, so a
            # config supplying both spellings of the same parameter was
            # structurally impossible -- don't let this fix silently start
            # dropping one of them.
            raw_group_config: dict[str, Any] = params_config.get(group_name) or {}
            if not isinstance(raw_group_config, dict):
                raise ValueError(
                    f"parameters.{group_name} must be a mapping of parameter names, "
                    f"got {type(raw_group_config).__name__}"
                )
            group_config: dict[str, Any] = {}
            for k, v in raw_group_config.items():
                canon = _INBOUND_NAME_ALIAS.get(k, k)
                if canon in group_config:
                    raise ValueError(
                        f"parameters.{group_name} specifies both an alias and its "
                        f"canonical name for '{canon}' (keys: {sorted(raw_group_config)}); "
                        "remove the duplicate."
                    )
                group_config[canon] = v

            # Check for unknown keys in this group
            known_params = set(param_names)
            for ck in group_config:
                if ck not in known_params:
                    raise ValueError(
                        f"Unknown parameter key '{ck}' in group '{group_name}'. "
                        f"Valid keys: {param_names}"
                    )

            for param_name in param_names:
                # Direct key match only — no substring matching
                if param_name not in group_config:
                    continue

                pconfig = group_config[param_name]
                if not isinstance(pconfig, dict):
                    raise ValueError(
                        f"parameters.{group_name}.{param_name} must be a mapping with "
                        f"value/min/max/vary, got {type(pconfig).__name__}"
                    )
                if isinstance(pconfig, dict):
                    reg_info = registry_info(param_name)
                    if "value" in pconfig:
                        # Coerce to float on ingestion (PyYAML may hand us a
                        # quoted string scalar) — mirrors the flat/list paths
                        # (audit C10). Rejects NaN/±inf at the boundary.
                        new_val = coerce_finite_float(
                            pconfig["value"], context=f"parameters.{group_name}.{param_name}.value"
                        )
                        if new_val != reg_info.default:
                            logger.debug(
                                "Config overrides %s value: %.6g -> %.6g",
                                param_name,
                                reg_info.default,
                                new_val,
                            )
                        space.values[param_name] = new_val
                    merged = _merge_bounds_override(
                        pconfig,
                        space.bounds[param_name],
                        f"parameters.{group_name}.{param_name}",
                    )
                    if merged is not None:
                        if merged != (reg_info.min_bound, reg_info.max_bound):
                            logger.debug(
                                "Config overrides %s bounds: [%.4g, %.4g] -> [%.4g, %.4g]",
                                param_name,
                                reg_info.min_bound,
                                reg_info.max_bound,
                                merged[0],
                                merged[1],
                            )
                        space.bounds[param_name] = merged
                    if "vary" in pconfig:
                        new_vary = _parse_vary(
                            pconfig["vary"], f"parameters.{group_name}.{param_name}.vary"
                        )
                        if new_vary != reg_info.vary_default:
                            logger.debug(
                                "Config overrides %s vary: %s -> %s",
                                param_name,
                                reg_info.vary_default,
                                new_vary,
                            )
                        space.vary[param_name] = new_vary

        # --- Equal min/max bounds fix a physics parameter at that value. Runs
        # before the ties so their fixed-parent rule sees it. ---
        _apply_equal_bounds(space)

        # --- Tied parameters: forces vary[child]=False after every other
        # overlay (flat/bounds/grouped) has resolved space.vary, so a later
        # grouped-format vary:true cannot silently undo a tie. Must run before
        # _apply_fixed_parameters. ---
        _apply_tied_parameters(space, config)

        # --- Fixed parameters (must run LAST): ensures fixed_parameters wins
        # against every other overlay (initial/bounds/grouped/tied). ---
        _apply_fixed_parameters(space, config)

        # Stash the original config dict on the instance so callers can
        # round-trip back to YAML. mypy doesn't allow a type annotation on a
        # non-self assignment (the ``space._config_dict: ...`` form is
        # reserved for ``self.<attr>``), so drop the inline annotation and
        # keep the existing attr-defined ignore.
        space._config_dict = config  # type: ignore[attr-defined]
        return space


# Back-compat alias (pre-unification name, F1): kept for one release so
# external readers of ``ParameterSpace`` (a name collision with homodyne's
# distinct-contract ``config.parameter_space.ParameterSpace``) keep working.
# Every reference below this point uses the old name too, resolved through
# this alias -- only the class definition and cross-module imports moved to
# the canonical ``HeterodyneParameterSpace``.
ParameterSpace = HeterodyneParameterSpace


def _apply_initial_parameters(space: ParameterSpace, config: dict[str, Any]) -> None:
    """Apply ``initial_parameters`` flat-format values to *space*.

    Homodyne parity: supports::

        initial_parameters:
          parameter_names: [D0_ref, alpha_ref, ...]
          values: [5000.0, 0.5, ...]
          active_parameters: [D0_ref]   # optional: only these vary

    Parameters
    ----------
    space : ParameterSpace
        ParameterSpace to modify in place.
    config : dict
        Full configuration dictionary.
    """
    initial = config.get("initial_parameters", {})
    if not initial or not isinstance(initial, dict):
        return

    param_names_raw = initial.get("parameter_names")
    param_values = initial.get("values")

    has_flat_values = (
        param_names_raw
        and isinstance(param_names_raw, list)
        and param_values is not None
        and isinstance(param_values, list)
    )

    if has_flat_values:
        # has_flat_values already confirmed both are non-None list instances;
        # mypy can't narrow through the intermediate boolean, so assert here.
        assert param_names_raw is not None
        assert param_values is not None
        # Apply name mapping for legacy/alias names, then heterodyne public→canonical
        # rename (v_beta→beta, phi0_het→phi0) so template names resolve.
        param_names = [_canonical(n) for n in param_names_raw]

        if len(param_names) != len(param_values):
            raise ValueError(
                f"initial_parameters: parameter_names ({len(param_names)}) and values "
                f"({len(param_values)}) length mismatch"
            )
        seen_names: set[str] = set()
        for name, value in zip(param_names, param_values, strict=True):
            if name in space.values:
                if name in seen_names:
                    raise ValueError(
                        "initial_parameters: 'parameter_names'/'values' specifies "
                        f"both an alias and its canonical name for {name!r} (or "
                        f"lists it twice) (keys: {sorted(param_names)}); remove "
                        "the duplicate."
                    )
                seen_names.add(name)
                space.values[name] = coerce_finite_float(
                    value, context=f"initial_parameters.values[{name!r}]"
                )
                logger.debug(
                    "initial_parameters: set %s = %.6g (flat-format override)",
                    name,
                    space.values[name],
                )
            else:
                logger.warning("initial_parameters: unknown parameter '%s', skipping", name)

    # active_parameters: if provided, only these parameters vary. An explicit
    # empty list means "fix everything" and must NOT be treated as absent.
    active_raw = initial.get("active_parameters")
    if active_raw is not None and isinstance(active_raw, list):
        active_names = {_canonical(n) for n in active_raw}
        unknown_active = sorted(active_names - set(ALL_PARAM_NAMES_WITH_SCALING))
        if unknown_active:
            raise ValueError(
                f"initial_parameters.active_parameters: unknown parameter(s) {unknown_active}. "
                f"Valid names: {list(ALL_PARAM_NAMES_WITH_SCALING)}"
            )
        for name in ALL_PARAM_NAMES_WITH_SCALING:
            if name in active_names:
                space.vary[name] = True
            elif name in space.vary:
                space.vary[name] = False
        logger.debug(
            "initial_parameters: active_parameters set %d params to vary",
            len(active_names),
        )


def _apply_equal_bounds(space: ParameterSpace) -> None:
    """Hold every physics parameter whose bounds are equal at that value."""
    for name in ALL_PARAM_NAMES:
        lower, upper = space.bounds[name]
        if lower == upper:
            space.values[name] = lower
            space.vary[name] = False


def _apply_fixed_parameters(space: ParameterSpace, config: dict[str, Any]) -> None:
    """Apply ``initial_parameters.fixed_parameters`` to *space*.

    Sets BOTH the vary flag and the value -- expand_varying_to_full() fills
    non-varying positions from space.values, so the value write is required.

    MUST run LAST in ParameterSpace.from_config()'s call sequence -- after
    _apply_initial_parameters, _apply_parameter_space_bounds, the grouped
    parameters.* overlay, and _apply_tied_parameters -- so a fixed parameter
    always wins regardless of what any other overlay sets. Not scoped to
    physical-only (grilling round 1 Q7 -- heterodyne's fixed_parameters
    mirrors active_parameters' existing scope, which already includes
    contrast/offset via ALL_PARAM_NAMES_WITH_SCALING).
    """
    initial = config.get("initial_parameters", {})
    if not initial or not isinstance(initial, dict):
        return

    fixed_raw = initial.get("fixed_parameters")
    if fixed_raw is None or not isinstance(fixed_raw, dict):
        return

    seen_canonical: set[str] = set()
    for name, value in fixed_raw.items():
        mapped = PARAMETER_NAME_MAPPING.get(str(name), str(name))
        canonical = _INBOUND_NAME_ALIAS.get(mapped, mapped)
        if canonical not in space.values:
            raise ValueError(
                f"initial_parameters.fixed_parameters: unknown parameter {str(name)!r}. "
                f"Valid names: {list(ALL_PARAM_NAMES_WITH_SCALING)}"
            )
        if canonical in seen_canonical:
            raise ValueError(
                "fixed_parameters specifies both an alias and its canonical name "
                f"for {canonical!r} (keys: {sorted(fixed_raw)}); remove the duplicate."
            )
        seen_canonical.add(canonical)
        fixed_value = coerce_finite_float(
            value, context=f"initial_parameters.fixed_parameters[{canonical!r}]"
        )
        lower, upper = space.bounds[canonical]
        if lower == upper and fixed_value != lower:
            raise ValueError(
                f"{canonical!r} has equal min/max bounds ({lower:g}), which fix it, "
                f"but fixed_parameters gives {fixed_value:g}. Make them agree."
            )
        space.values[canonical] = fixed_value
        space.vary[canonical] = False
        # The joint solvers ignore vary for scaling; equal bounds are what holds it.
        if canonical not in ALL_PARAM_NAMES:
            space.bounds[canonical] = (fixed_value, fixed_value)
        logger.debug("fixed_parameters: fixed %s = %.6g", canonical, fixed_value)


def _apply_tied_parameters(space: ParameterSpace, config: dict[str, Any]) -> None:
    """Apply ``initial_parameters.tied_parameters`` to *space*.

    Called after the flat, bounds, and grouped-format overlays have all
    resolved ``space.vary``, so a later grouped-format ``vary: true`` for a
    tied child cannot silently undo the tie -- but NOT last overall:
    ``_apply_fixed_parameters`` runs after this, so a fixed_parameters entry
    always wins over a tie (see that function's docstring).

    Supports::

        initial_parameters:
          tied_parameters:
            D0_ref: D0_sample

    Forces ``space.vary[child] = False`` (the child never appears in the
    optimizer's free-parameter vector -- its value is derived from the
    parent inside every residual closure instead) and records the map in
    ``space.tied`` for the residual closures and result-assembly helpers to
    consume.

    Parameters
    ----------
    space : ParameterSpace
        ParameterSpace to modify in place.
    config : dict
        Full configuration dictionary.

    Raises
    ------
    ValueError
        If ``tied_parameters`` is not a mapping, if two keys canonicalize to
        the same child (an alias and its canonical name both used), if a
        child/parent name is not a known physics parameter, if a tie is
        self-referential, if a tie chains (a parent is itself a tied child),
        or if a parent is not currently varying.
    """
    initial = config.get("initial_parameters", {})
    if not initial or not isinstance(initial, dict):
        return
    tied_raw = initial.get("tied_parameters")
    # NOTE: check ``is None`` (not ``not tied_raw``) so a non-mapping falsy
    # value (``[]``, ``""``) falls through to the isinstance check below and
    # is rejected, instead of being silently accepted as a no-op. An empty
    # dict still no-ops naturally: the isinstance check passes and the loop
    # below iterates zero times.
    if tied_raw is None:
        return
    if not isinstance(tied_raw, dict):
        raise ValueError(
            "initial_parameters.tied_parameters must be a mapping of "
            f"{{child: parent}}, got {type(tied_raw).__name__}"
        )

    # Validate entry TYPES before translating names: a malformed config value
    # (e.g. ``tied_parameters: {D0_ref: []}``) reaches ``_INBOUND_NAME_ALIAS
    # .get(parent, parent)`` below with an unhashable ``parent``/``child``,
    # which raises a raw ``TypeError`` instead of the documented, config-load
    # ``ValueError`` -- fail fast with a clear message instead (bugfix:
    # codex/agy audit finding #5, 2026-07-29).
    for child_raw, parent_raw in tied_raw.items():
        if not isinstance(child_raw, str) or not isinstance(parent_raw, str):
            raise ValueError(
                "initial_parameters.tied_parameters: each entry must map a "
                "physics-parameter-name string to another physics-parameter-"
                f"name string (child: parent); got {child_raw!r}: {parent_raw!r}"
            )

    # Translate public template aliases (e.g. "v_beta" -> "beta", "phi0_het"
    # -> "phi0") the same way _apply_initial_parameters and
    # _apply_parameter_space_bounds already do -- ALL_PARAM_NAMES uses the
    # internal kernel names, but tied_parameters is a user-facing config
    # surface that legitimately uses the public template names.
    #
    # Built via an explicit loop (not a dict comprehension) so a config that
    # uses both an alias and its canonical name as separate tied_parameters
    # keys (e.g. ``beta: v_beta`` and ``v_beta: D0_ref``, both canonicalizing
    # to child "beta") raises instead of the second entry silently
    # overwriting the first -- mirrors the alias/canonical collision guard
    # the grouped-overlay parser already applies above (see "specifies both
    # an alias and its canonical name" a few hundred lines up).
    tied_translated: dict[str, str] = {}
    for child_raw, parent_raw in tied_raw.items():
        # The type-validation loop above already guarantees both are str;
        # mypy can't carry that narrowing across a separate loop, so assert.
        assert isinstance(child_raw, str) and isinstance(parent_raw, str)
        child = _INBOUND_NAME_ALIAS.get(child_raw, child_raw)
        if child in tied_translated:
            raise ValueError(
                "tied_parameters specifies both an alias and its canonical "
                f"name for '{child}' (keys: {sorted(tied_raw)}); remove the "
                "duplicate."
            )
        tied_translated[child] = _INBOUND_NAME_ALIAS.get(parent_raw, parent_raw)

    # Explicit ``active_parameters`` whitelist, translated the same way
    # ``_apply_active_parameters`` (above) resolves it -- used below to scope
    # the "also listed as varying" warning to an ACTUAL user-supplied
    # conflict, not every parameter's registry-default ``vary=True`` (bugfix:
    # codex/agy audit finding #7, 2026-07-29).
    active_raw = initial.get("active_parameters")
    explicit_active_names: set[str] = set()
    if isinstance(active_raw, list):
        explicit_active_names = {_canonical(n) for n in active_raw}

    children = set(tied_translated.keys())

    # Extract fixed_parameters from raw config to validate against tied ties.
    # Must read the raw config dict directly, not space.vary, because
    # _apply_fixed_parameters hasn't run yet in the new call order
    # (_apply_fixed_parameters is called AFTER _apply_tied_parameters).
    fixed_raw = initial.get("fixed_parameters")
    fixed_names: set[str] = set()
    if fixed_raw is not None and isinstance(fixed_raw, dict):
        fixed_names = {_canonical(n) for n in fixed_raw}

    for child, parent in tied_translated.items():
        parent_value = _validate_tie(
            child,
            parent,
            space=space,
            children=children,
            fixed_names=fixed_names,
            explicit_active_names=explicit_active_names,
            tied_translated=tied_translated,
        )
        space.values[child] = parent_value
        space.vary[child] = False
        space.tied[child] = parent


def _validate_tie(
    child: str,
    parent: str,
    *,
    space: ParameterSpace,
    children: set[str],
    fixed_names: set[str],
    explicit_active_names: set[str],
    tied_translated: dict[str, str],
) -> float:
    """Validate one ``tied_parameters`` child/parent pair.

    Split out of :func:`_apply_tied_parameters`'s per-tie loop (CC reduction).
    Every ``ValueError`` / ``logger.warning`` call and message is unchanged --
    tests pin these exact strings. Returns the parent's configured value
    (never ``None``: the last check below raises first), which the caller
    syncs onto the tied child.
    """
    if child not in ALL_PARAM_NAMES:
        raise ValueError(
            f"tied_parameters: unknown physics parameter '{child}'. "
            f"Valid names: {list(ALL_PARAM_NAMES)}"
        )
    if parent not in ALL_PARAM_NAMES:
        raise ValueError(
            f"tied_parameters: unknown physics parameter '{parent}'. "
            f"Valid names: {list(ALL_PARAM_NAMES)}"
        )
    if child == parent:
        raise ValueError(f"tied_parameters: '{child}' cannot be tied to itself")
    if space.bounds[child][0] == space.bounds[child][1]:
        raise ValueError(
            f"tied_parameters: '{child}' has equal min/max bounds, which fix it -- "
            "a tied child's value is derived from its parent. Give it a range, or "
            "remove the tie."
        )
    if parent in children:
        raise ValueError(
            f"tied_parameters: '{parent}' is itself a tied child (tied to "
            f"'{tied_translated[parent]}') -- chained ties are not supported. "
            f"Tie '{child}' directly to '{tied_translated[parent]}' instead."
        )
    if child in fixed_names:
        raise ValueError(
            f"tied_parameters: '{child}' is also listed in fixed_parameters "
            "-- a tied child's value is derived from its parent every "
            f"residual evaluation; fixing it independently is a "
            f"contradiction. Fix '{parent}' instead if you want both pinned."
        )
    if parent in fixed_names:
        raise ValueError(
            f"tied_parameters: '{child}' is tied to '{parent}', which is "
            "also listed in fixed_parameters -- fixed_parameters is "
            "applied AFTER tied_parameters validation, so this would "
            f"silently freeze '{parent}' out from under an "
            f"already-validated tie. Tie '{child}' to a non-fixed "
            f"parameter, or fix '{child}' directly instead."
        )
    if not space.vary.get(parent, False):
        raise ValueError(
            f"tied_parameters: parent '{parent}' is not varying (fixed via "
            "active_parameters, vary: false or equal min/max bounds) -- "
            f"tying '{child}' to a "
            f"fixed parent is not supported; fix '{child}' directly "
            "instead via active_parameters."
        )
    if child in explicit_active_names:
        logger.warning(
            "tied_parameters: '%s' is also listed as varying (e.g. in "
            "active_parameters) -- the tie takes precedence, forcing "
            "vary['%s']=False",
            child,
            child,
        )
    configured_value = space.values.get(child)
    parent_value = space.values.get(parent)
    if (
        configured_value is not None
        and parent_value is not None
        and abs(configured_value - parent_value) > 1e-9
    ):
        logger.warning(
            "tied_parameters: '%s' initial value (%.6g) differs from its "
            "tied parent '%s' (%.6g) -- the tie wins, syncing '%s' to "
            "'%s'",
            child,
            configured_value,
            parent,
            parent_value,
            child,
            parent,
        )
    configured_bounds = space.bounds.get(child)
    parent_bounds = space.bounds.get(parent)
    if (
        configured_bounds is not None
        and parent_bounds is not None
        and tuple(configured_bounds) != tuple(parent_bounds)
    ):
        logger.warning(
            "tied_parameters: '%s' bounds %s differ from its tied "
            "parent '%s' bounds %s -- only the parent's bounds are "
            "enforced during optimization; '%s' bounds are ignored",
            child,
            configured_bounds,
            parent,
            parent_bounds,
            child,
        )
    if parent_value is None:
        raise ValueError(
            f"tied_parameters: parent '{parent}' has no configured value in "
            "space.values -- cannot sync tied child "
            f"'{child}' to it (this should be unreachable: ParameterSpace."
            "__post_init__ populates a registry default for every physics "
            "parameter name)."
        )
    return parent_value


def _apply_parameter_space_bounds(space: ParameterSpace, config: dict[str, Any]) -> None:
    """Apply ``parameter_space.bounds`` list-format overrides to *space*.

    Homodyne parity with :meth:`ParameterManager._load_config_bounds`. Reads::

        parameter_space:
          bounds:
            - {name: v_beta, min: -2.0, max: 2.0}   # optional: value, vary
            - {name: D0_ref, min: 0.0, max: 1000000.0}

    Template/alias names are translated to canonical kernel names
    (``v_beta``→``beta``, ``phi0_het``→``phi0``) so the per-parameter overrides
    land on the right entry. ``min``/``max`` may each be given alone (the other keeps its current value); ``value`` (when
    not ``None``) and ``vary`` are honored when present.

    Parameters
    ----------
    space : ParameterSpace
        ParameterSpace to modify in place.
    config : dict
        Full configuration dictionary.
    """
    param_space = config.get("parameter_space", {})
    if not isinstance(param_space, dict):
        return
    config_bounds = param_space.get("bounds")
    if config_bounds is None:
        return
    if not isinstance(config_bounds, list):
        logger.warning("parameter_space.bounds must be a list; ignoring")
        return

    seen_names: set[str] = set()
    for entry in config_bounds:
        if not isinstance(entry, dict):
            continue
        raw_name = entry.get("name")
        if not raw_name or not isinstance(raw_name, str):
            continue
        # Translate legacy/alias then heterodyne public→canonical (v_beta→beta).
        name = _canonical(raw_name)
        if name not in space.bounds:
            logger.warning("parameter_space.bounds: unknown parameter '%s', skipping", raw_name)
            continue
        if name in seen_names:
            raise ValueError(
                "parameter_space.bounds specifies both an alias and its canonical "
                f"name for {name!r} (raw name {raw_name!r} collides with an earlier "
                "entry); remove the duplicate."
            )
        seen_names.add(name)
        merged = _merge_bounds_override(
            entry, space.bounds[name], f"parameter_space.bounds[{raw_name!r}]"
        )
        if merged is not None:
            reg = registry_info(name)
            if merged != (reg.min_bound, reg.max_bound):
                logger.debug(
                    "parameter_space.bounds overrides %s bounds: [%.4g, %.4g] -> [%.4g, %.4g]",
                    name,
                    reg.min_bound,
                    reg.max_bound,
                    merged[0],
                    merged[1],
                )
            space.bounds[name] = merged
        # Optional value / vary overrides (value None means "leave warm-start").
        val = entry.get("value")
        if val is not None:
            space.values[name] = coerce_finite_float(
                val, context=f"parameter_space.bounds[{raw_name!r}].value"
            )
        if "vary" in entry:
            space.vary[name] = _parse_vary(
                entry["vary"], f"parameter_space.bounds[{raw_name!r}].vary"
            )
