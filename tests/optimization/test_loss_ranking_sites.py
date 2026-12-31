"""Every site that scores, ranks or keeps-better candidate fits is a reviewed one.

Each round of review found the same class of bug in a new place: a candidate fit compared or
scored by a cost without the eligibility checks (rejection flag, finite parameters, complete
data, finite native objective), or a route that does not minimize the configured loss stamped
as scored. This test AST-scans ``xpcsjax/optimization/`` for calls to the cost and ranking
helpers and fails on any call site (file + enclosing function + helper) that is not in the
checked-in list below, so a new site needs a deliberate review entry. It also requires every
``stamp_fit`` / ``stamp_cost`` call to say explicitly whether its solve was ``loss_aware``.

Sites are matched by name, never by line number. When this test fails on a new site, check it
against the eligibility rule, then add it here with a one-line reason.
"""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = _ROOT / "xpcsjax" / "optimization"

# The stamp helpers, the cost helpers and the keep-better/ranking predicates.
_STAMPS = {"stamp_fit", "stamp_cost", "stamp_accumulated_cost"}
_WATCHED = _STAMPS | {
    "take_cost",
    "data_cost",
    "keeps_candidate",
    "layer_candidate_cost",
    "_native_solve_usable",
    "flagged_ineligible",
    "_ineligible",
    "_candidate_cost",
    "_supersedes",
    "_rank_key",
    "_eligible",
    "_escape_keeps_candidate",
    "cost_tier",
    "_cascade_key",
}

_N = "xpcsjax/optimization/nlsq/"
_HC = _N + "heterodyne_core.py"
_HA = _N + "heterodyne_adapter.py"
_MS = _N + "multistart.py"
_SLS = _N + "strategies/stratified_ls.py"
_HSLS = _N + "heterodyne_stratified_ls.py"

# (file, enclosing function, helper) -> why the site is sound.
ALLOWED: dict[tuple[str, str, str], str] = {
    # --- stamp sites: each passes loss_aware from the solve that produced the vector ---
    (_HC, "_fit_joint_averaged_multi_phi", "stamp_fit"): "unscored when the STREAMING tier "
    "supplied the vector",
    (_HC, "_build_joint_result", "stamp_fit"): "unscored when the STREAMING tier supplied the "
    "vector (individual)",
    (_N + "heterodyne_constant_mode.py", "_fit_joint_constant_multi_phi", "stamp_fit"): "unscored "
    "when the STREAMING tier supplied the vector",
    (_N + "heterodyne_engine_route.py", "fit_two_component_via_engine", "stamp_fit"): "engine "
    "solve minimizes the loss; a backend rejection gives native_cost=inf",
    (_N + "wrapper.py", "NLSQWrapper._post_process_results", "stamp_cost"): "unscored when the "
    "fallback chain's STREAMING tier supplied the vector",
    (_N + "wrapper.py", "NLSQWrapper._run_sequential_optimization", "stamp_cost"): "per-angle "
    "solves minimize the loss; combined vector validated (combined_is_valid)",
    (_N + "wrapper_stratified_route.py", "run_stratified_ls_route", "stamp_cost"): "stratified "
    "LS minimizes the loss, and so does hybrid streaming, plain solve and layer 2 (loss_aware "
    "only when info says the solve applied the loss); an unusable native "
    "solve of the returned vector -> inf",
    (_N + "wrapper_out_of_core_route.py", "run_out_of_core_route", "stamp_accumulated_cost"): (
        "the out-of-core accumulator minimizes the loss; its unstrided final refresh gives the "
        "cost, and a non-finite cost or chi^2 overflow -> inf"
    ),
    (_N + "robust_loss.py", "stamp_fit", "data_cost"): "the stamp's own score: params, native "
    "objective, data residual",
    (_N + "robust_loss.py", "stamp_cost", "data_cost"): "the stamp's own score: native objective, "
    "data residual, chi^2 overflow",
    (_N + "wrapper.py", "NLSQWrapper._run_sequential_optimization", "data_cost"): "combined "
    "vector: params, data residual and chi^2 overflow before success is published",
    (
        _N + "wrapper.py",
        "NLSQWrapper.fit.large_fit",
        "cost_tier",
    ): "same-route collapse retry uses the stamped data cost and rejects failed or partial solves",
    (_N + "wrapper.py", "NLSQWrapper.fit.large_fit.score", "take_cost"): "consume the private "
    "route score unless the multistart caller needs it",
    (_N + "wrapper.py", "NLSQWrapper.fit", "data_cost"): "collapsed fit vs its at most two "
    "retries (#165, #166): "
    "params, data residual; the solve already failed a non-finite native cost under a robust "
    "loss; failed or dropped-chunks retry -> inf",
    # --- consumers of a stamped cost ---
    (_N + "core.py", "_SingleFitWorker.__call__", "take_cost"): "homodyne multistart start; "
    "ranked by multistart._rank_key",
    (_N + "heterodyne_multistart.py", "fit_nlsq_multistart_heterodyne._single_fit", "take_cost"): (
        "nested multistart start; ranked by multistart._rank_key"
    ),
    (_N + "__init__.py", "_fit_nlsq_heterodyne", "take_cost"): "single-angle engine vs joint "
    "pick; flagged -> inf, neither eligible -> failed",
    (_N + "__init__.py", "_fit_nlsq_heterodyne", "_escape_keeps_candidate"): "single-angle pick: "
    "two finite costs by value; both unscored -> chi^2",
    (_N + "__init__.py", "_fit_nlsq_heterodyne", "cost_tier"): "single-angle pick: scored, then "
    "unscored, then ineligible; failed only when both are ineligible",
    # --- the shared multistart ranker ---
    (_MS, "_eligible", "_rank_key"): "eligibility = success and tier < 2",
    (_MS, "detect_degeneracy", "_rank_key"): "basins judged on scored starts only",
    (_MS, "detect_degeneracy._value", "_rank_key"): "basin value is the ranked cost",
    (_MS, "run_multistart_nlsq", "_rank_key"): "tiers: scored, unscored, ineligible (params, "
    "cost, dropped chunks)",
    (_MS, "run_multistart_nlsq", "_eligible"): "success and an eligible tier",
    # --- homodyne fallback chain and recovery ---
    (_N + "fallback_chain.py", "execute_optimization_with_fallback", "data_cost"): "no-recovery "
    "tier: params, native objective, data residual",
    (_N + "recovery.py", "execute_with_recovery", "_ineligible"): "recovery attempts: complete "
    "fits outrank dropped ones",
    (_N + "recovery.py", "execute_with_recovery._ineligible", "data_cost"): "params, native "
    "objective, data residual",
    # --- two_component backends ---
    (_HA, "_ineligible", "data_cost"): "params, native objective, data residual",
    (_HA, "NLSQAdapter._fit_free", "_ineligible"): "sets INELIGIBLE_KEY on the result",
    (_HA, "NLSQAdapter._fit_jax_free", "_ineligible"): "sets INELIGIBLE_KEY on the result",
    (_HA, "NLSQWrapper._fit_free", "_cascade_key"): "tier cascade (non-linear loss only): scored "
    "eligible by cost, then unscored STREAMING by reduced chi^2, then ineligible",
    (_HA, "NLSQWrapper._try_tier", "data_cost"): "dropped chunks -> inf; flag set before branching",
    (_HA, "NLSQWrapper._try_tier", "_supersedes"): "an ineligible attempt never displaces an "
    "eligible one; of two eligible ones the better cascade key is kept",
    (_HA, "NLSQWrapper._call_tier", "data_cost"): "STREAMING guard: start and candidate of one "
    "solve scored on the full residual; ineligible never wins",
    (_HA, "_supersedes", "_cascade_key"): "same order as the tier cascade; a tie keeps the last",
    (_HA, "_cascade_key", "_candidate_cost"): "the ranked data-only cost (inf = ineligible)",
    (_HA, "_cascade_key", "cost_tier"): "a solve that does not apply the loss "
    "(solve_applies_loss False) ranks as unscored, between scored and ineligible",
    # --- two_component joint fits, floor and escapes ---
    (_HC, "_fit_joint_averaged_multi_phi", "flagged_ineligible"): "floor: a rejected solve "
    "reverts to x0",
    (_HC, "_fit_joint_multi_phi", "flagged_ineligible"): "floor: a rejected solve reverts to x0",
    (_HC, "_apply_joint_keep_better_floor", "_escape_keeps_candidate"): "solve vs x0, "
    "solved_eligible gates the solve",
    (_HC, "_apply_joint_keep_better_floor._data_ssr", "data_cost"): "configured-loss cost of "
    "the data residual",
    (_HC, "_solve_residual_nlsq", "flagged_ineligible"): "returned apart from convergence (R8)",
    (_HC, "_multistart_joint_candidate.single_fit_func", "data_cost"): "flagged start -> inf; "
    "a STREAMING-tier start is unscored (R6)",
    (_HC, "_fit_joint_multistart._ranked", "data_cost"): "per-start vectors already passed the "
    "floor; scored only when the start's solve stamped a cost",
    (_HC, "_fit_joint_multistart.single_fit_func", "take_cost"): "provenance only: no stamped "
    "cost (STREAMING tier) -> unscored start (R6)",
    (_HC, "_fit_joint_multistart", "take_cost"): "default fit's provenance: an unscored side "
    "puts best vs default on chi^2 (R6)",
    (_HC, "_fit_joint_multistart", "_escape_keeps_candidate"): "best start vs default; a failed "
    "best never displaces a converged default (R8)",
    (_HC, "_fit_joint_multistart", "cost_tier"): "best start vs default: an ineligible side ranks "
    "below a valid one, scored or not",
    (_HC, "_fit_joint_cmaes_multi_phi._ranked", "data_cost"): "CMA-ES candidates and the warm "
    "start score on the configured cost; a warm start whose solve ignored the loss puts both on "
    "chi^2 (R6)",
    (_HC, "_fit_joint_cmaes_multi_phi", "take_cost"): "warm fit's provenance: no stamped cost "
    "(STREAMING tier) puts warm vs CMA-ES on chi^2 (R6)",
    (_HC, "_fit_joint_cmaes_multi_phi", "cost_tier"): "a warm start the backend rejected ranks "
    "below any valid CMA-ES draw",
    (_HC, "_fit_joint_cmaes_multi_phi", "_escape_keeps_candidate"): "best CMA-ES draw vs warm "
    "start on the configured cost (chi^2 under linear)",
    (_HC, "_apply_global_escape", "data_cost"): "CMA-ES or multistart candidate vs warm start; "
    "flagged best -> no candidate; an unscored side -> chi^2 (R6)",
    (_HC, "_apply_global_escape", "_escape_keeps_candidate"): "keep-better on the configured "
    "cost (CMA-ES and multistart)",
    (_N + "heterodyne_constant_mode.py", "_fit_joint_constant_multi_phi", "flagged_ineligible"): (
        "floor: a rejected solve reverts to x0"
    ),
    (_N + "heterodyne_engine_route.py", "fit_two_component_via_engine", "flagged_ineligible"): (
        "a rejected engine solve stamps native_cost=inf"
    ),
    # --- execute_layers gates ---
    (_HSLS, "fit_heterodyne_stratified_least_squares", "flagged_ineligible"): "baseline and L3 "
    "candidate: a rejected solve costs inf",
    (_HSLS, "fit_heterodyne_stratified_least_squares", "keeps_candidate"): "non-finite "
    "candidate never wins; finite beats a non-finite baseline",
    (_HSLS, "fit_heterodyne_stratified_least_squares", "layer_candidate_cost"): "L2: params and "
    "the layer's own objective",
    (_HSLS, "fit_heterodyne_stratified_least_squares", "data_cost"): "L2 incumbent (an unflagged "
    "baseline or skipped-baseline seed) and candidate under a robust loss: params, data "
    "residual, chi^2 overflow",
    (_N + "strategies/hybrid_streaming_whitened.py", "layer2_keep_iterate", "data_cost"): "layer-2 "
    "start vs iterate inside one fit: data-only cost, eligible only with finite objective and "
    "sum of squares",
    (_SLS, "fit_with_stratified_least_squares", "data_cost"): "L2 incumbent and candidate and the "
    "published success check under a robust loss: params, data residual, chi^2 overflow",
    (_SLS, "fit_with_stratified_least_squares", "keeps_candidate"): "non-finite candidate never "
    "wins; finite beats a non-finite baseline",
    (_SLS, "fit_with_stratified_least_squares", "layer_candidate_cost"): "L2: params and the "
    "layer's own objective",
    (_SLS, "fit_with_stratified_least_squares", "_native_solve_usable"): "baseline: params and "
    "native objective",
    (_SLS, "_polish_early_stop", "_native_solve_usable"): "a restart is kept only when usable "
    "(nlsq rejects non-finite trial residuals)",
}


# A direct ``data_cost`` call scores a vector by the configured loss. When that vector came from
# a solve, the scoring function (or one enclosing it) must also read whether the solve minimized
# the loss: ``solve_applies_loss``, ``take_cost`` or a ``*loss_aware*`` name. Sites that score
# something other than a finished solve's vector are listed here with the reason.
DATA_COST_WITHOUT_PROVENANCE: dict[tuple[str, str], str] = {
    (_N + "fallback_chain.py", "execute_optimization_with_fallback"): "the chain's own no-recovery "
    "tier; the chain then sets info['loss_aware'] for the stamp",
    (_N + "recovery.py", "execute_with_recovery._ineligible"): "recovery attempts inside one "
    "solve; the caller stamps the kept result",
    (_HA, "_ineligible"): "the backend's own rejection flag, set before any ranking",
    (_HA, "NLSQWrapper._try_tier"): "the backend's own tier cascade; the result carries its tier "
    "in metadata['strategy']",
    (_HA, "NLSQWrapper._call_tier"): "start vs candidate of the same streaming solve, inside one "
    "fit, not a ranking of fits",
    (_N + "strategies/hybrid_streaming_whitened.py", "layer2_keep_iterate"): "layer-2 start vs "
    "iterate inside one fit, not a ranking of fits",
    (_HC, "_apply_joint_keep_better_floor._data_ssr"): "solve vs its own start x0 inside one fit, "
    "not a ranking of fits",
    (_HSLS, "fit_heterodyne_stratified_least_squares"): "layer-2 candidate vs the baseline inside "
    "one fit, not a ranking of fits",
    (_SLS, "fit_with_stratified_least_squares"): "layer-2 candidate vs the baseline and the "
    "fit's own success check, inside one fit",
}


def _call_sites() -> tuple[set[tuple[str, str, str]], list[str]]:
    """Return the watched call sites and the stamp calls that omit ``loss_aware=``."""
    sites: set[tuple[str, str, str]] = set()
    implicit: list[str] = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        rel = path.relative_to(_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        alias = {
            a.asname: a.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for a in node.names
            if a.name in _WATCHED and a.asname
        }
        stack: list[tuple[ast.AST, str]] = [(tree, "<module>")]
        while stack:
            node, scope = stack.pop()
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    inner = child.name if scope == "<module>" else f"{scope}.{child.name}"
                    stack.append((child, inner))
                    continue
                if isinstance(child, ast.Call):
                    func = child.func
                    name = getattr(func, "id", None) or getattr(func, "attr", None)
                    name = alias.get(name, name)
                    if name in _WATCHED:
                        sites.add((rel, scope, name))
                        if name in _STAMPS and not any(
                            k.arg == "loss_aware" for k in child.keywords
                        ):
                            implicit.append(f"{rel}:{child.lineno} {scope} {name}")
                stack.append((child, scope))
    return sites, implicit


def test_every_cost_and_ranking_site_is_reviewed() -> None:
    sites, _ = _call_sites()
    unreviewed = sorted(sites - ALLOWED.keys())
    assert not unreviewed, (
        "New cost/ranking call sites; check each against the eligibility rule and add it to "
        "ALLOWED with a reason:\n" + "\n".join(map(str, unreviewed))
    )
    stale = sorted(ALLOWED.keys() - sites)
    assert not stale, "ALLOWED lists sites that no longer exist:\n" + "\n".join(map(str, stale))


def test_every_stamp_says_whether_its_solve_was_loss_aware() -> None:
    _, implicit = _call_sites()
    assert not implicit, "stamp_fit/stamp_cost without loss_aware=:\n" + "\n".join(implicit)


def _names_in(node: ast.AST) -> set[str]:
    """Every identifier ``node`` mentions: names, attributes, keywords and arguments."""
    names: set[str] = set()
    for sub in ast.walk(node):
        for attr in ("id", "attr", "arg"):
            value = getattr(sub, attr, None)
            if isinstance(value, str):
                names.add(value)
    return names


def _functions(rel: str) -> dict[str, ast.AST]:
    """Map each function or class qualname in ``rel`` to its node."""
    tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"))
    out: dict[str, ast.AST] = {}
    stack: list[tuple[ast.AST, str]] = [(tree, "")]
    while stack:
        node, scope = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{scope}.{child.name}" if scope else child.name
                out[name] = child
                stack.append((child, name))
            else:
                stack.append((child, scope))
    return out


def test_every_direct_data_cost_reads_whether_its_solve_was_loss_aware() -> None:
    sites, _ = _call_sites()
    missing: list[str] = []
    for rel, scope, helper in sorted(sites):
        if helper != "data_cost" or (rel, scope) in DATA_COST_WITHOUT_PROVENANCE:
            continue
        funcs = _functions(rel)
        parts = scope.split(".")
        enclosing = [".".join(parts[: i + 1]) for i in range(len(parts))]
        names = set().union(*(_names_in(funcs[q]) for q in enclosing if q in funcs))
        if not (
            {"solve_applies_loss", "take_cost"} & names or any("loss_aware" in n for n in names)
        ):
            missing.append(f"{rel} {scope}")
    stale = sorted(
        f"{r} {s}" for r, s in DATA_COST_WITHOUT_PROVENANCE if (r, s, "data_cost") not in sites
    )
    assert not missing, (
        "data_cost scores a solve's vector without reading whether that solve minimized the "
        "loss (R6):\n" + "\n".join(missing)
    )
    assert not stale, (
        "DATA_COST_WITHOUT_PROVENANCE lists sites that no longer exist:\n" + "\n".join(stale)
    )
