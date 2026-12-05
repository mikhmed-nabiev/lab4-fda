"""Apply the Lab 2 zero restriction directly to fitted scalar DAGs."""

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cache
from math import isfinite
from pathlib import Path
from runpy import run_path
from time import perf_counter

from src.forecasting.physical.equation import (
    Coefficient,
    Equation,
    FitProblem,
    compile_equation,
    reachable_nodes,
)
from src.forecasting.physical.scalar import GraphFit, fit_graph, fitting_cut
from src.graph import ExpressionDAG
from src.observations import Observation

NULL_THRESHOLD = 2.0
CONDITION_MAX = 1e4
FORWARD_VETO = 0.01
LAB2_SOURCE = (
    Path(__file__).resolve().parents[3]
    / ".projects/Membrane-and-temperature-dissipation/lab2-heat/src/heatlab2/decision.py"
)


@cache
def _lab2():
    return run_path(str(LAB2_SOURCE))


@dataclass
class Decision:
    """Evidence for setting one reachable effective coefficient to zero."""

    coefficient: Coefficient
    decision: str = "uncertain"
    reason: str = ""
    estimate: float | None = None
    sd: float | None = None
    z: float | None = None
    reduced_error: float | None = None
    delta: float | None = None
    supported: bool = False
    graph: ExpressionDAG | None = field(default=None, repr=False)
    refit: GraphFit | None = field(default=None, repr=False)


@dataclass
class Assessment:
    """A separate variant with at most one selected zero restriction."""

    graph: ExpressionDAG
    status: str
    message: str = ""
    original_fit: GraphFit | None = field(default=None, repr=False)
    decisions: list[Decision] = field(default_factory=list)
    selected: str | None = None
    outer_cut: int | None = None
    seconds: float = 0.0


def _copy_node(destination, node, args):
    if node.kind == "operation":
        return destination.operation(node.op, *args, **node.attrs)
    if node.kind == "constant":
        return destination.constant(node.value)
    return destination.symbol(node.name, node.kind, node.shape, node.depends_on)


def _copy_nodes(source, destination, indices):
    lookup = {}
    for i in sorted(indices):
        node = source.nodes[i]
        lookup[i] = _copy_node(
            destination, node, [lookup[j] for j in node.args]
        )
    return lookup


def _zero_substitute(graph: ExpressionDAG, parameter: str) -> ExpressionDAG:
    """Propagate scalar zeros, then preserve pre-existing unreachable branches."""
    active = reachable_nodes(graph)
    scratch = ExpressionDAG(graph.coordinates)
    zero = scratch.constant(0)
    lookup = {}
    for i in sorted(active):
        node = graph.nodes[i]
        if node.kind == "parameter" and node.name == parameter:
            lookup[i] = zero
            continue
        args = [lookup[j] for j in node.args]
        if node.op == "add":
            args = [j for j in args if j != zero]
            if len(args) <= 1:
                lookup[i] = args[0] if args else zero
                continue
        elif node.op == "subtract" and zero in args:
            left, right = args
            lookup[i] = (
                left if right == zero else scratch.operation("negate", right)
            )
            continue
        elif (
            node.op
            in {
                "multiply",
                "scale",
                "negate",
                "differentiate",
                "laplacian",
            }
            and zero in args
        ):
            lookup[i] = zero
            continue
        elif node.op == "divide" and zero in args:
            if args[1] == zero:
                raise FitProblem(
                    "degenerate_equation",
                    "Zero restriction creates a zero denominator",
                )
            lookup[i] = zero
            continue
        elif node.op == "power" and args[0] == zero:
            exponent = scratch.nodes[args[1]].value
            if type(exponent) in (int, float) and exponent > 0:
                lookup[i] = zero
                continue
        lookup[i] = _copy_node(scratch, node, args)
    for left, right in graph.equations:
        scratch.equation(lookup[left], lookup[right])

    reduced = ExpressionDAG(graph.coordinates)
    selected = _copy_nodes(scratch, reduced, reachable_nodes(scratch))
    for left, right in scratch.equations:
        reduced.equation(selected[left], selected[right])
    # Copy the original orphan closure without applying the substitution to it.
    orphans = set(range(len(graph.nodes))) - active
    for i in range(len(graph.nodes) - 1, -1, -1):
        if i in orphans:
            orphans.update(graph.nodes[i].args)
    if orphans:
        _copy_nodes(graph, reduced, orphans)
    return reduced


def _time_order(equation: Equation) -> int:
    return max(
        order[0]
        for terms in (
            equation.known,
            *(term.terms for term in equation.coefficients),
        )
        for order in terms
    )


def _selection_observation(observation, equation, bindings):
    matches = [
        block
        for block in observation.blocks
        if bindings.get(block.quantity_id) == equation.field
    ]
    if len(matches) != 1:
        raise FitProblem(
            "binding_error",
            "Expected one public quantity for the reachable field",
        )
    block = matches[0]
    domain = observation.supports.get(block.support)
    if (
        domain is None
        or domain.kind != "grid"
        or domain.axes != equation.coordinates
    ):
        raise FitProblem(
            "unsupported_observation", "Expected a grid matching the graph axes"
        )
    time = domain.coordinates[0]
    stop = fitting_cut(len(time))
    if not 0 < stop < len(time) or stop - fitting_cut(stop) < 1:
        raise FitProblem(
            "insufficient_data",
            "Need an internal validation block inside the fitting prefix",
        )
    prefix = Observation(
        observation.id,
        {
            block.support: replace(
                domain, coordinates=(time[:stop], *domain.coordinates[1:])
            )
        },
        [
            replace(
                block,
                values=block.values[:stop],
                mask=block.mask[:stop] if block.mask is not None else None,
            )
        ],
    )
    return prefix, stop


def _classify(decision: Decision, full: GraphFit) -> None:
    """Use Lab 2 on a reliable zero null and the existing forward veto."""
    reduced = decision.refit
    decision.estimate = full.effective.get(decision.coefficient.name)
    decision.sd = full.effective_sd.get(decision.coefficient.name)
    decision.reduced_error = reduced.suffix_forward_nmse
    if (
        full.suffix_forward_nmse is not None
        and decision.reduced_error is not None
    ):
        decision.delta = decision.reduced_error - full.suffix_forward_nmse
    if full.status != "ok":
        decision.reason = f"full_{full.status}"
        return
    if reduced.status != "ok":
        decision.reason = f"reduced_{reduced.status}"
        return
    if decision.delta is None or not isfinite(decision.delta):
        decision.reason = "forward_comparison_unavailable"
        return
    if (
        decision.estimate is None
        or decision.sd is None
        or decision.sd <= 0
        or not isfinite(decision.sd)
        or full.condition is None
        or full.condition >= CONDITION_MAX
    ):
        decision.reason = "unreliable_uncertainty"
        return
    z = _lab2()["z_score"](decision.estimate, decision.sd**2)
    if not isfinite(z):
        decision.reason = "unreliable_uncertainty"
        return
    decision.z = z
    if _lab2()["keep_element"](
        z,
        threshold=NULL_THRESHOLD,
        two_sided=not decision.coefficient.nonnegative,
    ):
        decision.decision, decision.reason = "retain", "lab2_null_distance"
    elif decision.coefficient.nonnegative:
        # The local Gaussian rule is unreliable near a constrained boundary.
        decision.reason = "near_nonnegative_boundary"
    elif decision.delta > FORWARD_VETO:
        decision.decision, decision.reason = "retain", "forward_veto"
    else:
        decision.decision, decision.reason = (
            "remove",
            "weak_null_support_without_veto",
        )


def assess_graph(
    observation: Observation,
    graph: ExpressionDAG,
    field_bindings: dict[str, str],
) -> Assessment:
    """Test the graph's own one-coefficient restrictions using prefix data.

    Ground-truth structures and intervention labels play no role. The result
    retains the primary graph whenever a deletion has insufficient evidence.
    """
    start = perf_counter()
    report = Assessment(graph, "ok")
    try:
        equation = compile_equation(graph, allow_fixed=True)
        selection, report.outer_cut = _selection_observation(
            observation, equation, field_bindings
        )
    except FitProblem as exc:
        report.status, report.message = exc.status, str(exc)
        report.seconds = perf_counter() - start
        return report
    if not equation.coefficients:
        report.status, report.message = (
            "no_candidates",
            "No reachable effective coefficients",
        )
        report.seconds = perf_counter() - start
        return report

    full = report.original_fit = fit_graph(selection, graph, field_bindings)
    report.status, report.message = full.status, full.message
    occurrences = Counter(
        name for term in equation.coefficients for name, _ in term.powers
    )
    for coefficient in equation.coefficients:
        decision = Decision(coefficient)
        report.decisions.append(decision)
        parameter = coefficient.powers[0][0]
        if len(coefficient.powers) != 1 or occurrences[parameter] != 1:
            decision.reason = "coupled_parameterization"
            continue
        try:
            reduced = _zero_substitute(graph, parameter)
            restricted = compile_equation(reduced, allow_fixed=True)
            expected = {
                term.powers: term
                for term in equation.coefficients
                if term != coefficient
            }
            if (
                restricted.known != equation.known
                or {term.powers: term for term in restricted.coefficients}
                != expected
            ):
                decision.reason = "reduction_changes_other_terms"
                continue
            if not _time_order(restricted) or _time_order(
                restricted
            ) != _time_order(equation):
                decision.reason = "essential_temporal_order"
                continue
        except FitProblem as exc:
            decision.reason = f"reduction_{exc.status}"
            continue
        except ValueError as exc:
            decision.reason = f"invalid_reduction: {exc}"
            continue
        decision.supported = True
        decision.graph = reduced
        decision.refit = fit_graph(
            selection, reduced, field_bindings, allow_fixed=True
        )
        _classify(decision, full)

    approved = [row for row in report.decisions if row.decision == "remove"]
    if approved:
        selected = min(
            approved, key=lambda row: (row.delta, row.coefficient.name)
        )
        report.graph = selected.graph
        report.selected = selected.coefficient.name
    report.seconds = perf_counter() - start
    return report
