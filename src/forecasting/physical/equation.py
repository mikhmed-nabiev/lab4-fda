"""Translate reachable typed nodes into a homogeneous differential equation."""

from dataclasses import dataclass

import sympy as sp

from src.graph import ExpressionDAG

Order = tuple[int, int, int]


class FitProblem(ValueError):
    """An expected failure with a stable evaluation category."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Coefficient:
    """A positive scale times one monomial in the original parameters."""

    scale: float
    powers: tuple[tuple[str, int], ...]
    terms: dict[Order, float]

    @property
    def name(self) -> str:
        monomial = sp.prod(
            sp.Symbol(name) ** order for name, order in self.powers
        )
        return str(
            monomial
            if self.scale == 1
            else sp.nsimplify(self.scale, rational=True) * monomial
        )

    @property
    def nonnegative(self) -> bool:
        return all(order % 2 == 0 for _, order in self.powers)

    def value_at(self, parameters: dict[str, float]) -> float:
        value = self.scale
        for name, exponent in self.powers:
            value *= parameters[name] ** exponent
        return value


@dataclass(frozen=True)
class Equation:
    """Known time-space operators and column terms in y = Phi w."""

    field: str
    coordinates: tuple[str, str, str]
    known: dict[Order, float]
    coefficients: tuple[Coefficient, ...]
    inactive_nodes: tuple[int, ...]
    inactive_parameters: tuple[str, ...]
    cancelled_parameters: tuple[str, ...]


def reachable_nodes(graph: ExpressionDAG) -> set[int]:
    """Follow the ordered operand links from both sides of every equation."""
    active = {i for roots in graph.equations for i in roots}
    for i in range(len(graph.nodes) - 1, -1, -1):
        if i in active:
            active.update(graph.nodes[i].args)
    return active


def compile_equation(
    graph: ExpressionDAG, *, allow_fixed: bool = False
) -> Equation:
    """Extract linear field operators and effective coefficient monomials.

    The supported field operators are homogeneous and constant coefficient,
    on a rectangular grid with one time axis followed by two spatial axes.
    """
    try:
        graph.validate()
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise FitProblem("invalid_graph", str(exc)) from exc
    if len(graph.equations) != 1 or len(graph.coordinates) != 3:
        raise FitProblem(
            "unsupported_graph", "Expected one equation on a three-axis grid"
        )
    left, right = graph.equations[0]
    active = reachable_nodes(graph)
    fields = [
        graph.nodes[i] for i in sorted(active) if graph.nodes[i].kind == "field"
    ]
    if (
        len(fields) != 1
        or fields[0].shape
        or set(fields[0].depends_on) != set(graph.coordinates)
    ):
        raise FitProblem(
            "unsupported_graph", "Expected one scalar field on all grid axes"
        )

    jets: dict[Order, sp.Symbol] = {}
    parameters = {}
    values = {}

    def jet(order):
        if order not in jets:
            jets[order] = sp.Dummy("d_" + "_".join(map(str, order)))
        return jets[order]

    def derivative(value, axis, order):
        shifted = {}
        for indices, symbol in tuple(jets.items()):
            if not value.has(symbol):
                continue
            target = list(indices)
            target[axis] += order
            if any(k > 2 for k in target):
                raise FitProblem(
                    "unsupported_graph", "Derivative outside modal support"
                )
            shifted[symbol] = jet(tuple(target))
        # The caller checks that the operand is field-linear before shifting.
        return sum(
            (sp.diff(value, a) * b for a, b in shifted.items()), sp.S.Zero
        )

    for i in sorted(active):
        node = graph.nodes[i]
        args = [values[j] for j in node.args]
        if node.shape:
            raise FitProblem(
                "unsupported_graph",
                "Only scalar expression nodes are supported",
            )
        if node.kind == "field":
            value = jet((0, 0, 0))
        elif node.kind == "parameter" and not node.depends_on:
            value = parameters[node.name] = sp.Symbol(node.name, real=True)
        elif node.kind == "constant" and node.value != "i":
            value = (
                sp.pi if node.value == "pi" else sp.Rational(str(node.value))
            )
        elif node.op in {"add", "subtract", "negate"}:
            signs = (
                (1, -1)
                if node.op == "subtract"
                else ((-1,) if node.op == "negate" else (1,) * len(args))
            )
            value = sum(sign * arg for sign, arg in zip(signs, args))
        elif node.op in {"multiply", "scale"}:
            value = sp.prod(args)
        elif node.op == "divide" and args[1].is_number and args[1] != 0:
            value = args[0] / args[1]
        elif node.op == "power" and args[1].is_Integer and 0 <= args[1] <= 4:
            value = args[0] ** args[1]
        elif node.op in {"differentiate", "laplacian"}:
            if jets and sp.Poly(args[0], *jets.values()).total_degree() > 1:
                raise FitProblem(
                    "unsupported_graph",
                    "Derivative of nonlinear field expression",
                )
            if node.op == "differentiate":
                axis = graph.coordinates.index(node.attrs["axis"])
                value = derivative(args[0], axis, node.attrs["order"])
            else:
                value = sum(
                    derivative(args[0], graph.coordinates.index(axis), 2)
                    for axis in node.attrs["axes"]
                )
        else:
            raise FitProblem(
                "unsupported_graph",
                f"Unsupported coefficient or operator at node {i}",
            )
        # shortcut: bound symbolic expansion in the small scalar pilot.
        if sp.count_ops(value) > 500:
            raise FitProblem(
                "unsupported_graph",
                "Expression expansion exceeds scalar pilot budget",
            )
        values[i] = sp.expand(value)
        if sp.count_ops(values[i]) > 500:
            raise FitProblem(
                "unsupported_graph",
                "Expression expansion exceeds scalar pilot budget",
            )

    residual = sp.expand(values[right] - values[left])
    if residual == 0:
        raise FitProblem(
            "degenerate_equation", "Both equation sides cancel identically"
        )
    if not jets:
        raise FitProblem("unsupported_graph", "Equation has no field terms")
    jet_poly = sp.Poly(residual, *jets.values())
    known = {}
    columns = {}
    names = tuple(parameters)
    symbols = tuple(parameters.values())
    for degrees, coefficient in jet_poly.terms():
        if sum(degrees) != 1:
            raise FitProblem(
                "unsupported_graph",
                "Expected a homogeneous linear field equation",
            )
        order = tuple(jets)[degrees.index(1)]
        if any(k % 2 for k in order[1:]):
            raise FitProblem(
                "unsupported_graph",
                "Odd spatial derivatives are outside the diagonal sine basis",
            )
        parts = (
            sp.Poly(coefficient, *symbols).terms()
            if symbols
            else [((), coefficient)]
        )
        for powers, weight in parts:
            if any(powers):
                columns.setdefault(powers, {})[order] = float(weight)
            else:
                known[order] = -float(weight)
    if not known:
        raise FitProblem(
            "degenerate_equation",
            "Equation has no fixed nonzero term to anchor its scale",
        )
    if not columns and not allow_fixed:
        raise FitProblem(
            "unsupported_graph", "Equation has no unknown effective coefficient"
        )

    estimates = []
    for powers, terms in columns.items():
        scale = abs(terms[min(terms)])
        estimates.append(
            Coefficient(
                scale,
                tuple(
                    (name, exponent)
                    for name, exponent in zip(names, powers)
                    if exponent
                ),
                {order: value / scale for order, value in terms.items()},
            )
        )
    used = {name for term in estimates for name, _ in term.powers}
    inactive = tuple(i for i in range(len(graph.nodes)) if i not in active)
    return Equation(
        fields[0].name,
        graph.coordinates,
        known,
        tuple(estimates),
        inactive,
        tuple(
            graph.nodes[i].name
            for i in inactive
            if graph.nodes[i].kind == "parameter"
        ),
        tuple(name for name in names if name not in used),
    )
