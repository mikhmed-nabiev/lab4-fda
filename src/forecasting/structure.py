"""Encode and decode typed equation DAGs through ordered structural tensors."""

from dataclasses import dataclass, field
from itertools import permutations, product

import numpy as np

from src.graph import ExpressionDAG, require, shape_tuple

MAX_NODES = 64
MAX_OPERANDS = 8
MAX_EQUATIONS = 8
MAX_AXES = 4
NO_NODE = MAX_NODES
PAD = -1

_SYMBOLS = ("field", "variable", "parameter")
_LEAVES = (*_SYMBOLS, "constant")
_OPERATORS = (
    "add",
    "assemble",
    "constitutive_derivative",
    "cos",
    "curl",
    "determinant",
    "differentiate",
    "divergence",
    "divide",
    "dot",
    "exp",
    "fractional_differentiate",
    "gradient",
    "identity",
    "laplacian",
    "log",
    "matmul",
    "matrix_block",
    "multiply",
    "negate",
    "outer",
    "plane_strain",
    "power",
    "scale",
    "sin",
    "subtract",
    "trace",
    "transpose",
)
_AXIS_LISTS = tuple(
    order
    for size in range(MAX_AXES + 1)
    for order in permutations(range(MAX_AXES), size)
)
_SHAPES = tuple(
    dims for rank in range(4) for dims in product(range(1, 5), repeat=rank)
)
_OP_ATTRIBUTES = {
    "differentiate": {"axes": "axis", "size": "order"},
    "fractional_differentiate": {
        "axes": "axis",
        "family": "family",
        "terminal": "lower_terminal",
        "history": "history",
    },
    "gradient": {"axes": "axes"},
    "laplacian": {"axes": "axes"},
    "divergence": {"axes": "axes"},
    "curl": {"axes": "axes"},
    "identity": {"size": "dimension"},
    "matrix_block": {"size": "rows", "columns": "cols"},
}
_NODE_ATTRIBUTES = {
    "field": ("shape", "axes"),
    "parameter": ("shape", "axes"),
    "variable": ("axes",),
    "constant": ("literal",),
    **{op: tuple(attrs) for op, attrs in _OP_ATTRIBUTES.items()},
}


@dataclass(frozen=True)
class GraphContext:
    """Coordinate names, quantity slots, and literal vocabularies.

    Quantities are ordered (ID, component shape) pairs. Use None if a quantity
    has no supplied shape. Literal vocabularies may include caller-supplied
    values for tasks outside the default vocabulary.
    """

    coordinates: tuple[str, ...]
    quantities: tuple[tuple[str, tuple[int, ...] | None], ...] = ()
    literals: tuple = (0, 1, 2, 3, "-1/2", "-2/3", "-4/3", "1/2", "pi", "i")
    terminals: tuple = (0.0,)
    histories: tuple[str, ...] = ("zero",)

    def __post_init__(self):
        require(len(self.coordinates) <= MAX_AXES, "Too many coordinates")
        names = set()
        for name, shape in self.quantities:
            require(
                isinstance(name, str) and name and name not in names,
                "Invalid or duplicate quantity ID",
            )
            names.add(name)
            if shape is not None:
                shape_tuple(shape)
        for values in (self.literals, self.terminals, self.histories):
            require(
                bool(values)
                and len({(type(value), value) for value in values})
                == len(values),
                "Literal vocabularies must be nonempty and unique",
            )

    @property
    def vocabularies(self) -> dict[str, tuple]:
        """Return node head vocabularies in tensor column order."""
        return {
            "type": (*_LEAVES, *_OPERATORS),
            "shape": _SHAPES,
            "axes": _AXIS_LISTS,
            "size": tuple(range(1, 9)),
            "columns": tuple(range(1, 9)),
            "family": ("grunwald_letnikov", "caputo", "riemann_liouville"),
            "terminal": self.terminals,
            "history": self.histories,
            "literal": self.literals,
        }


@dataclass
class StructuralGraph:
    """Integer categories, binary ordered adjacency, and node pointers."""

    context: GraphContext
    node_count: int
    equation_count: int
    nodes: dict[str, np.ndarray]
    z: np.ndarray
    roots: np.ndarray
    bindings: np.ndarray
    symbol_names: dict[int, str] = field(default_factory=dict)

    @classmethod
    def empty(
        cls, context: GraphContext, node_count: int, equation_count: int
    ) -> "StructuralGraph":
        """Allocate a blank target for manual assembly or decoding."""
        return cls(
            context,
            node_count,
            equation_count,
            {key: np.full(MAX_NODES, PAD) for key in context.vocabularies},
            np.zeros((MAX_NODES, MAX_NODES, MAX_OPERANDS), dtype=bool),
            np.full((MAX_EQUATIONS, 2), PAD),
            np.full(len(context.quantities), NO_NODE),
        )

    def to_probabilities(
        self, confidence: float = 0.99
    ) -> "GraphProbabilities":
        """Make peaked probabilities from a valid hard target for verification."""
        decode_graph(self)
        require(0.5 < confidence <= 1, "Confidence must be in (0.5, 1]")

        def peak(target, classes):
            target = np.maximum(target, 0)
            if classes == 1:
                return np.ones((*np.shape(target), 1))
            return np.where(
                np.equal.outer(target, np.arange(classes)),
                confidence,
                (1 - confidence) / (classes - 1),
            )

        # A port with no operand peaks at the implicit no-edge category.
        gamma = np.where(self.z, confidence, (1 - confidence) / MAX_NODES)
        return GraphProbabilities(
            self.context,
            peak(self.node_count - 1, MAX_NODES),
            peak(self.equation_count - 1, MAX_EQUATIONS),
            {
                key: peak(self.nodes[key], len(vocab))
                for key, vocab in self.context.vocabularies.items()
            },
            gamma,
            peak(self.roots, MAX_NODES),
            peak(self.bindings, MAX_NODES + 1),
            dict(self.symbol_names),
        )


@dataclass
class GraphProbabilities:
    """Categorical probabilities and per-port edge probabilities."""

    context: GraphContext
    node_count: np.ndarray
    equation_count: np.ndarray
    nodes: dict[str, np.ndarray]
    gamma: np.ndarray
    roots: np.ndarray
    bindings: np.ndarray
    symbol_names: dict[int, str] = field(default_factory=dict)


@dataclass
class DecodedGraph:
    """Validated expression DAG with its separate observation bindings."""

    graph: ExpressionDAG
    field_bindings: dict[str, str]


def _topological_order(graph: ExpressionDAG) -> tuple[int, ...]:
    """Visit roots and operand positions in order, retaining shared nodes."""
    ordered = {}

    def visit(index):
        if index not in ordered:
            for operand in graph.nodes[index].args:
                visit(operand)
            ordered[index] = None

    for left, right in graph.equations:
        visit(left)
        visit(right)
    for index in range(len(graph.nodes)):
        visit(index)
    return tuple(ordered)


def encode_graph(
    graph: ExpressionDAG,
    field_bindings: dict[str, str] | None = None,
    *,
    context: GraphContext | None = None,
) -> StructuralGraph:
    """Extract targets directly from a DAG and optional quantity bindings.

    Args:
        graph: A validated typed equation DAG.
        field_bindings: Map from observation quantity IDs to field names.
        context: Optional coordinate, quantity and vocabulary definitions.
            By default, use graph coordinates and sort bound quantity IDs.

    Returns:
        A padded target ordered by a postorder traversal of the equations,
        followed by any unused declarations and expressions.

    Raises:
        ValueError: If the graph or bindings are invalid or exceed the schema.
    """
    graph.validate()
    field_bindings = {} if field_bindings is None else field_bindings
    if context is None:
        context = GraphContext(
            graph.coordinates,
            tuple((key, None) for key in sorted(field_bindings)),
        )
    require(context.coordinates == graph.coordinates, "Coordinate mismatch")
    require(1 <= len(graph.nodes) <= MAX_NODES, "Node count outside capacity")
    require(len(graph.equations) <= MAX_EQUATIONS, "Too many equations")
    require(
        set(field_bindings) <= {key for key, _ in context.quantities},
        "Unknown bound quantity",
    )

    target = StructuralGraph.empty(
        context, len(graph.nodes), len(graph.equations)
    )
    order = _topological_order(graph)
    slots = {index: slot for slot, index in enumerate(order)}
    fields = {}
    vocabularies = context.vocabularies

    for slot, index in enumerate(order):
        node = graph.nodes[index]
        node_type = node.op if node.kind == "operation" else node.kind
        values = {"type": node_type}
        if node.kind in _SYMBOLS:
            if node.kind == "variable":
                values["axes"] = (node.name,)
            else:
                values["shape"] = node.shape
                values["axes"] = node.depends_on
                target.symbol_names[slot] = node.name
            if node.kind == "field":
                fields[node.name] = slot
        elif node.kind == "constant":
            values["literal"] = node.value
        else:
            for key, attr in _OP_ATTRIBUTES.get(node.op, {}).items():
                values[key] = (
                    (node.attrs[attr],) if attr == "axis" else node.attrs[attr]
                )
        if "axes" in values:
            values["axes"] = tuple(
                context.coordinates.index(axis) for axis in values["axes"]
            )

        for key, value in values.items():
            for code, candidate in enumerate(vocabularies[key]):
                if type(candidate) is type(value) and candidate == value:
                    target.nodes[key][slot] = code
                    break
            else:
                raise ValueError(
                    f"Node {slot} {key} outside vocabulary: {value!r}"
                )

        require(
            len(node.args) <= MAX_OPERANDS, f"Too many operands at node {slot}"
        )
        for port, operand in enumerate(node.args):
            target.z[slots[operand], slot, port] = True

    for row, (left, right) in enumerate(graph.equations):
        target.roots[row] = slots[left], slots[right]
    for row, (key, shape) in enumerate(context.quantities):
        if key in field_bindings:
            name = field_bindings[key]
            require(name in fields, f"Unknown field binding for {key}")
            slot = fields[name]
            _check_binding(key, shape, graph.nodes[order[slot]])
            target.bindings[row] = slot
    return target


def _check_array(array, shape, name, kinds):
    require(
        isinstance(array, np.ndarray)
        and array.shape == shape
        and array.dtype.kind in kinds,
        f"{name} must be an array of shape {shape} and dtype kind {kinds}",
    )


def _check_binding(key, shape, node):
    require(node.kind == "field", f"Binding for {key} must reference a field")
    require(
        shape is None or tuple(shape) == node.shape,
        f"Field binding shape mismatch for {key}",
    )


def decode_graph(target: StructuralGraph) -> DecodedGraph:
    """Construct a typed DAG, raising ValueError for invalid structure."""
    context = target.context
    vocabularies = context.vocabularies
    n, e = target.node_count, target.equation_count
    require(type(n) is int and 1 <= n <= MAX_NODES, "Invalid node count")
    require(
        type(e) is int and 1 <= e <= MAX_EQUATIONS, "Invalid equation count"
    )
    require(
        target.nodes.keys() == vocabularies.keys(), "Invalid node attributes"
    )
    for key, array in target.nodes.items():
        _check_array(array, (MAX_NODES,), key, "iu")
    _check_array(target.z, (MAX_NODES, MAX_NODES, MAX_OPERANDS), "Z", "biu")
    _check_array(target.roots, (MAX_EQUATIONS, 2), "Roots", "iu")
    _check_array(target.bindings, (len(context.quantities),), "Bindings", "iu")
    require(np.all((target.z == 0) | (target.z == 1)), "Z must be binary")
    sources, consumers, _ = np.nonzero(target.z)
    require(
        np.all((sources < consumers) & (consumers < n)),
        "Operand must precede its consumer and both nodes must be active",
    )
    require(np.all(target.roots[e:] == PAD), "Inactive equation has a root")
    require(
        all(type(slot) is int and 0 <= slot < n for slot in target.symbol_names)
        and all(isinstance(name, str) for name in target.symbol_names.values()),
        "Invalid symbol name metadata",
    )

    graph = ExpressionDAG(context.coordinates)
    taken = set(context.coordinates) | set(target.symbol_names.values())
    for slot in range(n):
        raw_type = target.nodes["type"][slot]
        require(
            0 <= raw_type < len(vocabularies["type"]),
            f"Invalid node type at {slot}",
        )
        node_type = vocabularies["type"][raw_type]
        attrs = {}
        for key, vocab in vocabularies.items():
            if key == "type":
                continue
            code = target.nodes[key][slot]
            if key in _NODE_ATTRIBUTES.get(node_type, ()):
                require(0 <= code < len(vocab), f"Invalid {key} at node {slot}")
                attrs[key] = vocab[code]
            else:
                require(code == PAD, f"Unexpected {key} at node {slot}")

        source, port = np.nonzero(target.z[:, slot, :])
        order = np.argsort(port)
        require(
            np.array_equal(port[order], np.arange(len(port))),
            f"Node {slot} must have one source per consecutive operand port",
        )
        operands = source[order].tolist()
        if node_type in _LEAVES:
            require(not operands, f"Leaf node {slot} has operands")
        if node_type not in {"field", "parameter"}:
            require(
                slot not in target.symbol_names,
                f"Unexpected symbol name at {slot}",
            )

        try:
            if "axes" in attrs:
                require(
                    all(
                        axis < len(context.coordinates)
                        for axis in attrs["axes"]
                    ),
                    "Inactive coordinate",
                )
                attrs["axes"] = tuple(
                    context.coordinates[i] for i in attrs["axes"]
                )
            if (
                node_type == "variable"
                or "axis" in _OP_ATTRIBUTES.get(node_type, {}).values()
            ):
                require(
                    len(attrs["axes"]) == 1,
                    f"{node_type} needs exactly one axis",
                )
            if node_type == "constant":
                index = graph.constant(attrs["literal"])
            elif node_type == "variable":
                index = graph.symbol(attrs["axes"][0], "variable")
            elif node_type in {"field", "parameter"}:
                name = target.symbol_names.get(slot)
                if name is None:
                    name = f"{node_type}_{slot}"
                    while name in taken:
                        name += "_"
                index = graph.symbol(
                    name, node_type, attrs["shape"], attrs["axes"]
                )
                taken.add(name)
            else:
                op_attrs = {
                    attr: attrs[key][0] if attr == "axis" else attrs[key]
                    for key, attr in _OP_ATTRIBUTES.get(node_type, {}).items()
                }
                index = graph.operation(node_type, *operands, **op_attrs)
            require(index == slot, "Duplicate expression node")
        except ValueError as exc:
            raise ValueError(f"Node {slot} ({node_type}): {exc}") from exc

    require(
        all(np.all(array[n:] == PAD) for array in target.nodes.values()),
        "Inactive node has attributes",
    )
    for row, (left, right) in enumerate(target.roots[:e].tolist()):
        try:
            graph.equation(left, right)
        except ValueError as exc:
            raise ValueError(f"Equation {row}: {exc}") from exc

    bindings = {}
    for (key, shape), slot in zip(context.quantities, target.bindings.tolist()):
        if slot == NO_NODE:
            continue
        require(0 <= slot < n, f"Invalid field pointer for {key}")
        _check_binding(key, shape, graph.nodes[slot])
        bindings[key] = graph.nodes[slot].name
    return DecodedGraph(graph, bindings)


def _winner(p, name):
    require(
        np.all(np.isfinite(p) & (p >= 0) & (p <= 1))
        and np.isclose(p.sum(), 1, rtol=0, atol=1e-6),
        f"{name}: expected normalized probabilities",
    )
    require(np.count_nonzero(p == p.max()) == 1, f"{name}: tied maximum")
    return int(np.argmax(p))


def decode_probabilities(prediction: GraphProbabilities) -> DecodedGraph:
    """Select unique local winners and validate the resulting typed DAG.

    Each port has one categorical distribution over source nodes and a
    no-operand outcome whose probability is the remaining mass in Gamma.
    Invalid winners and ties raise ValueError.
    """
    context = prediction.context
    vocabs = context.vocabularies
    _check_array(prediction.node_count, (MAX_NODES,), "Node count", "fiu")
    _check_array(
        prediction.equation_count, (MAX_EQUATIONS,), "Equation count", "fiu"
    )
    n = 1 + _winner(prediction.node_count, "Node count")
    e = 1 + _winner(prediction.equation_count, "Equation count")
    target = StructuralGraph.empty(context, n, e)
    target.symbol_names.update(prediction.symbol_names)
    require(prediction.nodes.keys() == vocabs.keys(), "Invalid node attributes")
    for key, vocab in vocabs.items():
        _check_array(prediction.nodes[key], (MAX_NODES, len(vocab)), key, "fiu")
    _check_array(prediction.gamma, target.z.shape, "Gamma", "fiu")
    _check_array(
        prediction.roots, (*target.roots.shape, MAX_NODES), "Roots", "fiu"
    )
    _check_array(
        prediction.bindings,
        (len(context.quantities), MAX_NODES + 1),
        "Bindings",
        "fiu",
    )
    gamma = prediction.gamma
    remaining = 1 - gamma.sum(axis=0, dtype=float)
    require(
        np.all(np.isfinite(gamma) & (gamma >= 0) & (gamma <= 1))
        and np.all(remaining >= -1e-6),
        "Gamma must be nonnegative and have at most unit mass per port",
    )

    for slot in range(n):
        code = _winner(prediction.nodes["type"][slot], f"Node {slot} type")
        target.nodes["type"][slot] = code
        node_type = vocabs["type"][code]
        for key in _NODE_ATTRIBUTES.get(node_type, ()):
            target.nodes[key][slot] = _winner(
                prediction.nodes[key][slot], f"Node {slot} {key}"
            )
        if node_type not in _LEAVES:
            for port in range(MAX_OPERANDS):
                p = np.append(
                    gamma[:, slot, port], max(0, remaining[slot, port])
                )
                source = _winner(p, f"Node {slot} port {port}")
                if source != NO_NODE:
                    target.z[source, slot, port] = True

    for row in range(e):
        for side in range(2):
            target.roots[row, side] = _winner(
                prediction.roots[row, side], f"Equation {row} side {side}"
            )
    for row, (key, _) in enumerate(context.quantities):
        target.bindings[row] = _winner(
            prediction.bindings[row], f"Binding for {key}"
        )
    return decode_graph(target)
