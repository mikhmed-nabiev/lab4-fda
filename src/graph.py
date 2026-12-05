"""Typed expression DAGs; input order, not adjacency, determines semantics."""

import math
from dataclasses import dataclass
from fractions import Fraction


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(record, expected):
    require(
        isinstance(record, dict) and record.keys() == set(expected),
        f"Expected keys {sorted(expected)}",
    )


def shape_tuple(shape):
    shape = tuple(shape)
    require(all(type(n) is int and n > 0 for n in shape), "Invalid value shape")
    return shape


@dataclass(frozen=True)
class Node:
    kind: str
    shape: tuple
    name: str | None = None
    value: int | float | str | None = None
    depends_on: tuple = ()
    op: str | None = None
    args: tuple = ()
    attrs: dict | None = None

    def to_dict(self):
        if self.kind == "operation":
            return dict(
                kind=self.kind,
                shape=list(self.shape),
                op=self.op,
                args=list(self.args),
                attrs=dict(self.attrs),
            )
        if self.kind == "constant":
            return dict(
                kind=self.kind, shape=list(self.shape), value=self.value
            )
        return dict(
            kind=self.kind,
            shape=list(self.shape),
            name=self.name,
            depends_on=list(self.depends_on),
        )


class ExpressionDAG:
    """A graph of mathematical expressions with ordered equation-root pairs.

    Coordinates are declarations; their names in operator attributes are
    differentiation axes, not sample-array indices. Node shapes exclude
    sampling dimensions. Identical subexpressions share an ID.
    """

    def __init__(self, coordinates):
        self.coordinates = tuple(coordinates)
        require(
            all(
                isinstance(x, str) and x.isidentifier()
                for x in self.coordinates
            )
            and len(set(self.coordinates)) == len(self.coordinates),
            "Invalid coordinates",
        )
        self.nodes = []
        self.equations = []

    def _append(self, node):
        if node in self.nodes:
            return self.nodes.index(node)
        self.nodes.append(node)
        return len(self.nodes) - 1

    def symbol(self, name, kind="field", shape=(), depends_on=()):
        require(
            kind in {"variable", "field", "parameter"}, "Invalid symbol kind"
        )
        require(
            isinstance(name, str) and name.isidentifier(), "Invalid symbol name"
        )
        shape, depends_on = shape_tuple(shape), tuple(depends_on)
        require(
            len(set(depends_on)) == len(depends_on)
            and set(depends_on) <= set(self.coordinates),
            "Invalid field dependencies",
        )
        if kind == "variable":
            require(
                name in self.coordinates and not shape and not depends_on,
                "Independent variable must be a declared scalar coordinate",
            )
        else:
            require(
                name not in self.coordinates,
                "Symbol collides with a coordinate",
            )
        node = Node(kind, shape, name=name, depends_on=depends_on)
        require(
            all(n.name != name or n == node for n in self.nodes),
            f"Conflicting declaration of {name}",
        )
        return self._append(node)

    def constant(self, value):
        if isinstance(value, str):
            if value not in {"pi", "i"}:
                try:
                    Fraction(value)
                except (ValueError, ZeroDivisionError) as exc:
                    raise ValueError("Invalid exact numeric constant") from exc
        else:
            require(
                type(value) in (int, float) and math.isfinite(value),
                "Invalid constant",
            )
        return self._append(Node("constant", (), value=value))

    def _indices(self, indices):
        require(
            all(type(i) is int and 0 <= i < len(self.nodes) for i in indices),
            "Arguments must reference previously declared nodes",
        )

    def operation(self, op, *args, **attrs):
        self._indices(args)
        shapes = [self.nodes[i].shape for i in args]
        shape = self._operator_shape(op, shapes, attrs)
        if op == "constitutive_derivative":
            require(
                self.nodes[args[1]].kind == "field",
                "Constitutive argument must be an independent field leaf",
            )
            ancestors = {args[0]}
            for i in range(args[0], -1, -1):
                if i in ancestors:
                    ancestors.update(self.nodes[i].args)
            require(
                args[1] in ancestors,
                "Energy must depend on its constitutive argument",
            )
        if "axes" in attrs:
            attrs["axes"] = list(attrs["axes"])
        return self._append(
            Node("operation", shape, op=op, args=args, attrs=dict(attrs))
        )

    def _operator_shape(self, op, s, attrs):
        n = len(s)
        differential = {
            "differentiate",
            "gradient",
            "laplacian",
            "divergence",
            "curl",
            "fractional_differentiate",
        }
        if op == "identity":
            keys(attrs, {"dimension"})
            d = attrs["dimension"]
            require(
                n == 0 and type(d) is int and d > 0,
                "Invalid identity dimension",
            )
            return (d, d)
        if op == "matrix_block":
            keys(attrs, {"rows", "cols"})
            require(
                n == 1
                and len(s[0]) == 2
                and all(
                    type(attrs[k]) is int and 0 < attrs[k] <= d
                    for k, d in zip(("rows", "cols"), s[0])
                ),
                "Invalid leading matrix block",
            )
            return (attrs["rows"], attrs["cols"])
        if op not in differential:
            require(not attrs, f"Unexpected metadata for {op}")
        if op == "plane_strain":
            require(
                s == [(2, 2)],
                "Plane strain requires an in-plane deformation gradient",
            )
            return (3, 3)
        if op == "constitutive_derivative":
            require(
                n == 2 and s[0] == () and len(s[1]) == 2,
                "Expected scalar energy and independent matrix argument",
            )
            return s[1]
        if op in {"add", "subtract"}:
            require(
                (n >= 2 if op == "add" else n == 2)
                and all(x == s[0] for x in s),
                "Addition/subtraction require equal shapes",
            )
            return s[0]
        if op == "multiply":
            require(
                n >= 2 and all(x == () for x in s), "Scalar multiplication only"
            )
            return ()
        if op in {"divide", "power", "scale"}:
            require(n == 2, "Expected two arguments")
            if op == "scale":
                require(s[0] == (), "First scale argument must be scalar")
                return s[1]
            require(
                s[1] == () and (op == "divide" or s[0] == ()),
                "Invalid scalar argument",
            )
            return s[0]
        if op in {"negate", "sin", "cos", "exp", "log"}:
            require(
                n == 1 and (op == "negate" or s[0] == ()),
                "Invalid unary argument",
            )
            return s[0]
        if op in {"dot", "outer"}:
            require(n == 2 and len(s[0]) == len(s[1]) == 1, "Expected vectors")
            if op == "dot":
                require(s[0] == s[1], "Dot product dimensions differ")
                return ()
            return (s[0][0], s[1][0])
        if op == "matmul":
            require(
                n == 2
                and len(s[0]) == 2
                and len(s[1]) in (1, 2)
                and s[0][1] == s[1][0],
                "Matrix multiplication shape mismatch",
            )
            return (s[0][0],) + s[1][1:]
        if op in {"transpose", "trace", "determinant"}:
            require(n == 1 and len(s[0]) == 2, "Expected matrix")
            if op == "transpose":
                return s[0][::-1]
            require(s[0][0] == s[0][1], "Expected square matrix")
            return ()
        if op == "assemble":
            require(
                n > 0 and all(x == s[0] for x in s), "Assembly shapes differ"
            )
            return (n,) + s[0]
        if op == "differentiate":
            keys(attrs, {"axis", "order"})
            require(
                n == 1
                and attrs["axis"] in self.coordinates
                and type(attrs["order"]) is int
                and attrs["order"] > 0,
                "Invalid derivative axis or order",
            )
            return s[0]
        if op == "fractional_differentiate":
            # The second argument is a signed mathematical order: positive
            # differentiation, negative integration. The family, lower
            # terminal and history determine the continuum operator, not a
            # choice of numerical stencil or truncation length.
            keys(attrs, {"axis", "family", "lower_terminal", "history"})
            require(
                n == 2
                and s[1] == ()
                and attrs["axis"] in self.coordinates
                and attrs["family"]
                in {"grunwald_letnikov", "caputo", "riemann_liouville"}
                and type(attrs["lower_terminal"]) in (int, float)
                and math.isfinite(attrs["lower_terminal"])
                and isinstance(attrs["history"], str)
                and bool(attrs["history"]),
                "Invalid fractional derivative metadata",
            )
            return s[0]
        if op in {"gradient", "laplacian", "divergence", "curl"}:
            keys(attrs, {"axes"})
            axes = attrs["axes"]
            require(
                isinstance(axes, (tuple, list))
                and len(axes) > 0
                and len(set(axes)) == len(axes)
                and set(axes) <= set(self.coordinates)
                and n == 1,
                "Invalid differential operator axes",
            )
            d = len(axes)
            if op == "gradient":
                return s[0] + (d,)
            if op == "laplacian":
                return s[0]
            if op == "curl":
                require(s[0] == (3,) and d == 3, "Curl requires a 3D vector")
                return (3,)
            require(
                bool(s[0]) and s[0][-1] == d,
                "Divergence contracts the final spatial axis",
            )
            return s[0][:-1]
        raise ValueError(f"Unknown operator {op}")

    def equation(self, left, right):
        self._indices((left, right))
        require(
            self.nodes[left].shape == self.nodes[right].shape,
            "Equation shape mismatch",
        )
        self.equations.append((left, right))

    @property
    def parameters(self):
        return tuple(n.name for n in self.nodes if n.kind == "parameter")

    def edges(self):
        """(source, consumer, zero-based argument position), including repeats."""
        return [
            (source, i, port)
            for i, n in enumerate(self.nodes)
            for port, source in enumerate(n.args)
        ]

    def to_dict(self):
        return dict(
            coordinates=list(self.coordinates),
            nodes=[n.to_dict() for n in self.nodes],
            equations=[list(eq) for eq in self.equations],
        )

    @classmethod
    def from_dict(cls, data):
        keys(data, {"coordinates", "nodes", "equations"})
        graph = cls(data["coordinates"])
        for i, row in enumerate(data["nodes"]):
            kind = row["kind"]
            if kind == "operation":
                keys(row, {"kind", "shape", "op", "args", "attrs"})
                index = graph.operation(row["op"], *row["args"], **row["attrs"])
            elif kind == "constant":
                keys(row, {"kind", "shape", "value"})
                index = graph.constant(row["value"])
            else:
                keys(row, {"kind", "shape", "name", "depends_on"})
                index = graph.symbol(
                    row["name"], kind, row["shape"], row["depends_on"]
                )
            require(
                index == i
                and graph.nodes[index].shape == shape_tuple(row["shape"]),
                "Duplicate node or incorrect declared shape",
            )
        for eq in data["equations"]:
            graph.equation(*eq)
        require(bool(graph.equations), "Graph must have an equation")
        return graph

    def validate(self):
        ExpressionDAG.from_dict(self.to_dict())

    def to_sympy(self):
        """Reconstruct scalar, vector and matrix equations without parsing strings."""
        import sympy as sp

        coords = {name: sp.Symbol(name) for name in self.coordinates}
        values = []
        for node in self.nodes:
            if len(node.shape) > 2:
                raise NotImplementedError(
                    "Symbolic reconstruction supports ranks zero through two"
                )
            if node.kind == "constant":
                v = {"pi": sp.pi, "i": sp.I}.get(node.value)
                if v is None:
                    v = (
                        sp.Rational(node.value)
                        if isinstance(node.value, str)
                        else sp.sympify(node.value)
                    )
            elif node.kind == "variable":
                v = coords[node.name]
            elif node.kind in {"field", "parameter"}:

                def component(name):
                    return (
                        sp.Function(name)(*(coords[x] for x in node.depends_on))
                        if node.depends_on
                        else sp.Symbol(name)
                    )

                if node.shape:
                    rows, cols = (node.shape + (1,))[:2]
                    v = sp.ImmutableMatrix(
                        rows,
                        cols,
                        lambda i, j: component(
                            f"{node.name}_{i}"
                            if len(node.shape) == 1
                            else f"{node.name}_{i}_{j}"
                        ),
                    )
                else:
                    v = component(node.name)
            else:
                a = [values[j] for j in node.args]
                op = node.op
                if op == "differentiate":
                    v = sp.diff(
                        a[0], coords[node.attrs["axis"]], node.attrs["order"]
                    )
                elif op == "laplacian":
                    terms = [
                        sp.diff(a[0], coords[x], 2) for x in node.attrs["axes"]
                    ]
                    v = sum(terms[1:], terms[0])
                elif op == "add":
                    v = sum(a[1:], a[0])
                elif op == "multiply":
                    v = sp.Mul(*a)
                elif op == "scale":
                    v = a[0] * a[1]
                elif op == "identity":
                    v = sp.ImmutableMatrix(sp.eye(node.attrs["dimension"]))
                elif op == "dot":
                    v = a[0].dot(a[1])
                elif op == "outer":
                    v = a[0] * a[1].T
                elif op == "matmul":
                    v = a[0] * a[1]
                elif op == "transpose":
                    v = a[0].T
                elif op == "trace":
                    v = a[0].trace()
                elif op == "determinant":
                    v = a[0].det()
                elif op == "plane_strain":
                    v = sp.ImmutableMatrix(
                        [
                            [a[0][0, 0], a[0][0, 1], 0],
                            [a[0][1, 0], a[0][1, 1], 0],
                            [0, 0, 1],
                        ]
                    )
                elif op == "matrix_block":
                    v = a[0][: node.attrs["rows"], : node.attrs["cols"]]
                elif op == "constitutive_derivative":
                    v = a[1].applyfunc(
                        lambda component: sp.diff(a[0], component)
                    )
                elif op == "assemble":
                    v = (
                        sp.ImmutableMatrix(a)
                        if len(node.shape) == 1
                        else sp.ImmutableMatrix.vstack(*(x.T for x in a))
                    )
                elif op == "gradient":
                    axes = [coords[x] for x in node.attrs["axes"]]
                    v = (
                        a[0].jacobian(axes)
                        if isinstance(a[0], sp.MatrixBase)
                        else sp.ImmutableMatrix(
                            [sp.diff(a[0], x) for x in axes]
                        )
                    )
                elif op == "curl":
                    axes = [coords[x] for x in node.attrs["axes"]]
                    v = sp.ImmutableMatrix(
                        [
                            sp.diff(a[0][(i + 2) % 3], axes[(i + 1) % 3])
                            - sp.diff(a[0][(i + 1) % 3], axes[(i + 2) % 3])
                            for i in range(3)
                        ]
                    )
                elif op == "divergence":
                    axes = [coords[x] for x in node.attrs["axes"]]
                    if len(self.nodes[node.args[0]].shape) == 1:
                        v = sum(sp.diff(a[0][j], x) for j, x in enumerate(axes))
                    else:
                        v = sp.ImmutableMatrix(
                            [
                                sum(
                                    sp.diff(a[0][i, j], x)
                                    for j, x in enumerate(axes)
                                )
                                for i in range(a[0].rows)
                            ]
                        )
                elif op == "subtract":
                    v = a[0] - a[1]
                elif op == "divide":
                    v = a[0] / a[1]
                elif op == "power":
                    v = a[0] ** a[1]
                elif op == "negate":
                    v = -a[0]
                elif op in {"sin", "cos", "exp", "log"}:
                    v = {
                        "sin": sp.sin,
                        "cos": sp.cos,
                        "exp": sp.exp,
                        "log": sp.log,
                    }[op](a[0])
                else:
                    raise NotImplementedError(f"Symbolic execution of {op}")
            values.append(v)
        return [
            sp.Eq(values[left], values[right], evaluate=False)
            for left, right in self.equations
        ]
