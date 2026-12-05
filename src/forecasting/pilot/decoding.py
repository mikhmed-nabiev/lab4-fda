"""Single-pass structural masks for the direct readout."""

from dataclasses import replace

import numpy as np

from src.forecasting.structure import (
    MAX_NODES,
    NO_NODE,
    DecodedGraph,
    GraphProbabilities,
    decode_probabilities,
)

_LEAVES = {"field", "variable", "parameter", "constant"}
_SINGLE_AXIS = {"variable", "differentiate", "fractional_differentiate"}
_SPATIAL = {"gradient", "laplacian", "divergence", "curl"}
_UNARY = _SPATIAL | {
    "cos",
    "determinant",
    "differentiate",
    "exp",
    "log",
    "matrix_block",
    "negate",
    "plane_strain",
    "sin",
    "trace",
    "transpose",
}


def _restricted(probabilities, allowed):
    values = np.where(allowed, probabilities, 0)
    mass = values.sum()
    if not mass > 0:
        raise ValueError("No probability mass on feasible choices")
    return values / mass


def _unique_max(values, label):
    if np.count_nonzero(values == values.max()) != 1:
        raise ValueError(f"{label}: tied maximum")
    return int(values.argmax())


def decode_constrained(prediction: GraphProbabilities) -> DecodedGraph:
    """Filter local choices using graph syntax and public metadata.

    Operand shapes still pass through the verified codec. Root pairs and
    bindings are restricted using the resulting typed nodes.
    """
    context = prediction.context
    vocab = context.vocabularies
    n = 1 + _unique_max(prediction.node_count, "Node count")
    e = 1 + _unique_max(prediction.equation_count, "Equation count")
    nodes = dict(prediction.nodes)
    nodes["axes"] = nodes["axes"].copy()
    gamma = prediction.gamma.copy()
    gamma[:, n:] = 0
    for slot in range(n):
        node_type = vocab["type"][
            _unique_max(nodes["type"][slot], f"Node {slot} type")
        ]
        if node_type in _SINGLE_AXIS | _SPATIAL | {"field", "parameter"}:
            allowed = [
                all(axis < len(context.coordinates) for axis in axes)
                and (node_type not in _SINGLE_AXIS or len(axes) == 1)
                and (node_type not in _SPATIAL or bool(axes))
                and (node_type != "curl" or len(axes) == 3)
                for axes in vocab["axes"]
            ]
            nodes["axes"][slot] = _restricted(nodes["axes"][slot], allowed)

        ports = gamma[:, slot]
        if node_type in _LEAVES | {"identity"}:
            ports[:] = 0
            continue
        if node_type in _UNARY:
            arities = (1,)
        elif node_type in {"add", "multiply", "assemble"}:
            arities = range(
                1 if node_type == "assemble" else 2, ports.shape[-1] + 1
            )
        else:
            arities = (2,)
        absent = np.maximum(0, 1 - ports.sum(axis=0))
        ports[slot:] = 0
        present = ports.max(axis=0)
        arities = [k for k in arities if np.all(present[:k] > 0)]
        if not arities:
            raise ValueError(f"Node {slot} ({node_type}): no feasible arity")
        # Score only port occupancy patterns. Keep the original source ranking.
        scores = np.array(
            [
                np.log(present[:k]).sum()
                + np.log(absent[k:].clip(min=1e-30)).sum()
                for k in arities
            ]
        )
        k = arities[_unique_max(scores, f"Node {slot} arity")]
        ports[:, k:] = 0
        np.divide(ports[:, :k], ports[:, :k].sum(axis=0), out=ports[:, :k])

    # Temporary same-node roots let the codec infer and validate operand shapes.
    roots = np.zeros_like(prediction.roots)
    roots[..., 0] = 1
    bindings = np.zeros_like(prediction.bindings)
    bindings[:, NO_NODE] = 1
    shaped = decode_probabilities(
        replace(
            prediction, nodes=nodes, gamma=gamma, roots=roots, bindings=bindings
        )
    ).graph

    active = np.arange(MAX_NODES) < n
    for row in range(e):
        roots[row, 0] = _restricted(prediction.roots[row, 0], active)
        left = _unique_max(roots[row, 0], f"Equation {row} left side")
        shape = shaped.nodes[left].shape
        same_shape = [node.shape == shape for node in shaped.nodes] + [
            False
        ] * (MAX_NODES - n)
        roots[row, 1] = _restricted(prediction.roots[row, 1], same_shape)
    for row, (_, shape) in enumerate(context.quantities):
        fields = [
            node.kind == "field" and (shape is None or node.shape == shape)
            for node in shaped.nodes
        ]
        allowed = fields + [False] * (MAX_NODES - n) + [True]
        bindings[row] = _restricted(prediction.bindings[row], allowed)
    return decode_probabilities(
        replace(
            prediction, nodes=nodes, gamma=gamma, roots=roots, bindings=bindings
        )
    )
