"""Round trips and validation for direct typed graph decoding."""

import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from src.forecasting.structure import (
    NO_NODE,
    GraphContext,
    StructuralGraph,
    decode_graph,
    decode_probabilities,
    encode_graph,
)
from src.graph import ExpressionDAG

PROJECT = Path(__file__).resolve().parents[1]


def manual_graph():
    """Specify u_tt = a Δu - bu using only node rows, ports and roots."""
    context = GraphContext(("t", "x"), (("q0", ()), ("q1", ())))
    target = StructuralGraph.empty(context, 8, 1)
    rows = (
        ("field", dict(shape=(), axes=(0, 1)), ()),
        ("differentiate", dict(axes=(0,), size=2), (0,)),
        ("parameter", dict(shape=(), axes=()), ()),
        ("laplacian", dict(axes=(1,)), (0,)),
        ("multiply", {}, (2, 3)),
        ("parameter", dict(shape=(), axes=()), ()),
        ("multiply", {}, (5, 0)),
        ("subtract", {}, (4, 6)),
    )
    vocabularies = context.vocabularies
    for slot, (kind, attrs, sources) in enumerate(rows):
        for key, value in dict(type=kind, **attrs).items():
            target.nodes[key][slot] = vocabularies[key].index(value)
        for port, source in enumerate(sources):
            target.z[source, slot, port] = True
    target.roots[0] = (1, 7)
    target.bindings[0] = 0
    return target


class StructuralDecodingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        groups = PROJECT / "dataset" / "primary_v1" / "trusted"
        cls.stored = {}
        for path in sorted(groups.glob("*/private.json")):
            for row in json.loads(path.read_text())["truth"]:
                key = json.dumps(
                    (row["graph"], row["field_bindings"]), sort_keys=True
                )
                cls.stored.setdefault(
                    key, (row["graph"], row["field_bindings"])
                )

    def assert_same_dag(self, source, decoded):
        """Compare node records and ports through a bijection of rooted IDs."""
        forward = {}
        backward = {}

        def compare(old, new):
            if old in forward or new in backward:
                self.assertEqual(forward.get(old), new)
                self.assertEqual(backward.get(new), old)
                return
            forward[old] = new
            backward[new] = old
            original = source.nodes[old].to_dict()
            recovered = decoded.nodes[new].to_dict()
            original_args = original.pop("args", ())
            recovered_args = recovered.pop("args", ())
            self.assertEqual(
                json.dumps(original, sort_keys=True),
                json.dumps(recovered, sort_keys=True),
            )
            self.assertEqual(len(original_args), len(recovered_args))
            for original_id, recovered_id in zip(original_args, recovered_args):
                compare(original_id, recovered_id)

        self.assertEqual(source.coordinates, decoded.coordinates)
        self.assertEqual(len(source.equations), len(decoded.equations))
        for (left, right), (new_left, new_right) in zip(
            source.equations, decoded.equations
        ):
            compare(left, new_left)
            compare(right, new_right)
        self.assertEqual(len(forward), len(source.nodes))
        self.assertEqual(len(backward), len(decoded.nodes))
        self.assertEqual(
            {(forward[i], forward[j], port) for i, j, port in source.edges()},
            set(decoded.edges()),
        )

    def test_all_19_stored_graphs_and_bindings_round_trip(self):
        self.assertEqual(len(self.stored), 19)
        for i, (record, bindings) in enumerate(self.stored.values(), 1):
            with self.subTest(graph=i):
                graph = ExpressionDAG.from_dict(record)
                target = encode_graph(graph, bindings)
                hard = decode_graph(target)
                soft = decode_probabilities(target.to_probabilities())
                self.assert_same_dag(graph, hard.graph)
                self.assertEqual(soft.graph.to_dict(), hard.graph.to_dict())
                self.assertEqual(hard.field_bindings, bindings)
                self.assertEqual(soft.field_bindings, bindings)

    def test_reorder_and_parameter_rename_preserve_targets(self):
        def make(reverse, name):
            graph = ExpressionDAG(("x",))
            if reverse:
                coefficient = graph.symbol(name, "parameter")
            u = graph.symbol("u", depends_on=("x",))
            if not reverse:
                coefficient = graph.symbol(name, "parameter")
            square = graph.operation("multiply", u, u)
            ratio = graph.operation("divide", square, coefficient)
            graph.equation(u, ratio)
            return graph

        first = encode_graph(make(False, "alpha"))
        second = encode_graph(make(True, "arbitrary"))
        np.testing.assert_array_equal(first.z, second.z)
        np.testing.assert_array_equal(first.roots, second.roots)
        for key in first.nodes:
            np.testing.assert_array_equal(first.nodes[key], second.nodes[key])
        first.symbol_names.clear()
        second.symbol_names.clear()
        decoded = decode_probabilities(first.to_probabilities()).graph
        self.assertEqual(
            decoded.to_dict(), decode_graph(second).graph.to_dict()
        )
        self.assertEqual(decoded.nodes[1].args, (0, 0))
        self.assertEqual(decoded.nodes[3].args, (1, 2))

    def test_manual_graph_with_anonymous_symbols_and_binding(self):
        target = manual_graph()
        hard = decode_graph(target)
        soft = decode_probabilities(target.to_probabilities())
        self.assertEqual(soft.graph.to_dict(), hard.graph.to_dict())
        self.assertEqual(soft.field_bindings, {"q0": "field_0"})
        g = hard.graph
        self.assertEqual(g.equations, [(1, 7)])
        self.assertEqual(g.nodes[1].attrs, {"axis": "t", "order": 2})
        self.assertEqual(g.nodes[3].attrs, {"axes": ["x"]})
        self.assertEqual(g.nodes[7].args, (4, 6))
        self.assertEqual(g.nodes[6].args, (5, 0))
        self.assertEqual(g.parameters, ("parameter_2", "parameter_5"))

    def test_invalid_probability_distribution_or_winner(self):
        target = manual_graph()
        for case, pattern in (
            ("count tie", "tied maximum"),
            ("port tie with no edge", "tied maximum"),
            ("excess port mass", "unit mass"),
            ("negative port mass", "nonnegative"),
            ("NaN", "normalized"),
            ("future operand", "precede"),
            ("missing operand", "subtract.*equal shapes"),
            ("invalid root", "Equation 0"),
            ("inactive axis", "Inactive coordinate"),
            ("binding to operation", "must reference a field"),
        ):
            with self.subTest(case=case):
                prediction = target.to_probabilities(confidence=1)
                port = prediction.gamma[:, 7, 1]
                if case == "count tie":
                    prediction.node_count[:] = 0
                    prediction.node_count[[7, 8]] = 0.5
                elif case == "port tie with no edge":
                    port[6] = 0.5
                elif case == "excess port mass":
                    port[4] = 0.2
                elif case == "negative port mass":
                    port[4] = -0.2
                elif case == "NaN":
                    prediction.nodes["type"][0, 0] = np.nan
                elif case == "future operand":
                    port[6], port[7] = 0, 1
                elif case == "missing operand":
                    port[:] = 0
                elif case == "invalid root":
                    prediction.roots[0, 0, [1, 12]] = [0, 1]
                elif case == "inactive axis":
                    axes = target.context.vocabularies["axes"]
                    prediction.nodes["axes"][
                        1, [axes.index((0,)), axes.index((3,))]
                    ] = [0, 1]
                else:
                    prediction.bindings[0, [0, 7]] = [0, 1]
                with self.assertRaisesRegex(ValueError, pattern):
                    decode_probabilities(prediction)

    def test_unique_near_tie_uses_higher_probability(self):
        prediction = manual_graph().to_probabilities(confidence=1)
        probability = prediction.gamma[:, 7, 1]
        probability[6], probability[0] = 0.49, 0.51
        self.assertEqual(
            decode_probabilities(prediction).graph.nodes[7].args, (4, 0)
        )

    def test_invalid_hard_structure(self):
        target = manual_graph()
        for case, pattern in (
            ("nonbinary", "binary"),
            ("port collision", "one source per"),
            ("port hole", "consecutive"),
            ("matrix subtraction", "equal shapes"),
            ("inconsistent symbol", "Conflicting declaration"),
            ("bad binding shape", "Field binding shape mismatch"),
            ("extra root", "Inactive equation"),
            ("bad node type", "Invalid node type"),
        ):
            with self.subTest(case=case):
                bad = copy.deepcopy(target)
                if case == "nonbinary":
                    bad.z = bad.z.astype(int)
                    bad.z[0, 1, 0] = 2
                elif case == "port collision":
                    bad.z[0, 7, 0] = True
                elif case == "port hole":
                    bad.z[6, 7, 1], bad.z[6, 7, 2] = False, True
                elif case == "matrix subtraction":
                    bad.nodes["shape"][5] = bad.context.vocabularies[
                        "shape"
                    ].index((2, 2))
                    bad.nodes["type"][6] = bad.context.vocabularies[
                        "type"
                    ].index("scale")
                    bad.z[5, 6, 0], bad.z[0, 6, 1] = False, False
                    bad.z[2, 6, 0], bad.z[5, 6, 1] = True, True
                elif case == "inconsistent symbol":
                    bad.symbol_names = {0: "u", 2: "u"}
                elif case == "bad binding shape":
                    bad.context = GraphContext(
                        bad.context.coordinates, (("q0", (2,)), ("q1", None))
                    )
                elif case == "extra root":
                    bad.roots[1] = [1, 7]
                else:
                    bad.nodes["type"][0] = 100
                with self.assertRaisesRegex(ValueError, pattern):
                    decode_graph(bad)

    def test_variable_unused_declaration_and_custom_literals(self):
        graph = ExpressionDAG(("t",))
        time = graph.symbol("t", "variable")
        graph.symbol("unused", "parameter")
        constant = graph.constant("5/7")
        graph.equation(time, constant)
        with self.assertRaisesRegex(ValueError, "outside vocabulary"):
            encode_graph(graph)
        context = GraphContext(("t",), (("q0", ()),), literals=("5/7",))
        target = encode_graph(graph, context=context)
        result = decode_probabilities(target.to_probabilities())
        self.assertEqual(result.graph.nodes[2].name, "unused")
        self.assertEqual(result.graph.nodes[0].kind, "variable")
        self.assertEqual(result.graph.nodes[1].value, "5/7")
        self.assertEqual(result.field_bindings, {})
        self.assertEqual(target.bindings.tolist(), [NO_NODE])

    def test_codec_import_and_execution_without_catalogue(self):
        script = """
import runpy
import sys
import unittest
from importlib.abc import MetaPathFinder

class NoCatalogue(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('src.physics', 'src.forecasting.full',
                                'src.forecasting.scalar')):
            raise AssertionError(f'Catalogue dependency: {fullname}')

sys.meta_path.insert(0, NoCatalogue())
case = runpy.run_path('tests/test_structural_decoding.py')['StructuralDecodingTest']
result = unittest.TextTestRunner().run(unittest.TestSuite([
    case('test_all_19_stored_graphs_and_bindings_round_trip'),
    case('test_manual_graph_with_anonymous_symbols_and_binding'),
]))
sys.exit(not result.wasSuccessful())
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
