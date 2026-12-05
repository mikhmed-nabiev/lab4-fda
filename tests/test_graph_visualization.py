"""Mathematical labels and graph topology are tested independently of fits."""

import unittest
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.forecasting.full.grammar import GRAPHS
from src.forecasting.full.visualization import draw_graph
from src.graph import ExpressionDAG
from src.graph_labels import format_node_label


class GraphVisualizationTests(unittest.TestCase):
    def test_all_collection_labels_render(self):
        parser = MathTextParser("path")
        font = FontProperties(size=12, math_fontfamily="stix")
        for graphs in GRAPHS.values():
            for graph in graphs:
                for node in graph.nodes:
                    label = format_node_label(node)
                    for line in label.splitlines():
                        self.assertTrue(line.startswith("$"))
                        self.assertTrue(line.endswith("$"))
                        parser.parse(line, dpi=72, prop=font)

    def test_mathematical_attributes(self):
        graph = ExpressionDAG(("t", "x", "y", "z"))
        u = graph.symbol("u", shape=(3,), depends_on=graph.coordinates)
        self.assertEqual(format_node_label(graph.nodes[u]), r"$\mathbf{u}$")
        gamma = graph.symbol("gamma", "parameter")
        self.assertEqual(format_node_label(graph.nodes[gamma]), r"$\gamma$")
        dt = graph.operation("differentiate", u, axis="t", order=3)
        self.assertEqual(
            format_node_label(graph.nodes[dt]), r"$\partial_{t}^{3}$"
        )
        curl = graph.operation("curl", u, axes=("x", "y", "z"))
        self.assertEqual(
            format_node_label(graph.nodes[curl]), r"$\nabla_{x,y,z}\!\times$"
        )
        parser = MathTextParser("path")
        for op in ("cos", "exp"):
            scalar = graph.symbol("a")
            index = graph.operation(op, scalar)
            parser.parse(format_node_label(graph.nodes[index]))
        order = graph.symbol("alpha", "parameter")
        for family, abbreviation in (
            ("grunwald_letnikov", "GL"),
            ("caputo", "C"),
            ("riemann_liouville", "RL"),
        ):
            index = graph.operation(
                "fractional_differentiate",
                u,
                order,
                axis="t",
                family=family,
                lower_terminal=0.5,
                history="zero",
            )
            label = format_node_label(graph.nodes[index])
            self.assertIn(rf"\mathrm{{{abbreviation}}}", label)
            self.assertIn("0.5", label)
            self.assertIn("$H=0$", label)
            for line in label.splitlines():
                parser.parse(line)

    def test_draw_preserves_nodes_ordered_ports_and_roots(self):
        graph = ExpressionDAG(("t",))
        u = graph.symbol("u", depends_on=("t",))
        repeated = graph.operation("multiply", u, u)
        graph.equation(repeated, u)
        graph.equation(u, repeated)
        before = graph.to_dict()
        fig, ax = plt.subplots(figsize=(7, 4))
        try:
            draw_graph(ax, graph)
            fig.canvas.draw()
            self.assertEqual(before, graph.to_dict())
            self.assertEqual(
                sum(isinstance(patch, FancyBboxPatch) for patch in ax.patches),
                len(graph.nodes) + len(graph.equations),
            )
            self.assertEqual(
                sum(isinstance(patch, FancyArrowPatch) for patch in ax.patches),
                len(graph.edges()) + 2 * len(graph.equations),
            )
            labels = Counter(text.get_text() for text in ax.texts)
            self.assertEqual(labels["$1$"], 1)
            self.assertEqual(labels["$2$"], 1)
            self.assertEqual(labels["$L$"], 2)
            self.assertEqual(labels["$R$"], 2)
            self.assertEqual(labels["$=_{1}$"], 1)
            self.assertEqual(labels["$=_{2}$"], 1)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
