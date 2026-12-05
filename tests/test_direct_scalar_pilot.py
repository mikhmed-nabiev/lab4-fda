"""Regression checks for the scalar pilot's direct tensors and public boundary."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from src.forecasting.pilot.data import _targets, graph_key
from src.forecasting.pilot.decoding import decode_constrained
from src.forecasting.pilot.evaluation import compare
from src.forecasting.pilot.model import SLOTS, DirectGraphPDE
from src.forecasting.pilot.training import objective
from src.forecasting.structure import (
    DecodedGraph,
    GraphContext,
    decode_probabilities,
    encode_graph,
)
from src.graph import ExpressionDAG

PROJECT = Path(__file__).resolve().parents[1]


def fixture():
    graph = ExpressionDAG(("time", "x", "y"))
    u = graph.symbol("u", depends_on=("time", "x", "y"))
    d = graph.operation("differentiate", u, axis="time", order=1)
    graph.equation(u, d)
    context = GraphContext(graph.coordinates, (("public_id", ()),))
    encoded = encode_graph(graph, {"public_id": "u"}, context=context)
    return graph, context, encoded


class DirectScalarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_shared_models_predict_all_heads_and_backpropagate(self):
        _, context, encoded = fixture()
        target = {
            key: torch.as_tensor(np.stack([value, value])).long()
            for key, value in _targets(encoded).items()
        }
        grid = torch.ones(2, 54, 12, 12)
        mask = torch.ones(2, 12, 12)
        mask[:, 0] = 0
        pde, ode = DirectGraphPDE(), DirectGraphPDE(0.0)
        self.assertEqual(
            {name: p.shape for name, p in pde.named_parameters()},
            {name: p.shape for name, p in ode.named_parameters()},
        )
        for model in (pde, ode):
            logits, states = model(grid, mask, retain_states=True)
            self.assertEqual(len(states), 8)
            self.assertEqual(states[0].shape, (2, 8, 12, 12))
            self.assertTrue((states[-1][:, :, 0] == 0).all())
            self.assertEqual(logits.node_count.shape, (2, 8, SLOTS))
            self.assertEqual(logits.operands.shape, (2, 8, SLOTS, 8, SLOTS + 1))
            self.assertEqual(logits.roots.shape, (2, 8, 8, 2, SLOTS))
            self.assertEqual(logits.bindings.shape, (2, 8, 1, SLOTS + 1))
            self.assertEqual(logits.equation_count.shape, (2, 8, 8))
            prediction = logits.probabilities(0, 0, context)
            self.assertEqual(prediction.gamma.shape, (64, 64, 8))
            self.assertTrue((prediction.gamma[1:, 1, :] == 0).all())
            logits.operands.retain_grad()
            logits.roots.retain_grad()
            loss = objective(logits, target, [(0, 1)])
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertGreater(
                model.encoder[0].weight.grad.abs().sum().item(), 0
            )
            self.assertGreater(
                model.reaction[0].weight.grad.abs().sum().item(), 0
            )
            self.assertTrue((logits.operands.grad[:, :, 2:] == 0).all())
            self.assertTrue((logits.operands.grad[:, :, :1] == 0).all())
            self.assertGreater(
                logits.operands.grad[:, 0, 1, 0].abs().sum().item(), 0
            )
            self.assertGreater(
                logits.operands.grad[:, -1, 1, 1].abs().sum().item(), 0
            )
            self.assertTrue((logits.roots.grad[:, :, 1:] == 0).all())

    def test_constraints_change_local_winners_without_catalogue(self):
        graph, context, encoded = fixture()
        prediction = encoded.to_probabilities()
        axis = context.vocabularies["axes"].index((3,))
        prediction.nodes["axes"][1] *= 0.2
        prediction.nodes["axes"][1, axis] += 0.8
        prediction.roots[0, 1] *= 0.2
        prediction.roots[0, 1, 7] += 0.8
        prediction.bindings[0] *= 0.2
        prediction.bindings[0, 1] += 0.8
        prediction.gamma[:, 1, 3] = 0
        prediction.gamma[0, 1, 3] = 0.75
        with self.assertRaises(ValueError):
            decode_probabilities(prediction)
        result = decode_constrained(prediction)
        self.assertEqual(graph_key(result.graph), graph_key(graph))
        self.assertEqual(result.field_bindings, {"public_id": "u"})

    def test_rejected_prediction_has_no_partial_credit(self):
        graph, context, _ = fixture()
        truth = DecodedGraph(graph, {"public_id": "u"})
        result = compare(truth, None, context)
        np.testing.assert_array_equal(result["node"], [0, 0, 2])
        np.testing.assert_array_equal(result["edge"], [0, 0, 1])
        np.testing.assert_array_equal(result["root"], [0, 2])
        np.testing.assert_array_equal(result["root_pair"], [0, 1])

    def test_public_inference_imports_no_catalogue_or_physics_constructors(
        self,
    ):
        root = PROJECT / "dataset/primary_v1"
        groups = json.loads((root / "private_reservation.json").read_text())[
            "groups"
        ]
        group = next(
            row["group"] for row in groups if row["cohort"] == "scalar"
        )
        public = root / "trusted" / group / "public.json"
        script = """
import json
import sys
from importlib.abc import MetaPathFinder

class NoCatalogue(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ('src.physics', 'src.forecasting.full.grammar',
                   'src.forecasting.scalar', 'src.forecasting.full.fit')
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError(f'Unexpected import: {fullname}')

sys.meta_path.insert(0, NoCatalogue())
import torch
from src.forecasting.pilot.model import DirectGraphPDE, forecast_observation
from src.observations import Observation

torch.set_num_threads(1)
with open(sys.argv[1]) as file:
    obs = Observation.from_dict(json.load(file)['observations'][0])
result, hidden = forecast_observation(
    DirectGraphPDE(), {'mean': torch.zeros(1), 'sd': torch.ones(1)},
    obs, retain_states=True,
)
assert len(result) == len(hidden) == 8
assert all(not step.symbol_names for step in result)
assert result[0].context.quantities == ((obs.blocks[0].quantity_id, ()),)
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(public)],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
