"""Check the fixed costs, training boundary and compatibility gradients."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from test_graph_dependent_fitting import manufactured

from src.forecasting.physical.criterion import assess_graph
from src.forecasting.physical.scalar import GraphFit, fitting_cut
from src.forecasting.pilot.candidate_supervision import (
    CandidateObjective,
    _criterion_costs,
    _local_candidates,
    _packed,
    _physical_status,
    _training_observations,
    cache_summary,
    expected_costs,
)
from src.forecasting.pilot.model import DirectGraphPDE
from src.forecasting.pilot.training import structural_loss
from src.forecasting.structure import DecodedGraph, GraphContext

ROOT = Path(__file__).resolve().parents[1] / "dataset/primary_v1"


def _candidates():
    observation, graph, binding = manufactured(b=0)
    context = GraphContext(graph.coordinates, (("measured", ()),))
    reduced = assess_graph(observation, graph, binding).graph
    return (
        observation,
        context,
        (DecodedGraph(graph, binding), DecodedGraph(reduced, binding)),
    )


class PhysicalTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_evidence_penalizes_only_disfavored_endpoint(self):
        comparisons = [
            {"full": 0, "reduced": 1, "decision": "retain"},
            {"full": 0, "reduced": 1, "decision": "retain"},
            {"full": 0, "reduced": 2, "decision": "remove"},
            {"full": 1, "reduced": 2, "decision": "uncertain"},
            {"full": 1, "reduced": None, "decision": "uncertain"},
        ]
        costs, evidence = _criterion_costs(3, comparisons)
        self.assertEqual(costs, [0.5, 0.5, 0.0])
        self.assertEqual(
            evidence,
            {"supported": 3, "decisive": 2, "uncertain_or_conflicting": 1},
        )
        costs, _ = _criterion_costs(
            3, [comparisons[0], comparisons[0] | {"decision": "remove"}]
        )
        self.assertEqual(costs, [0.0, 0.0, 0.0])

    def test_failure_cost_and_serializable_counts(self):
        self.assertEqual(
            _physical_status(GraphFit("rank_deficient"))["physical_cost"], 1
        )
        self.assertEqual(_physical_status(None)["physical_cost"], 1)
        fit = GraphFit("ok", forward_status="ok", suffix_forward_nmse=0.05)
        self.assertGreater(_physical_status(fit)["physical_cost"], 0)
        self.assertLess(_physical_status(fit)["physical_cost"], 1)
        obs, context, (original, _) = _candidates()
        row = _local_candidates(obs, context, [("truth", original)])
        row["frozen_decode_errors"] = {}
        report = cache_summary({"observations": {obs.id: row}, "seconds": 0.0})
        self.assertIsInstance(json.dumps(report, allow_nan=False), str)

    def test_cache_deduplicates_and_ignores_reserved_suffix(self):
        obs, context, (original, reduced) = _candidates()
        seeds = [
            ("truth", original),
            ("frozen_raw", original),
            ("frozen_constrained", reduced),
        ]
        original_rows = _local_candidates(obs, context, seeds)
        self.assertEqual(len(original_rows["assessments"]), 2)
        self.assertEqual(
            original_rows["candidates"][0]["sources"], ["truth", "frozen_raw"]
        )
        self.assertIn(
            "zero_restriction", original_rows["candidates"][1]["sources"]
        )
        block = obs.blocks[0]
        values = block.values.copy()
        values[fitting_cut(len(values)) :] += 5
        changed = replace(obs, blocks=[replace(block, values=values)])
        self.assertEqual(
            _local_candidates(changed, context, seeds), original_rows
        )

    def test_training_cache_rejects_nontraining_groups(self):
        groups = json.loads((ROOT / "private_reservation.json").read_text())[
            "groups"
        ]
        validation = next(
            g
            for g in groups
            if g["partition"] == "validation" and g["cohort"] == "scalar"
        )
        with self.assertRaisesRegex(ValueError, "training groups"):
            _training_observations(
                ROOT, SimpleNamespace(group_ids=[validation["group"]])
            )

    def test_per_candidate_ce_matches_separate_structural_ce(self):
        _, context, candidates = _candidates()
        targets = [
            _packed(c.graph, c.field_bindings, context) for c in candidates
        ]
        packed = {
            key: torch.from_numpy(np.stack([t[key] for t in targets])).long()
            for key in targets[0]
        }
        model = DirectGraphPDE()
        grid = torch.zeros(2, 54, 12, 12)
        mask = torch.ones(2, 12, 12)
        logits, _ = model(grid, mask)
        all_scores = structural_loss(logits, packed, per_row=True)
        for i in range(len(targets)):
            single, _ = model(grid[i : i + 1], mask[i : i + 1])
            result = structural_loss(
                single, {key: t[i : i + 1] for key, t in packed.items()}
            )
            torch.testing.assert_close(all_scores[i], result)

        costs = torch.tensor([[0.1, 0.0], [1.0, 1.0]], requires_grad=True)
        both = expected_costs(logits, packed, [2], costs)
        torch.testing.assert_close(
            both[0],
            ((-all_scores[:, -1] / 0.25).softmax(0)[:, None] * costs).sum(0),
        )
        both.sum().backward()
        self.assertIsNone(costs.grad)
        self.assertGreater(model.node_count.weight.grad.abs().sum(), 0)
        self.assertGreater(model.encoder[0].bias.grad.abs().sum(), 0)

    def test_singleton_has_no_comparative_gradient(self):
        obs, context, (original, _) = _candidates()
        model = DirectGraphPDE()
        logits, _ = model(torch.zeros(1, 54, 12, 12), torch.ones(1, 12, 12))
        packed = {
            key: torch.from_numpy(np.asarray(value)[None]).long()
            for key, value in _packed(
                original.graph, original.field_bindings, context
            ).items()
        }
        fixed = torch.tensor([[0.1, 0.7]], requires_grad=True)
        result = expected_costs(logits, packed, [1], fixed)
        torch.testing.assert_close(result, fixed)
        result.sum().backward()
        self.assertIsNone(fixed.grad)
        self.assertEqual(model.node_count.weight.grad.abs().sum(), 0)
        only_graph = {
            "graph": original.graph.to_dict(),
            "bindings": original.field_bindings,
        }
        cache = {"observations": {obs.id: {"candidates": [only_graph]}}}
        objective = CandidateObjective(
            cache, SimpleNamespace(ids=[obs.id], contexts=[context])
        )
        self.assertEqual(objective(logits, [0]).item(), 0)


if __name__ == "__main__":
    unittest.main()
