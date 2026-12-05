"""Protect the masked finite-candidate objective and its training boundary."""

import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_graph_dependent_fitting import manufactured

from src.forecasting.physical.scalar import fitting_cut
from src.forecasting.pilot.candidate_supervision import expected_costs
from src.forecasting.pilot.final_training import (
    _training_groups,
    cache_summary,
    local_candidates,
    set_costs,
)
from src.forecasting.structure import GraphContext


class FinalTrainingTests(unittest.TestCase):
    def test_masked_costs_give_excluded_candidates_no_gradient(self):
        losses = torch.tensor([[1.0], [0.6], [0.0]], requires_grad=True)
        costs = torch.tensor(
            [
                [0.8, float("nan")],
                [0.1, float("nan")],
                [float("nan"), float("nan")],
            ],
            requires_grad=True,
        )
        with patch(
            "src.forecasting.pilot.candidate_supervision.structural_loss",
            return_value=losses,
        ):
            expected = expected_costs(None, {}, [3], costs)
        torch.testing.assert_close(
            expected[0, 0], (-losses[:2, 0] / 0.25).softmax(0) @ costs[:2, 0]
        )
        self.assertEqual(expected[0, 1].item(), 0)
        expected.sum().backward()
        self.assertEqual(losses.grad[2].item(), 0)
        self.assertNotEqual(losses.grad[0].item(), 0)
        self.assertIsNone(costs.grad)

    def test_cost_masks_and_conflicting_judgment(self):
        entries = [
            dict(score_kind="dynamic_forward", inner_score=v)
            for v in (0.2, 0.1, None, None)
        ]
        entries[0]["fit_status"] = entries[1]["fit_status"] = "ok"
        entries[2]["fit_status"] = "unsupported_graph"
        entries[3]["fit_status"] = "numerical_failure"
        edge = dict(full=0, reduced=1, decision="retain")
        undecided = dict(full=0, reduced=2, decision="uncertain")
        self.assertEqual(set_costs(entries, [edge, undecided]), (2, 1))
        report = cache_summary(
            {
                "observations": {
                    "training-example": {
                        "cohort": "scalar",
                        "candidates": entries,
                        "supported": 2,
                        "decisive": 1,
                    }
                }
            }
        )
        self.assertEqual(report["all"]["contrasts"]["physical_cost"], 1)
        json.dumps(report, allow_nan=False)
        self.assertGreater(
            entries[0]["physical_cost"], entries[1]["physical_cost"]
        )
        self.assertEqual(
            [e["criterion_cost"] for e in entries], [0.0, 1.0, None, None]
        )
        self.assertEqual(
            [e["physical_cost"] for e in entries[2:]], [None, None]
        )
        self.assertEqual(
            set_costs(
                entries, [edge, undecided, edge | {"decision": "remove"}]
            ),
            (2, 0),
        )
        self.assertTrue(all(e["criterion_cost"] is None for e in entries))

    def test_training_group_guard(self):
        with self.assertRaisesRegex(ValueError, "only frozen training groups"):
            _training_groups(
                {"scalar": SimpleNamespace(group_ids=["evaluation-group"])}
            )

    def test_candidate_evidence_ignores_the_outer_suffix(self):
        obs, g, b = manufactured(b=0)
        block = obs.blocks[0]
        obs = replace(
            obs,
            supports={"s0": obs.supports[block.support]},
            blocks=[replace(block, support="s0")],
        )
        context = GraphContext(g.coordinates, (("measured", ()),))
        seeds = [("truth", g, b), ("pde_raw", g, b)]
        record = local_candidates(obs, "scalar", context, seeds)
        self.assertEqual(
            record["candidates"][0]["sources"], ["truth", "pde_raw"]
        )
        self.assertTrue(
            any(
                c["sources"] == ["zero_restriction"]
                for c in record["candidates"]
            )
        )
        values = obs.blocks[0].values.copy()
        values[fitting_cut(len(values)) :] += 11.0
        other = replace(obs, blocks=[replace(obs.blocks[0], values=values)])
        self.assertEqual(
            record, local_candidates(other, "scalar", context, seeds)
        )


if __name__ == "__main__":
    unittest.main()
