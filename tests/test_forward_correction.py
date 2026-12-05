"""Regression tests for the strictly observation-first inference boundary."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.forecasting.full.data import load_observation
from src.forecasting.full.fit import Fit
from src.forecasting.full.forecast import load_forecaster
from src.forecasting.full.forward import (
    forecast_structure,
    run_forecast,
)
from src.forecasting.full.grammar import CHOICES
from src.forecasting.full.local_criteria import LocalFits

BASE = Path(__file__).resolve().parents[1]
OLD = BASE / ".archive/results/full_collection_v1"
NEW = BASE / ".archive/results/forward_correction_v1"


def simulated_fit(observation, cohort, bits, warm=None):
    """A unit-test-only successful fit with a supported damping parameter."""
    return Fit(
        parameters={"c": 1.0, "gamma": 0.2} if bits[1] else {"c": 1.0},
        sd={"gamma": 0.02} if bits[1] else {},
        error=0.001 if bits[1] else 0.1,
        condition=10,
        rank=2,
        success=True,
    )


class ForwardCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model, cls.norm = load_forecaster(OLD)
        row = next(
            row
            for row in json.loads((OLD / "train.json").read_text())["rows"]
            if row["cohort"] == "scalar"
        )
        cls.obs = load_observation(
            BASE / "dataset/primary_v1", row["group"], row["id"]
        )

    def test_structure_forecast_never_fits(self):
        self.assertFalse(self.model.use_evidence)
        with (
            patch(
                "src.forecasting.full.local_criteria.fit_candidate",
                side_effect=AssertionError("fit before graph"),
            ),
            patch(
                "src.forecasting.full.fit.fit_candidates",
                side_effect=AssertionError("exhaustive fit"),
            ),
        ):
            result = forecast_structure(self.model, self.obs, self.norm)
        self.assertEqual(result["probabilities"].shape, (8, 4))
        np.testing.assert_allclose(
            result["probabilities"].sum(-1), 1, atol=1e-6
        )

    def test_local_reduction_not_exhaustive_and_absence_unknown(self):
        ledger = LocalFits(self.obs, "scalar")
        with patch(
            "src.forecasting.full.local_criteria.fit_candidate",
            side_effect=simulated_fit,
        ) as fit:
            base = ledger.assess(0, "final")
            self.assertEqual(
                base["decisions"], {0: "not_evaluated", 1: "not_evaluated"}
            )
            self.assertEqual(fit.call_count, 1)
        ledger = LocalFits(self.obs, "scalar")
        with patch(
            "src.forecasting.full.local_criteria.fit_candidate",
            side_effect=simulated_fit,
        ) as fit:
            diagnosis = ledger.assess(3, "checkpoint")
            self.assertEqual(fit.call_count, 3)
            self.assertEqual(set(ledger.fits), {1, 2, 3})
            self.assertEqual(diagnosis["decisions"][1], "keep")
            ledger.assess(3, "final")
            self.assertEqual(fit.call_count, 3)
            # No candidate with both mechanisms absent was searched.
            self.assertNotIn(0, ledger.fits)

    def test_primary_fit_after_evolution_and_feedback_prefix(self):
        completed = False
        original = self.model.forward

        def forward(*args, **kwargs):
            nonlocal completed
            result = original(*args, **kwargs)
            completed = True
            return result

        def fit_after_forecast(*args, **kwargs):
            self.assertTrue(completed)
            return simulated_fit(*args, **kwargs)

        with (
            patch.object(self.model, "forward", side_effect=forward),
            patch(
                "src.forecasting.full.local_criteria.fit_candidate",
                side_effect=fit_after_forecast,
            ),
        ):
            primary = run_forecast(self.model, self.obs, self.norm)
        self.assertEqual(set(primary["checkpoints"]), {8})
        self.assertEqual(
            len(primary["fit_calls"]),
            1 + sum(CHOICES["scalar"][primary["index"]]),
        )
        with patch(
            "src.forecasting.full.local_criteria.fit_candidate",
            side_effect=simulated_fit,
        ):
            sequential = run_forecast(
                self.model, self.obs, self.norm, sequential=True
            )
        np.testing.assert_array_equal(
            sequential["probabilities"][:4], primary["probabilities"][:4]
        )
        self.assertEqual(set(sequential["checkpoints"]), {4, 8})
        self.assertEqual(
            sequential["fit_calls"][0]["phase"], "checkpoint_forecast"
        )

    def test_committed_experiment_boundary(self):
        if not (NEW / "diagnostics.json").exists():
            self.skipTest("Forward experiment not yet evaluated")
        traces = json.loads((NEW / "trajectories.json").read_text())
        diagnostics = json.loads((NEW / "diagnostics.json").read_text())
        for key, rows in diagnostics.items():
            if key.startswith("pde_sequential/"):
                primary = key.replace("pde_sequential/", "pde_no_evidence/", 1)
                np.testing.assert_array_equal(
                    np.array(traces[key])[:, :4],
                    np.array(traces[primary])[:, :4],
                )
            else:
                self.assertTrue(
                    all(
                        call["phase"].startswith("final_")
                        for row in rows
                        for call in row["fit_calls"]
                    )
                )
            for row in rows:
                indices = [call["index"] for call in row["fit_calls"]]
                self.assertEqual(len(indices), len(set(indices)))


if __name__ == "__main__":
    unittest.main()
