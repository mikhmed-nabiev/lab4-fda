"""Regression checks for scalar graph grammar, PDE, fitting and isolation."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.forecasting.scalar.fit import ModalData, retention
from src.forecasting.scalar.forecast import (
    CHOICES,
    Forecaster,
    distribution,
    feature_maps,
    forecast_trajectory,
    laplace_neumann,
    reconstruct_graph,
    target,
)
from src.graph import ExpressionDAG
from src.observations import Observation


class ScalarTests(unittest.TestCase):
    def test_grammar(self):
        for order, loss in CHOICES:
            graph = reconstruct_graph(order, loss)
            graph.validate()
            self.assertEqual(target(graph), (order - 1, int(loss)))
        self.assertEqual(
            [len(reconstruct_graph(*c).nodes) for c in CHOICES], [5, 8, 7, 11]
        )

    def test_neumann(self):
        x = torch.randn(2, 8, 9, 9)
        self.assertTrue(
            torch.allclose(
                laplace_neumann(x).sum((2, 3)), torch.zeros(2, 8), atol=1e-5
            )
        )
        self.assertEqual(
            laplace_neumann(torch.ones_like(x)).abs().max().item(), 0.0
        )
        z = x + 0.1 * laplace_neumann(x)
        self.assertLessEqual(z.abs().max(), x.abs().max())

    def test_differentiable_pde(self):
        torch.manual_seed(1)
        torch.set_num_threads(2)
        pde = Forecaster()
        ode = Forecaster(diffusivity=0.0)
        ode.load_state_dict(pde.state_dict())
        x = torch.randn(2, 24, 8, 8)
        a, h = pde(x, True)
        b = ode(x)
        self.assertEqual(tuple(a.shape), (2, 8, 2))
        self.assertGreater((a - b).abs().max().item(), 1e-7)
        self.assertTrue(
            torch.allclose(distribution(a).sum(-1), torch.ones(2, 8))
        )
        a.square().mean().backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in pde.parameters()
            )
        )

    def test_public_fitting(self):
        root = Path(__file__).resolve().parents[1] / "dataset/primary_v1"
        slots = json.loads((root / "private_reservation.json").read_text())[
            "groups"
        ]
        path = next(
            root / "trusted" / s["group"]
            for s in slots
            if s["cohort"] == "scalar"
            and s["partition"] == "train"
            and (root / "trusted" / s["group"] / "public.json").exists()
        )
        public = json.loads((path / "public.json").read_text())
        truth = json.loads((path / "private.json").read_text())["truth"]
        for item in truth:
            target(ExpressionDAG.from_dict(item["graph"]))
        obs = Observation.from_dict(public["observations"][0])
        modal = ModalData(obs)
        self.assertEqual(feature_maps(modal).shape, (24, 12, 12))
        full, reduced = modal.fit(1, True), modal.fit(1, False)
        self.assertEqual(full.prediction.shape, modal.values.shape)
        self.assertTrue(np.isfinite(full.error))
        self.assertIn(retention(full, reduced), ("keep", "remove", "uncertain"))
        # No private label, parameter, mode or pair is passed to forecasting.
        trajectory, states, _ = forecast_trajectory(
            Forecaster(steps=2),
            obs,
            np.zeros((24, 1, 1), np.float32),
            np.ones((24, 1, 1), np.float32),
        )
        self.assertEqual(len(trajectory), 2)
        for row in trajectory:
            row["graph"].validate()

    def test_retention_uncertainty_and_veto(self):
        reduced = SimpleNamespace(success=True, error=0.02)
        full = SimpleNamespace(
            success=True, error=0.02, z=np.nan, rank=1, parameters=[0.1, 0.0]
        )
        self.assertEqual(retention(full, reduced), "uncertain")
        full.rank = 2
        full.z = 0.5
        self.assertEqual(retention(full, reduced), "remove")
        full.z = 3.0
        self.assertEqual(retention(full, reduced), "keep")
        full.z = 0.5
        reduced.error = 0.1
        self.assertEqual(retention(full, reduced), "keep")
