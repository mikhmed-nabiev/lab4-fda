import json
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.forecasting.full.data import features
from src.forecasting.full.experiment import (
    SharedPDE,
    evidence,
    laplace,
    probabilities,
)
from src.forecasting.full.fit import fit_candidates
from src.forecasting.full.grammar import (
    CHOICES,
    COHORTS,
    GRAPHS,
    acquisition,
    label,
)
from src.graph import ExpressionDAG
from src.observations import Observation


class FullCollectionTests(unittest.TestCase):
    def observations(self):
        root = Path(__file__).resolve().parents[1] / "dataset/primary_v1"
        seen = set()
        for s in json.loads((root / "private_reservation.json").read_text())[
            "groups"
        ]:
            c = s["cohort"]
            p = root / "trusted" / s["group"]
            if (
                s["partition"] != "train"
                or c in seen
                or not (p / "public.json").exists()
            ):
                continue
            seen.add(c)
            o = Observation.from_dict(
                json.loads((p / "public.json").read_text())["observations"][0]
            )
            t = json.loads((p / "private.json").read_text())["truth"]
            yield c, o, t

    def test_grammar_and_domains(self):
        self.assertEqual(sum(map(len, GRAPHS.values())), 19)
        for c, o, t in self.observations():
            self.assertEqual(acquisition(o), c)
            self.assertEqual(
                set(label(c, ExpressionDAG.from_dict(z["graph"])) for z in t),
                set(range(len(CHOICES[c]))),
            )
            x, m = features(o, c)
            self.assertEqual(x.shape[0], 54)
            self.assertTrue(np.isfinite(x).all())
            self.assertGreater(m.sum(), 0)
            for g in GRAPHS[c]:
                g.validate()

    def test_boundary_and_shared_dynamics(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        for shape in ((8,), (6, 6), (4, 4, 4)):
            h = torch.randn(2, 8, *shape)
            m = torch.ones(2, 1, *shape)
            m.flatten(2)[:, :, 3] = 0
            self.assertTrue(
                torch.allclose(
                    laplace(h, m).flatten(2).sum(-1),
                    torch.zeros(2, 8),
                    atol=1e-5,
                )
            )
            self.assertEqual(laplace(torch.ones_like(h), m).abs().max(), 0)
            a = SharedPDE(0.2)
            b = SharedPDE(0.0)
            b.load_state_dict(a.state_dict())
            x = torch.randn(2, 54, *shape)
            p = torch.randn(2, 36)
            logits, _, _ = a(x, m[:, 0], p)
            r, _, _ = b(x, m[:, 0], p)
            self.assertFalse(torch.allclose(logits, r))
            logits.square().mean().backward()
            self.assertTrue(torch.isfinite(a.force.weight.grad).all())
            for c in COHORTS:
                self.assertTrue(
                    torch.allclose(
                        probabilities(logits, c).sum(-1), torch.ones(2, 8)
                    )
                )

    def test_public_fit_smoke(self):
        for c, o, _ in self.observations():
            fs, _ = fit_candidates(o, c)
            self.assertEqual(len(fs), len(CHOICES[c]))
            self.assertTrue(any(f.success for f in fs), c)
            a, b, d, _ = evidence(c, [asdict(f) for f in fs])
            self.assertTrue(
                np.isfinite(a).all()
                and np.isfinite(b).all()
                and np.isfinite(d).all()
            )
            if c == "plate":
                self.assertTrue(all(f.error is None for f in fs))
            else:
                self.assertTrue(any(f.error is not None for f in fs), c)
