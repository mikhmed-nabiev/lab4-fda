"""Constrained PDE integration tests, using reference source generators."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import sympy as sp

from src import Dataset, ExpressionDAG
from src.physics.constrained import (
    build_constrained,
    constrained_graph,
    diagnostics,
    numerical_checks,
)
from src.physics.pilots import generators


class ConstrainedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.checks = build_constrained()
        cls.obs = {o.id: o for o in cls.data.observations}
        cls.truth = {t.observation_id: t for t in cls.data.truth}

    def test_symbolic_navier_stokes(self):
        g = constrained_graph("M07")
        restored = ExpressionDAG.from_dict(json.loads(json.dumps(g.to_dict())))
        self.assertEqual(g.to_dict(), restored.to_dict())
        t, x, y = sp.symbols("t x y")
        u = sp.ImmutableMatrix(
            [sp.Function(f"u_{i}")(t, x, y) for i in range(2)]
        )
        p = sp.Function("p")(t, x, y)
        nu = sp.Symbol("nu")
        rhs = (
            nu * (u.diff(x, 2) + u.diff(y, 2))
            - u.jacobian((x, y)) * u
            - sp.ImmutableMatrix([p.diff(x), p.diff(y)])
        )
        self.assertEqual(
            restored.to_sympy(),
            [
                sp.Eq(u.diff(t), rhs, evaluate=False),
                sp.Eq(u[0].diff(x) + u[1].diff(y), 0, evaluate=False),
            ],
        )
        self.assertEqual(g.parameters, ("nu",))
        convection = next(n for n in restored.nodes if n.op == "matmul")
        self.assertEqual(restored.nodes[convection.args[0]].op, "gradient")
        self.assertEqual(restored.nodes[convection.args[1]].name, "u")

    def test_symbolic_maxwell(self):
        g = constrained_graph("M08")
        restored = ExpressionDAG.from_dict(json.loads(json.dumps(g.to_dict())))
        self.assertEqual(g.to_dict(), restored.to_dict())
        self.assertEqual(g.edges(), restored.edges())
        t, x, y, z = sp.symbols("t x y z")
        e, h = (
            sp.ImmutableMatrix(
                [sp.Function(f"{name}_{i}")(t, x, y, z) for i in range(3)]
            )
            for name in ("e", "h")
        )
        c, eps, mu = sp.symbols("c epsilon_r mu_r")

        def curl(a):
            return sp.ImmutableMatrix(
                [
                    a[2].diff(y) - a[1].diff(z),
                    a[0].diff(z) - a[2].diff(x),
                    a[1].diff(x) - a[0].diff(y),
                ]
            )

        def div(a):
            return a[0].diff(x) + a[1].diff(y) + a[2].diff(z)

        self.assertEqual(
            restored.to_sympy(),
            [
                sp.Eq(e.diff(t), c / eps * curl(h), evaluate=False),
                sp.Eq(h.diff(t), -c / mu * curl(e), evaluate=False),
                sp.Eq(div(e), 0, evaluate=False),
                sp.Eq(div(h), 0, evaluate=False),
            ],
        )
        self.assertNotIn("gamma", g.parameters)
        self.assertEqual(
            [n.attrs["axes"] for n in g.nodes if n.op == "curl"],
            [["x", "y", "z"]] * 2,
        )

    def test_matched_interventions(self):
        ivs = {i.pair_id: i for i in self.data.interventions}
        _, _, shuffle = generators()
        policies = {}
        for pair in self.data.pairs:
            before, after = self.obs[pair.reference], self.obs[pair.modified]
            bt, at, iv = (
                self.truth[before.id],
                self.truth[after.id],
                ivs[pair.id],
            )
            self.assertEqual(bt.graph.to_dict(), at.graph.to_dict())
            self.assertEqual(
                before.supports["s0"].to_dict(), after.supports["s0"].to_dict()
            )
            if iv.category == "parameter":
                self.assertNotEqual(
                    bt.parameters[iv.target], at.parameters[iv.target]
                )
                for a, b in zip(before.blocks, after.blocks):
                    np.testing.assert_allclose(
                        a.values[0], b.values[0], atol=1e-12, rtol=1e-12
                    )
                    self.assertGreater(
                        np.linalg.norm(a.values - b.values), 1e-6
                    )
            else:
                self.assertEqual(bt.parameters, at.parameters)
                self.assertEqual(iv.target, "all_observed")
                policies.setdefault(before.id, set()).add(iv.mechanism)
                rng = np.random.default_rng(iv.settings["seed"])
                if iv.mechanism == "shuffle":
                    order = shuffle(
                        np.arange(len(before.supports["s0"].coordinates[0])),
                        5,
                        rng,
                    )
                    for a, b in zip(before.blocks, after.blocks):
                        np.testing.assert_array_equal(b.values, a.values[order])
                else:
                    for a, b in zip(before.blocks, after.blocks):
                        expected = a.values + rng.normal(
                            0,
                            0.01 * np.sqrt(np.mean(a.values * a.values)),
                            a.values.shape,
                        )
                        np.testing.assert_array_equal(b.values, expected)
        self.assertEqual(
            Counter(i.category for i in ivs.values()),
            {"parameter": 3, "observation": 6},
        )
        self.assertEqual(len(policies), 3)
        self.assertTrue(
            all(v == {"add_noise", "shuffle"} for v in policies.values())
        )

    def test_constraints_and_identifiability(self):
        result = numerical_checks()
        self.assertLess(result["taylor_green_pressure_relative_error"], 1e-12)
        for case, entries in result["refinement"].items():
            self.assertLess(
                max(entries[1]["evolution_relative_residuals"]),
                0.8 * max(entries[0]["evolution_relative_residuals"]),
            )
        self.assertLess(
            result["refinement"]["taylor_green"][1]["vorticity_transport_rms"],
            1e-10,
        )
        self.assertGreater(
            result["refinement"]["multimode"][1]["vorticity_transport_rms"],
            0.05,
        )
        for check in self.checks:
            self.assertLess(max(check["divergence_relative_residuals"]), 0.005)
            self.assertLess(max(check["evolution_relative_residuals"]), 0.02)
            if check["model"] == "M07":
                self.assertLess(check["vorticity_relative_residual"], 0.005)
            else:
                self.assertLess(check["relative_energy_drift"], 1e-12)

    def test_roundtrip_public_and_private(self):
        with tempfile.TemporaryDirectory() as folder:
            self.data.save(folder)
            loaded = Dataset.load(folder)
            self.assertEqual(loaded.public_dict(), self.data.public_dict())
            self.assertEqual(loaded.private_dict(), self.data.private_dict())
            for check in self.checks:
                o = next(
                    o
                    for o in loaded.observations
                    if o.id == check["observation_id"]
                )
                truth = next(
                    t for t in loaded.truth if t.observation_id == o.id
                )
                fields = {
                    truth.field_bindings[b.quantity_id]: b.values
                    for b in o.blocks
                }
                axes = o.supports["s0"].coordinates
                metrics = diagnostics(
                    truth.model_id, fields, truth.parameters, axes
                )
                for key, value in metrics.items():
                    np.testing.assert_allclose(
                        value, check[key], rtol=1e-10, atol=1e-14
                    )
                if truth.model_id == "M07":
                    self.assertEqual(set(fields), {"u"})
                    self.assertEqual(o.blocks[0].values.shape, (21, 40, 40, 2))
                else:
                    self.assertEqual(set(fields), {"e", "h"})
                    self.assertEqual(
                        [b.values.shape for b in o.blocks],
                        [(13, 12, 12, 12, 3)] * 2,
                    )
                    self.assertEqual(
                        o.supports["s0"].units, ("s", "m", "m", "m")
                    )
            public_path = Path(folder) / "public.json"
            public = public_path.read_text()
            for key in (
                "graph",
                "parameters",
                "model_id",
                "provenance",
                "field_bindings",
                "category",
                "target",
                "mechanism",
                "settings",
                "M07",
                "M08",
                "nu",
                "epsilon_r",
                "mu_r",
                "pressure",
            ):
                self.assertNotIn(f'"{key}"', public)
            (Path(folder) / "private.json").unlink()
            observations, pairs = Dataset.read_public(public_path)
            self.assertEqual((len(observations), len(pairs)), (12, 9))

    def test_reproducible_generation(self):
        other, _ = build_constrained()
        self.assertEqual(other.public_dict(), self.data.public_dict())
        self.assertEqual(other.private_dict(), self.data.private_dict())
