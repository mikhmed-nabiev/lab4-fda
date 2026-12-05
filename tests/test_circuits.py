"""RLC graph semantics, matched interventions, memory and complex observations."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import sympy as sp

from src import Dataset, ExpressionDAG
from src.physics.circuits import (
    END_TIME,
    MEMORY,
    build_circuits,
    circuit_graph,
    convergence_checks,
    evaluate_time_graph,
    identifiability,
    impedance_diagnostics,
    independent_gl,
    perturb_response,
    time_diagnostics,
)
from src.physics.pilots import generators


class CircuitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.checks = build_circuits()
        cls.obs = {o.id: o for o in cls.data.observations}
        cls.truth = {t.observation_id: t for t in cls.data.truth}

    def test_classical_equations(self):
        t = sp.Symbol("t")
        q, i, v = [
            sp.Function(name)(t) for name in ("charge", "current", "voltage")
        ]
        R, L, C = sp.symbols("R L C")
        for resistor in (True, False):
            g = circuit_graph("M11", resistor=resistor)
            restored = ExpressionDAG.from_dict(
                json.loads(json.dumps(g.to_dict()))
            )
            self.assertEqual(restored.to_dict(), g.to_dict())
            rhs = L * i.diff(t) + q / C + (R * i if resistor else 0)
            self.assertEqual(
                restored.to_sympy(),
                [
                    sp.Eq(q.diff(t), i, evaluate=False),
                    sp.Eq(v, rhs, evaluate=False),
                ],
            )
            self.assertEqual("R" in g.parameters, resistor)

    def test_fractional_history_and_order_metadata(self):
        for resistor in (True, False):
            g = circuit_graph("M12", resistor=resistor)
            r = ExpressionDAG.from_dict(json.loads(json.dumps(g.to_dict())))
            self.assertEqual(r.edges(), g.edges())
            self.assertEqual(r.equations, g.equations)
            nodes = [n for n in r.nodes if n.op == "fractional_differentiate"]
            self.assertEqual(len(nodes), 2)
            self.assertEqual([n.attrs for n in nodes], [MEMORY, MEMORY])
            self.assertTrue(
                all(r.nodes[n.args[0]].name == "current" for n in nodes)
            )
            self.assertEqual(r.nodes[nodes[0].args[1]].name, "beta")
            neg = r.nodes[nodes[1].args[1]]
            self.assertEqual(neg.op, "negate")
            self.assertEqual(r.nodes[neg.args[0]].name, "alpha")
            self.assertEqual("R" in g.parameters, resistor)
        # The entire available past contributes; the impulse is not a local stencil.
        f = np.zeros(100)
        f[5] = 1.0
        self.assertGreater(abs(independent_gl(f, 0.01, 0.8)[80]), 0.0)
        self.assertGreater(abs(independent_gl(f, 0.01, -0.85)[80]), 0.0)
        g = circuit_graph("M12")
        with self.assertRaises(ValueError):
            evaluate_time_graph(g, {}, {}, np.linspace(0.1, 1, 10))

    def test_exact_frequency_graphs(self):
        omega = sp.Symbol("omega")
        R, L, C, Lf, Q, alpha, beta = sp.symbols("R L C Lf Q alpha beta")
        s = sp.I * omega
        for model, rhs in (
            ("M11", R + L * s + 1 / (C * s)),
            ("M12", R + Lf * s**beta + 1 / (Q * s**alpha)),
        ):
            g = circuit_graph(model, "impedance")
            r = ExpressionDAG.from_dict(json.loads(json.dumps(g.to_dict())))
            self.assertEqual(sp.simplify(r.to_sympy()[0].rhs - rhs), 0)
            self.assertEqual(r.coordinates, ("omega",))
            self.assertFalse(
                any(
                    n.op in {"differentiate", "fractional_differentiate"}
                    for n in r.nodes
                )
            )

    def test_pairs_and_measurement_policy(self):
        ivs = {iv.pair_id: iv for iv in self.data.interventions}
        _, _, shuffle = generators()
        policies = {}
        for pair in self.data.pairs:
            a, b = self.obs[pair.reference], self.obs[pair.modified]
            ta, tb, iv = self.truth[a.id], self.truth[b.id], ivs[pair.id]
            self.assertEqual(
                ta.graph.to_dict() == tb.graph.to_dict(),
                iv.category != "structural",
            )
            self.assertEqual(
                a.supports["s0"].to_dict(), b.supports["s0"].to_dict()
            )
            self.assertEqual(
                ta.provenance["representation"], tb.provenance["representation"]
            )
            if ta.provenance["representation"] == "time":
                if iv.category == "condition":
                    self.assertFalse(
                        np.array_equal(a.blocks[0].values, b.blocks[0].values)
                    )
                else:
                    np.testing.assert_array_equal(
                        a.blocks[0].values, b.blocks[0].values
                    )
                if iv.category != "observation":
                    self.assertEqual(a.blocks[1].values[0], 0.0)
                    self.assertEqual(b.blocks[1].values[0], 0.0)
            if iv.category == "observation":
                policies.setdefault(a.id, set()).add(iv.mechanism)
                self.assertEqual(ta.parameters, tb.parameters)
                x = a.blocks[-1].values
                expected, settings = perturb_response(
                    x, iv.mechanism, iv.settings["seed"], shuffle
                )
                np.testing.assert_array_equal(b.blocks[-1].values, expected)
                self.assertEqual(settings, iv.settings)
            else:
                self.assertGreater(
                    np.linalg.norm(a.blocks[-1].values - b.blocks[-1].values),
                    1e-8,
                )
                if iv.target == "R" and iv.category == "structural":
                    self.assertNotIn("R", tb.parameters)
        self.assertEqual(
            Counter(i.category for i in ivs.values()),
            {
                "structural": 5,
                "parameter": 3,
                "condition": 2,
                "observation": 12,
            },
        )
        self.assertEqual(len(policies), 6)
        self.assertTrue(
            all(v == {"add_noise", "shuffle"} for v in policies.values())
        )

    def test_convergence_and_identifiability(self):
        report = convergence_checks()
        self.assertLess(report["ode_vs_analytic"], 1e-8)
        self.assertLess(report["integer_impedance_error"], 1e-12)
        self.assertLess(max(np.ravel(report["independent_gl_vs_source"])), 1e-9)
        for errors in report["fractional_vs_laplace"].values():
            self.assertLess(errors[-1], 0.01)
            self.assertGreater(errors[0] / errors[-1], 3.0)
        self.assertLess(report["integer_gl_vs_analytic"][-1], 0.03)
        self.assertEqual(report["order_limit"]["1.0"], 0.0)
        self.assertLess(report["lockin"]["errors"]["M12"][-1], 0.02)
        ranks = identifiability()
        for model, k in (("M11", 3), ("M12", 5)):
            self.assertEqual(ranks[model]["single_frequency"]["rank"], 2)
            self.assertEqual(ranks[model]["broad_frequency"]["rank"], k)
        self.assertGreater(
            ranks["M12"]["multisine"]["condition"],
            ranks["M12"]["step"]["condition"],
        )

    def test_serialization_and_public_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            self.data.save(folder)
            loaded = Dataset.load(folder)
            self.assertEqual(loaded.public_dict(), self.data.public_dict())
            self.assertEqual(loaded.private_dict(), self.data.private_dict())
            obs = {o.id: o for o in loaded.observations}
            truths = {t.observation_id: t for t in loaded.truth}
            for check in self.checks:
                o, g = (
                    obs[check["observation_id"]],
                    truths[check["observation_id"]],
                )
                if g.provenance["representation"] == "time":
                    t = o.supports["s0"].coordinates[0]
                    f = {
                        g.field_bindings[b.quantity_id]: b.values
                        for b in o.blocks
                    }
                    self.assertEqual(set(f), {"voltage", "current"})
                    self.assertEqual(o.blocks[0].role, "excitation")
                    self.assertEqual(t[-1], END_TIME)
                    m = time_diagnostics(g.graph, f, g.parameters, t)
                else:
                    w = o.supports["s0"].coordinates[:, 0]
                    Z = o.blocks[0].values
                    self.assertEqual(Z.dtype.kind, "c")
                    np.testing.assert_array_equal(
                        np.angle(Z), np.angle(self.obs[o.id].blocks[0].values)
                    )
                    m = impedance_diagnostics(g.graph, w, Z, g.parameters)
                for key, value in m.items():
                    np.testing.assert_allclose(
                        value, check[key], rtol=1e-9, atol=1e-14
                    )
            path = Path(folder) / "public.json"
            text = path.read_text()
            for key in (
                "graph",
                "parameters",
                "model_id",
                "provenance",
                "field_bindings",
                "charge",
                "alpha",
                "beta",
                "Lf",
                "M11",
                "M12",
                "target",
                "mechanism",
                "prehistory",
                "vR",
                "vL",
                "vC",
            ):
                self.assertNotIn(f'"{key}"', text)
            (Path(folder) / "private.json").unlink()
            observations, pairs = Dataset.read_public(path)
            self.assertEqual((len(observations), len(pairs)), (23, 22))

    def test_reproducibility(self):
        other, _ = build_circuits()
        self.assertEqual(other.public_dict(), self.data.public_dict())
        self.assertEqual(other.private_dict(), self.data.private_dict())
