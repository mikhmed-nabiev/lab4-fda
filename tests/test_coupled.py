"""Integration tests for coupled fields and matched structural controls."""

import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import sympy as sp

from src import Dataset, ExpressionDAG
from src.physics.coupled import (
    build_coupled,
    coupled_graph,
    numerical_checks,
    residuals,
)
from src.physics.pilots import generators


class CoupledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.checks = build_coupled()
        cls.obs = {o.id: o for o in cls.data.observations}
        cls.truth = {t.observation_id: t for t in cls.data.truth}

    def test_exact_graph_reconstruction(self):
        t, x, y = sp.symbols("t x y")
        p = sp.Function("p")(t, x, y)
        v = sp.ImmutableMatrix(
            [sp.Function(f"v_{i}")(t, x, y) for i in range(2)]
        )
        K, rho = (sp.Function(name)(x, y) for name in ("K", "rho"))
        epsilon, frequency, phase = sp.symbols("epsilon frequency phase")
        b = 1 + epsilon * sp.sin(2 * sp.pi * frequency * t + phase)

        def div(v):
            return sum(v[j].diff(axis) for j, axis in enumerate((x, y)))

        for model in ("M04", "M05", "M06", "M15"):
            g = coupled_graph(model)
            restored = ExpressionDAG.from_dict(
                json.loads(json.dumps(g.to_dict()))
            )
            self.assertEqual(g.to_dict(), restored.to_dict())
            self.assertEqual(g.edges(), restored.edges())
            eqs = restored.to_sympy()
            self.assertEqual(eqs, g.to_sympy())
            if model in {"M04", "M05"}:
                rhs = (
                    -K * div(v)
                    if model == "M04"
                    else -K / b * div(v) - b.diff(t) / b * p
                )
                self.assertEqual(eqs[0], sp.Eq(p.diff(t), rhs, evaluate=False))
                self.assertEqual(
                    eqs[1],
                    sp.Eq(
                        v.diff(t),
                        -sp.ImmutableMatrix([p.diff(x), p.diff(y)]) / rho,
                        evaluate=False,
                    ),
                )
            else:
                d = sp.Function("rho")(t, x, y)
                m = sp.ImmutableMatrix(
                    [sp.Function(f"m_{i}")(t, x, y) for i in range(2)]
                )
                E = sp.Function("E")(t, x, y)
                gamma = sp.Symbol("gamma")
                pressure = (gamma - 1) * (
                    E - m.dot(m) / (2 * d) if model == "M06" else E
                )
                u = m / d
                stress = m * u.T + pressure * sp.eye(2)
                expected = (
                    sp.Eq(d.diff(t), -div(m), evaluate=False),
                    sp.Eq(
                        m.diff(t),
                        -sp.ImmutableMatrix(
                            [div(stress[i, :].T) for i in range(2)]
                        ),
                        evaluate=False,
                    ),
                    sp.Eq(E.diff(t), -div((E + pressure) * u), evaluate=False),
                )
                self.assertEqual(tuple(eqs), expected)
            used = set(i for eq in g.equations for i in eq)
            for i in reversed(range(len(g.nodes))):
                if i in used:
                    used.update(g.nodes[i].args)
            self.assertEqual(used, set(range(len(g.nodes))))
            if model == "M15":
                self.assertFalse(any(n.op == "dot" for n in g.nodes))
            if model == "M04":
                self.assertNotIn("epsilon", g.parameters)
            if model in {"M05", "M06", "M15"}:
                consumers = Counter(source for source, _, _ in g.edges())
                self.assertTrue(
                    any(
                        n.kind == "operation" and consumers[i] > 1
                        for i, n in enumerate(g.nodes)
                    )
                )

    def test_private_material_support(self):
        t = next(t for t in self.data.truth if t.model_id == "M04")
        for key in ("rho", "K"):
            data = t.parameters[key]
            self.assertEqual(data["support"]["axes"], ["x", "y"])
            self.assertEqual(np.asarray(data["values"]).shape, (32, 32))
            self.assertGreater(np.std(data["values"]), 0)
        invalid = deepcopy(t)
        invalid.parameters["K"]["values"] = [[1.0]]
        with self.assertRaises(ValueError):
            invalid.validate()
        invalid = deepcopy(t)
        invalid.parameters["K"]["support"]["axes"] = ["y", "x"]
        with self.assertRaises(ValueError):
            invalid.validate()

    def test_matched_interventions_and_common_perturbations(self):
        ivs = {i.pair_id: i for i in self.data.interventions}
        policies = {}
        _, _, shuffle = generators()
        for pair in self.data.pairs:
            iv = ivs[pair.id]
            before, after = self.obs[pair.reference], self.obs[pair.modified]
            bt, at = self.truth[before.id], self.truth[after.id]
            self.assertEqual(
                before.supports["s0"].to_dict(), after.supports["s0"].to_dict()
            )
            self.assertEqual(
                [b.value_shape for b in before.blocks],
                [b.value_shape for b in after.blocks],
            )
            self.assertEqual(
                bt.graph.to_dict() == at.graph.to_dict(),
                iv.category != "structural",
            )
            self.assertTrue(
                any(
                    np.linalg.norm(a.values - b.values) > 1e-8
                    for a, b in zip(before.blocks, after.blocks)
                )
            )
            if iv.category == "observation":
                policies.setdefault(bt.model_id, set()).add(iv.mechanism)
                rng = np.random.default_rng(iv.settings["seed"])
                if iv.mechanism == "shuffle":
                    order = shuffle(np.arange(25), 5, rng)
                    for a, b in zip(before.blocks, after.blocks):
                        np.testing.assert_array_equal(a.values[order], b.values)
                else:
                    for a, b in zip(before.blocks, after.blocks):
                        expected = a.values + rng.normal(
                            0,
                            0.01 * np.sqrt(np.mean(a.values * a.values)),
                            a.values.shape,
                        )
                        np.testing.assert_array_equal(expected, b.values)
            elif bt.model_id in {"M04", "M05"}:
                for a, b in zip(before.blocks, after.blocks):
                    np.testing.assert_array_equal(a.values[0], b.values[0])
            else:

                def primitive(o, truth):
                    rho, m, E = (b.values[0] for b in o.blocks)
                    p = (truth.parameters["gamma"] - 1) * (
                        E - 0.5 * np.sum(m * m, axis=-1) / rho
                        if truth.model_id == "M06"
                        else E
                    )
                    return rho, m / rho[..., None], p

                for a, b in zip(primitive(before, bt), primitive(after, at)):
                    np.testing.assert_allclose(a, b, atol=1e-12)
        self.assertEqual(
            policies,
            {m: {"shuffle", "add_noise"} for m in ("M04", "M05", "M06", "M15")},
        )
        self.assertEqual(
            Counter(i.category for i in ivs.values()),
            {"parameter": 4, "structural": 2, "observation": 8},
        )

    def test_numerical_oracles(self):
        result = numerical_checks()
        self.assertLess(result["uniform_pressure_max_error"], 1e-7)
        self.assertEqual(result["zero_modulation_max_error"], 0.0)
        self.assertLess(
            max(result["euler_one_step_relative_error"].values()), 1e-8
        )
        self.assertEqual(len(self.checks), 8)

    def test_roundtrip_and_public_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            self.data.save(folder)
            restored = Dataset.load(folder)
            self.assertEqual(restored.public_dict(), self.data.public_dict())
            self.assertEqual(restored.private_dict(), self.data.private_dict())
            for check in self.checks:
                oid = check["observation_id"]
                o = next(x for x in restored.observations if x.id == oid)
                t = next(x for x in restored.truth if x.observation_id == oid)
                fields = {
                    t.field_bindings[b.quantity_id]: b.values for b in o.blocks
                }
                np.testing.assert_allclose(
                    residuals(
                        t.graph,
                        fields,
                        t.parameters,
                        o.supports["s0"].coordinates,
                    ),
                    check["relative_residuals"],
                    rtol=1e-12,
                    atol=1e-15,
                )
            public_path = Path(folder) / "public.json"
            public = public_path.read_text()
            for key in (
                "model_id",
                "graph",
                "parameters",
                "provenance",
                "field_bindings",
                "category",
                "target",
                "mechanism",
                "settings",
                "epsilon",
                "gamma",
                "M04",
                "M05",
                "M06",
                "M15",
            ):
                self.assertNotIn(f'"{key}"', public)
            (Path(folder) / "private.json").unlink()
            observations, pairs = Dataset.read_public(public_path)
            self.assertEqual((len(observations), len(pairs)), (16, 14))

    def test_reproducible_generation(self):
        other, _ = build_coupled()
        self.assertEqual(other.public_dict(), self.data.public_dict())
        self.assertEqual(other.private_dict(), self.data.private_dict())


if __name__ == "__main__":
    unittest.main()
