"""Check constitutive differentiation, physical mesh support and paired controls."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import sympy as sp

from src import Dataset, ExpressionDAG
from src.physics.constitutive import (
    LOADS,
    PLANE_MODELS,
    analytic_stress,
    build_constitutive,
    constitutive_graph,
    identifiability,
    material,
    perturb,
    plane_diagnostics,
    stress_from_graph,
    yeoh_diagnostics,
    yeoh_fields,
)
from src.physics.pilots import generators


class ConstitutiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.checks = build_constitutive()
        cls.obs = {o.id: o for o in cls.data.observations}
        cls.truth = {t.observation_id: t for t in cls.data.truth}

    def test_tensor_derivative_and_plane_strain(self):
        rng = np.random.default_rng(91)
        F = np.eye(3) + 0.1 * rng.normal(size=(12, 3, 3))
        for model in PLANE_MODELS:
            g = constitutive_graph(model)
            restored = ExpressionDAG.from_dict(
                json.loads(json.dumps(g.to_dict()))
            )
            self.assertEqual(g.to_dict(), restored.to_dict())
            self.assertEqual(g.edges(), restored.edges())
            self.assertEqual(g.equations, restored.equations)
            equations = restored.to_sympy()
            self.assertEqual(equations[0].rhs.shape, (3, 3))
            self.assertEqual(equations[0].rhs[2, 2], 1)
            self.assertEqual(equations[0].rhs[0, 2], 0)
            self.assertEqual(equations[2].rhs, sp.ImmutableMatrix([0, 0]))
            stress = restored.nodes[restored.equations[1][1]]
            self.assertEqual(stress.op, "constitutive_derivative")
            self.assertEqual(restored.nodes[stress.args[1]].name, "F")
            self.assertEqual(restored.nodes[stress.args[0]].shape, ())
            true = material(model)
            params = dict(zip(true.parameter_names, true.values))
            np.testing.assert_allclose(
                stress_from_graph(model, F, params),
                analytic_stress(model, F, params)[0],
                atol=1e-12,
            )
            self.assertFalse(any(n.op == "differentiate" for n in g.nodes))
            with self.assertRaises(ValueError):
                restored.operation(
                    "constitutive_derivative",
                    stress.args[0],
                    restored.equations[0][1],
                )

    def test_yeoh_exact_stress_and_zero_branch(self):
        stretch = sp.Symbol("stretch")
        c10, c20 = sp.symbols("C10 C20")
        s = stretch**2 + 2 / stretch - 3
        for active in (True, False):
            g = constitutive_graph("M10", active)
            restored = ExpressionDAG.from_dict(
                json.loads(json.dumps(g.to_dict()))
            )
            stress = restored.to_sympy()[0].rhs
            self.assertEqual(
                sp.simplify(
                    stress
                    - sp.diff(c10 * s + (c20 * s * s if active else 0), stretch)
                ),
                0,
            )
            self.assertEqual("C20" in g.parameters, active)
            used = {i for roots in g.equations for i in roots}
            for i in reversed(range(len(g.nodes))):
                if i in used:
                    used.update(g.nodes[i].args)
            self.assertEqual(used, set(range(len(g.nodes))))
        narrow = identifiability()["1.2"]
        wide = identifiability()["3.0"]
        self.assertLess(narrow["relative_quadratic_effect"], 0.02)
        self.assertGreater(wide["relative_quadratic_effect"], 0.4)
        self.assertGreater(
            wide["quadratic_to_linear_sensitivity"],
            10 * narrow["quadratic_to_linear_sensitivity"],
        )

    def test_mesh_and_protocol_pairs(self):
        ivs = {i.pair_id: i for i in self.data.interventions}
        _, _, shuffle = generators()
        policies = {}
        for pair in self.data.pairs:
            a, b = self.obs[pair.reference], self.obs[pair.modified]
            ta, tb, iv = self.truth[a.id], self.truth[b.id], ivs[pair.id]
            self.assertEqual(
                ta.graph.to_dict() == tb.graph.to_dict(),
                iv.category != "structural",
            )
            if iv.category != "condition":
                self.assertEqual(
                    {k: v.to_dict() for k, v in a.supports.items()},
                    {k: v.to_dict() for k, v in b.supports.items()},
                )
            if ta.model_id in PLANE_MODELS:
                n = len(a.supports["s0"].coordinates) // len(LOADS)
                self.assertEqual(a.supports["s0"].axes, ("load", "X", "Y"))
                self.assertEqual(a.supports["s1"].axes, ("load", "group"))
                coords = a.supports["s0"].coordinates
                conn = a.supports["s0"].connectivity
                self.assertEqual((n, len(conn) // len(LOADS)), (1441, 2752))
                np.testing.assert_array_equal(
                    coords[conn, 0],
                    np.broadcast_to(coords[conn[:, :1], 0], conn.shape),
                )
                np.testing.assert_array_equal(
                    a.blocks[2].values, b.blocks[2].values
                )
                np.testing.assert_array_equal(
                    a.blocks[3].mask, b.blocks[3].mask
                )
                if iv.category == "condition":
                    codes = a.blocks[2].values
                    np.testing.assert_allclose(
                        b.blocks[3].values[codes == 2],
                        0.75 * a.blocks[3].values[codes == 2],
                    )
                    np.testing.assert_array_equal(
                        a.blocks[3].values[codes != 2],
                        b.blocks[3].values[codes != 2],
                    )
                else:
                    np.testing.assert_array_equal(
                        a.blocks[3].values, b.blocks[3].values
                    )
            if iv.category == "observation":
                policies.setdefault(a.id, set()).add(iv.mechanism)
                blocks, settings = perturb(
                    a, iv.mechanism, iv.settings["seed"], shuffle
                )
                self.assertEqual(settings, iv.settings)
                for expected, actual in zip(blocks, b.blocks):
                    np.testing.assert_array_equal(
                        expected.values, actual.values
                    )
            else:
                self.assertTrue(
                    any(
                        np.linalg.norm(x.values - y.values) > 1e-8
                        for x, y in zip(a.blocks, b.blocks)
                    )
                )
        self.assertEqual(
            Counter(x.category for x in ivs.values()),
            {
                "parameter": 2,
                "condition": 2,
                "structural": 4,
                "observation": 10,
            },
        )
        self.assertEqual(len(policies), 5)
        self.assertTrue(
            all(v == {"add_noise", "shuffle"} for v in policies.values())
        )

    def test_numerical_roundtrip_and_public_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            self.data.save(folder)
            loaded = Dataset.load(folder)
            self.assertEqual(self.data.public_dict(), loaded.public_dict())
            self.assertEqual(self.data.private_dict(), loaded.private_dict())
            obs = {o.id: o for o in loaded.observations}
            truth = {t.observation_id: t for t in loaded.truth}
            self.assertEqual(len(self.checks), 25)
            for check in self.checks:
                o, t = (
                    obs[check["observation_id"]],
                    truth[check["observation_id"]],
                )
                if t.model_id in PLANE_MODELS:
                    n, e = 1441, 2752
                    i = LOADS.index(check["load_step"])
                    vs, es = (
                        slice(i * n, (i + 1) * n),
                        slice(i * e, (i + 1) * e),
                    )
                    r = slice(i * 4, (i + 1) * 4)
                    m, *_ = plane_diagnostics(
                        t.model_id,
                        o.supports["s0"].coordinates[vs, 1:],
                        o.supports["s0"].connectivity[es] - i * n,
                        o.blocks[0].values[vs],
                        o.blocks[2].values[vs],
                        o.blocks[1].values[r],
                        t.parameters,
                    )
                    self.assertLess(m["free_force_max"], 1e-5)
                    self.assertLess(m["reaction_max_error"], 1e-9)
                    self.assertLess(m["graph_stress_max_error"], 1e-9)
                    self.assertGreater(m["minimum_J"], 0.0)
                    if t.model_id == "M18":
                        self.assertGreater(m["minimum_gent_margin"], 1e-12)
                else:
                    m = yeoh_diagnostics(
                        o.supports["s0"].coordinates[:, 0],
                        o.blocks[0].values,
                        t.parameters,
                    )
                    self.assertLess(max(m.values()), 1e-10)
                for key, value in m.items():
                    np.testing.assert_allclose(
                        value, check[key], atol=1e-12, rtol=1e-9
                    )
            public = Path(folder) / "public.json"
            text = public.read_text()
            for key in (
                "graph",
                "parameters",
                "model_id",
                "provenance",
                "field_bindings",
                "M09",
                "M10",
                "M17",
                "M18",
                "C10",
                "C20",
                "C01",
                "D1",
                "J_m",
                "strain_energy",
                "internal_forces",
                "reference_stress",
                "mechanism",
                "target",
            ):
                self.assertNotIn(f'"{key}"', text)
            (Path(folder) / "private.json").unlink()
            observations, pairs = Dataset.read_public(public)
            self.assertEqual((len(observations), len(pairs)), (20, 18))

    def test_reproducible_curve_generator(self):
        a, b, p = yeoh_fields()
        aa, bb, pp = yeoh_fields()
        np.testing.assert_array_equal(a, aa)
        np.testing.assert_array_equal(b, bb)
        self.assertEqual(p, pp)
