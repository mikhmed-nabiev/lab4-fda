"""Test the public/private contract, graph semantics and physical pilot fields."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import sympy as sp

from src import (
    Dataset,
    Domain,
    ExpressionDAG,
    Observation,
    ObservationBlock,
)
from src.physics.pilots import (
    build_pilots,
    equation_residual,
    pilot_graph,
)


def json_roundtrip(record):
    return json.loads(json.dumps(record, allow_nan=False))


class GraphTests(unittest.TestCase):
    def test_exact_pilot_equations(self):
        t, x, y = sp.symbols("t x y")
        u, T = sp.Function("u")(t, x, y), sp.Function("T")(t, x, y)
        c, gamma, alpha, beta = sp.symbols("c gamma alpha beta")
        lap_u = u.diff(x, 2) + u.diff(y, 2)
        lap_T = T.diff(x, 2) + T.diff(y, 2)
        cases = [
            ("M01", False, u.diff(t, 2), c**2 * lap_u),
            ("M02", False, u.diff(t, 2), c**2 * lap_u - 2 * gamma * u.diff(t)),
            ("M03", False, T.diff(t), alpha * lap_T - beta * T),
            ("M03", True, T.diff(t), alpha * lap_T),
        ]
        for name, reduced, left, right in cases:
            with self.subTest(model=name, reduced=reduced):
                g = pilot_graph(name, reduced)
                restored = ExpressionDAG.from_dict(json_roundtrip(g.to_dict()))
                self.assertEqual(g.to_dict(), restored.to_dict())
                self.assertEqual(
                    restored.to_sympy(), [sp.Eq(left, right, evaluate=False)]
                )

    def test_order_multiplicity_and_multiple_roots(self):
        g = ExpressionDAG(("x",))
        a, b = g.symbol("a", "parameter"), g.symbol("b", "parameter")
        diff = g.operation("subtract", a, b)
        repeat = g.operation("multiply", a, a)
        div = g.operation("divide", diff, repeat)
        g.equation(div, g.constant(1))
        g.equation(diff, g.constant(2))
        restored = ExpressionDAG.from_dict(json_roundtrip(g.to_dict()))
        self.assertEqual(restored.nodes[repeat].args, (a, a))
        self.assertEqual(restored.nodes[diff].args, (a, b))
        self.assertEqual(restored.nodes[div].args, (diff, repeat))
        self.assertIn((a, repeat, 0), restored.edges())
        self.assertIn((a, repeat, 1), restored.edges())
        self.assertEqual(
            restored.to_sympy()[0].lhs,
            (sp.Symbol("a") - sp.Symbol("b")) / sp.Symbol("a") ** 2,
        )
        self.assertEqual(restored.equations, g.equations)
        self.assertEqual(g.operation("subtract", a, b), diff)

    def test_tensor_and_fractional_metadata(self):
        g = ExpressionDAG(("t", "x", "y"))
        v = g.symbol("v", shape=(2,), depends_on=("t", "x", "y"))
        flux = g.operation("outer", v, v)
        div = g.operation("divergence", flux, axes=["x", "y"])
        g.equation(g.operation("differentiate", v, axis="t", order=1), div)
        order = g.symbol("alpha", "parameter")
        frac = g.operation(
            "fractional_differentiate",
            v,
            order,
            axis="t",
            family="grunwald_letnikov",
            lower_terminal=0,
            history="zero",
        )
        g.equation(frac, div)
        restored = ExpressionDAG.from_dict(json_roundtrip(g.to_dict()))
        self.assertEqual(restored.nodes[flux].shape, (2, 2))
        self.assertEqual(restored.nodes[div].shape, (2,))
        self.assertEqual(restored.nodes[frac].attrs["history"], "zero")
        self.assertEqual(restored.nodes[frac].args, (v, order))

    def test_reject_invalid_graphs(self):
        base = pilot_graph("M02").to_dict()
        for edit in (
            "forward_edge",
            "wrong_shape",
            "invalid_axis",
            "unknown_operator",
            "bad_root",
        ):
            invalid = deepcopy(base)
            idx = next(
                i
                for i, n in enumerate(invalid["nodes"])
                if n.get("op") == "differentiate"
            )
            if edit == "forward_edge":
                invalid["nodes"][idx]["args"] = [idx]
            elif edit == "wrong_shape":
                invalid["nodes"][idx]["shape"] = [3]
            elif edit == "invalid_axis":
                invalid["nodes"][idx]["attrs"]["axis"] = "z"
            elif edit == "unknown_operator":
                invalid["nodes"][idx]["op"] = "arbitrary_code"
            else:
                invalid["equations"] = [[0, 999]]
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                ExpressionDAG.from_dict(invalid)


class ObservationTests(unittest.TestCase):
    def test_irregular_complex_mask_and_mesh_tensor(self):
        points = Domain(
            "points", ("frequency",), ("Hz",), [[1.0], [3.2], [11.0]]
        )
        mesh = Domain(
            "mesh",
            ("x", "y"),
            ("m", "m"),
            [[0, 0], [1, 0], [0, 1]],
            [[0, 1, 2]],
            "element",
        )
        o = Observation(
            "opaque",
            {"s0": points, "s1": mesh},
            [
                ObservationBlock(
                    "q0",
                    "impedance",
                    "ohm",
                    "response",
                    "s0",
                    (),
                    np.array([1 + 2j, 0j, 3 - 4j]),
                    np.array([True, False, True]),
                ),
                ObservationBlock(
                    "q1",
                    "stress",
                    "Pa",
                    "response",
                    "s1",
                    (2, 2),
                    np.arange(4, dtype=float).reshape(1, 2, 2),
                ),
            ],
        )
        restored = Observation.from_dict(json_roundtrip(o.to_dict()))
        self.assertEqual(restored.to_dict(), o.to_dict())
        self.assertEqual(restored.blocks[0].values.dtype.kind, "c")
        np.testing.assert_array_equal(
            restored.blocks[0].mask, [True, False, True]
        )
        np.testing.assert_array_equal(
            restored.supports["s1"].connectivity, [[0, 1, 2]]
        )

    def test_reject_invalid_coordinate_value_and_mask(self):
        with self.assertRaises(ValueError):
            Domain("grid", ("t",), ("s",), [[0, 1, 1]])
        with self.assertRaises(ValueError):
            Domain("mesh", ("x", "y"), ("m", "m"), [[0, 0], [1, 0]], [[0, 2]])
        d = Domain("grid", ("t",), ("s",), [[0, 1, 3]])
        o = Observation(
            "opaque",
            {"s0": d},
            [
                ObservationBlock(
                    "q0", "scalar", "1", "response", "s0", (), np.ones(2)
                )
            ],
        )
        with self.assertRaises(ValueError):
            o.validate()
        o.blocks[0].values = np.ones(3)
        o.blocks[0].mask = np.ones(2, dtype=bool)
        with self.assertRaises(ValueError):
            o.validate()

    def test_reject_private_fields_in_public_schema(self):
        d = Domain("grid", ("t",), ("s",), [[0, 1]])
        o = Observation(
            "opaque",
            {"s0": d},
            [
                ObservationBlock(
                    "q0", "scalar", "1", "response", "s0", (), np.ones(2)
                )
            ],
        ).to_dict()
        for key in (
            "graph",
            "parameters",
            "model_id",
            "provenance",
            "field_bindings",
        ):
            tampered = deepcopy(o)
            tampered[key] = {}
            with self.subTest(key=key), self.assertRaises(ValueError):
                Observation.from_dict(tampered)


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.checks = build_pilots()
        cls.obs = {o.id: o for o in cls.dataset.observations}
        cls.truth = {t.observation_id: t for t in cls.dataset.truth}

    def test_clean_equations_and_boundary(self):
        self.assertEqual(len(self.checks), 9)
        for check in self.checks:
            oid = check["observation_id"]
            o, t = self.obs[oid], self.truth[oid]
            f = o.blocks[0].values
            self.assertLess(check["analytical_relative_l2"], 2e-8)
            self.assertLess(
                equation_residual(
                    t.graph, f, t.parameters, o.supports["s0"].coordinates
                ),
                0.003,
            )
            self.assertLess(np.max(np.abs(f[:, [0, -1], :])), 1e-12)
            self.assertLess(np.max(np.abs(f[:, :, [0, -1]])), 1e-12)

    def test_pairs_follow_ground_truth(self):
        counts = {}
        for pair, iv in (
            (
                p,
                next(
                    i for i in self.dataset.interventions if i.pair_id == p.id
                ),
            )
            for p in self.dataset.pairs
        ):
            counts[iv.category] = counts.get(iv.category, 0) + 1
            b, a = self.truth[pair.reference], self.truth[pair.modified]
            fb = self.obs[pair.reference].blocks[0].values
            fa = self.obs[pair.modified].blocks[0].values
            self.assertGreater(np.linalg.norm(fb - fa), 1e-6)
            if iv.category == "structural":
                self.assertNotEqual(b.graph.to_dict(), a.graph.to_dict())
                self.assertNotIn(iv.target, a.parameters)
                np.testing.assert_allclose(fb[0], fa[0], atol=1e-12)
            else:
                self.assertEqual(b.graph.to_dict(), a.graph.to_dict())
            if iv.category == "parameter":
                np.testing.assert_allclose(fb[0], fa[0], atol=1e-12)
            if iv.category == "observation":
                self.assertEqual(b.parameters, a.parameters)
                if iv.mechanism == "add_noise":
                    expected = fb + np.random.default_rng(
                        iv.settings["seed"]
                    ).normal(0, iv.settings["sigma"], fb.shape)
                    np.testing.assert_array_equal(fa, expected)
                else:
                    for start in range(0, len(fb), iv.settings["window"]):
                        stop = start + iv.settings["window"]
                        np.testing.assert_array_equal(
                            np.sort(fb[start:stop], axis=0),
                            np.sort(fa[start:stop], axis=0),
                        )
                        if b.model_id != "M03":
                            self.assertEqual(
                                sorted(x.tobytes() for x in fb[start:stop]),
                                sorted(x.tobytes() for x in fa[start:stop]),
                            )
        self.assertEqual(
            counts, {"structural": 4, "parameter": 1, "observation": 6}
        )

    def test_public_private_roundtrip(self):
        d = self.dataset
        with tempfile.TemporaryDirectory() as folder:
            d.save(folder)
            restored = Dataset.load(folder)
            self.assertEqual(restored.private_dict(), d.private_dict())
            self.assertEqual(restored.public_dict(), d.public_dict())
            for check in self.checks:
                oid = check["observation_id"]
                o = next(x for x in restored.observations if x.id == oid)
                t = next(x for x in restored.truth if x.observation_id == oid)
                self.assertLess(
                    equation_residual(
                        t.graph,
                        o.blocks[0].values,
                        t.parameters,
                        o.supports["s0"].coordinates,
                    ),
                    0.003,
                )
            with self.assertRaises(ValueError):
                d.save(folder)
            # The public reader does not need private ground truth.
            (Path(folder) / "private.json").unlink()
            observations, pairs = Dataset.read_public(
                Path(folder) / "public.json"
            )
            self.assertEqual(len(observations), 15)
            self.assertEqual(len(pairs), 11)
            self.assertEqual({o.id for o in observations}, set(self.obs))

    def test_public_metadata_has_no_target_fields(self):
        data = self.dataset.public_dict()
        text = json.dumps(data)
        for forbidden in (
            '"model_id"',
            '"graph"',
            '"parameters"',
            '"provenance"',
            '"field_bindings"',
            '"category"',
            '"target"',
            '"mechanism"',
            '"settings"',
            '"seed"',
            '"M01"',
            '"M02"',
            '"M03"',
        ):
            self.assertNotIn(forbidden, text)
        descriptions = {
            json.dumps(
                {k: v for k, v in o["blocks"][0].items() if k != "values"},
                sort_keys=True,
            )
            for o in data["observations"]
        }
        self.assertEqual(len(descriptions), 1)
        self.assertTrue(
            all(
                o.blocks[0].values.shape == (101, 13, 13)
                for o in self.dataset.observations
            )
        )

    def test_reject_inconsistent_ground_truth(self):
        d = deepcopy(self.dataset)
        pair = next(
            p
            for p in d.pairs
            if next(i for i in d.interventions if i.pair_id == p.id).category
            == "observation"
        )
        truth = next(t for t in d.truth if t.observation_id == pair.modified)
        truth.parameters[next(iter(truth.parameters))] += 0.1
        with self.assertRaises(ValueError):
            d.validate()

    def test_reproducible_generation(self):
        second, _ = build_pilots()
        self.assertEqual(self.dataset.private_dict(), second.private_dict())
        self.assertEqual(self.dataset.public_dict(), second.public_dict())


if __name__ == "__main__":
    unittest.main()
