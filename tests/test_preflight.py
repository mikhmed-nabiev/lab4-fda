"""Small regression checks for the randomized preflight adapters."""

import json
import unittest
from pathlib import Path

import numpy as np

from src import Dataset
from src.data.preflight.run import (
    distance,
    metadata,
    perturb,
    scalar_fit,
    yeoh_fit,
)
from src.physics import fit_adapters as pm


class PreflightTests(unittest.TestCase):
    def test_group_inventory_and_reproducibility(self):
        self.assertEqual(len(pm.COHORTS), 8)
        self.assertEqual(sum(map(len, pm.COHORTS.values())), 19)
        for cohort in pm.COHORTS:
            for category in pm.DIFFICULTIES:
                a = pm.draw_config(cohort, category, np.random.default_rng(123))
                b = pm.draw_config(cohort, category, np.random.default_rng(123))
                self.assertEqual(a, b)
                self.assertNotEqual(
                    a,
                    pm.draw_config(
                        cohort, category, np.random.default_rng(456)
                    ),
                )
                json.dumps(a, allow_nan=False)

    def test_scalar_matching_and_weak_alternative(self):
        c = pm.draw_config("scalar", "weak", np.random.default_rng(21))
        a, b = (pm.scalar(mid, c) for mid in ("M03", "M03_zero"))
        self.assertEqual(metadata(a.observation), metadata(b.observation))
        self.assertTrue(all(a.gates.values()))
        self.assertTrue(all(b.gates.values()))
        np.testing.assert_allclose(
            a.observation.blocks[0].values[0],
            b.observation.blocks[0].values[0],
            rtol=1e-12,
            atol=1e-12,
        )
        fit = scalar_fit("M03", "M03_zero", c, a.observation)
        self.assertLess(fit["separation"], 1e-6)
        self.assertEqual(fit["local_parameter_sensitivity"]["rank"], 1)

    def test_euler_same_conservative_state_and_discrete_update(self):
        c = pm.draw_config("euler", "representative", np.random.default_rng(22))
        _, q = pm.euler_initial(c, 16)
        for model in ("M06", "M15"):
            out = pm.euler_at(model, c, 16, np.array([0.0, 1e-5]))
            np.testing.assert_allclose(q, out[0], rtol=1e-12, atol=1e-12)
            self.assertLess(pm.euler_step(model, c, q), 1e-8)
            changed = {
                **c,
                "gamma": c["gamma"] * 1.04,
                "initial_gamma": c["gamma"],
            }
            np.testing.assert_allclose(
                pm.euler_at(model, changed, 16, np.array([0.0, 1e-5]))[0],
                q,
                rtol=1e-12,
                atol=1e-12,
            )
            from src.data.preflight.analysis import weak_stream

            t = np.linspace(0, 0.02, 9)
            out = pm.euler_at(model, c, 16, t)
            np.testing.assert_allclose(
                weak_stream(model, out, t, c["gamma"]),
                pm.weak_euler(model, out, t, c["gamma"]),
                atol=1e-12,
            )

    def test_maxwell_parameter_matching(self):
        c = pm.draw_config(
            "maxwell", "representative", np.random.default_rng(23)
        )
        a, f, p = pm.maxwell_at(c, 12, 9)
        b, g, p2 = pm.maxwell_at({**c, "epsilon": c["epsilon"] * 1.1}, 12, 9)
        for key in f:
            np.testing.assert_allclose(
                f[key][0], g[key][0], rtol=1e-12, atol=1e-12
            )
        self.assertNotEqual(p, p2)

    def test_common_gl_and_known_excitation_perturbation(self):
        c = pm.draw_config("rlc", "representative", np.random.default_rng(24))
        p = pm.rlc_parameters("M11", c)
        g = pm.rlc_parameters("M12", {**c, "alpha": 1.0, "beta": 1.0})
        t = np.linspace(0, c["T"], 301)
        np.testing.assert_array_equal(
            pm.gl_response("M11", p, c, t), pm.gl_response("M12", g, c, t)
        )
        c["intervals"] = 200
        r = pm.rlc("M11", c)
        self.assertTrue(r.gates["discrete"])
        o = r.observation
        for kind in ("add_noise", "mask", "shuffle"):
            a = perturb(o, "rlc", kind, 5, 0.01, 0.1)
            b = perturb(o, "rlc", kind, 5, 0.01, 0.1)
            np.testing.assert_array_equal(a[0].values, o.blocks[0].values)
            np.testing.assert_array_equal(a[1].values, b[1].values)
            if kind == "mask":
                np.testing.assert_array_equal(a[1].mask, b[1].mask)

    def test_yeoh_alternative_fit_reduces_matched_difference(self):
        c = pm.draw_config("yeoh", "representative", np.random.default_rng(25))
        a, b = pm.yeoh("M10", c), pm.yeoh("M10_linear", c)
        self.assertLess(
            yeoh_fit("M10", "M10_linear", c, a.observation)["separation"],
            distance(a.observation, b.observation),
        )

    def test_saved_preflight_if_present(self):
        path = (
            Path(__file__).resolve().parents[1]
            / ".archive/dataset/preflight_v2"
        )
        if not (path / "private_validation.json").exists():
            self.skipTest("Preflight archive not yet generated")
        report = json.loads((path / "private_validation.json").read_text())
        data = Dataset.load(path)
        self.assertEqual(len(report["groups"]), 24)
        self.assertEqual(
            len(data.observations), report["counts"]["observations"]
        )
        self.assertEqual(len(data.pairs), report["counts"]["pairs"])
        self.assertEqual(report["audit"]["cross_group_pairs"], 0)
        self.assertEqual(report["audit"]["matched_metadata_mismatches"], 0)
        self.assertEqual(report["audit"]["exact_cross_partition_duplicates"], 0)
        for a in report["attempts"]:
            if a["status"] in {"accepted", "rejected"}:
                self.assertEqual(
                    a["status"] == "accepted", all(a["gates"].values())
                )
