"""Calibration/release invariants; no production dataset is generated."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.data.calibration import analysis as ca
from src.data.calibration import build as cal
from src.data.preflight import run as pf
from src.dataset import Dataset
from src.observations import Domain, Observation, ObservationBlock
from src.physics import fit_adapters as pm


class CalibrationTests(unittest.TestCase):
    def test_reserved_partitions_and_sibling_counts(self):
        a = cal.plan("calibration-test")
        r = cal.release_manifest("release-test")
        b = r["groups"]
        self.assertEqual(len(a), 96)
        self.assertEqual(len(b), 640)
        self.assertFalse({s["seed"] for s in a} & {s["seed"] for s in b})
        self.assertEqual(len({s["seed"] for s in b}), 640)
        self.assertEqual(sum(len(v) for v in r["partitions"].values()), 640)
        for s in a + b:
            x = cal.design_config(s, 0)
            self.assertEqual(x, cal.design_config(s, 0))
            self.assertEqual(
                len({m for m, _, _, _ in cal.specs_for(s, x, s in a)}),
                len(pm.COHORTS[s["cohort"]]),
            )
        for fold in r["held_out_folds"].values():
            self.assertFalse(
                set(fold["train_groups"]) & set(fold["test_groups"])
            )
        self.assertNotIn(
            "strong_short", {s["profile"] for s in b if s["cohort"] == "euler"}
        )

    def test_inference_partition_filters_structural_pair_topology(self):
        obs = [
            SimpleNamespace(id="a", to_dict=lambda: {"id": "a"}),
            SimpleNamespace(id="b", to_dict=lambda: {"id": "b"}),
        ]
        data = SimpleNamespace(
            observations=obs,
            truth=[
                SimpleNamespace(
                    observation_id="a",
                    provenance={"group": "g", "structure": "M01"},
                ),
                SimpleNamespace(
                    observation_id="b",
                    provenance={"group": "g", "structure": "M02"},
                ),
            ],
            pairs=[SimpleNamespace(id="p", reference="a", modified="b")],
        )
        allowed, pairs = cal.partition_records(
            data,
            [{"group": "g", "partition": "train"}],
            "train",
            held_out="M02",
        )
        self.assertEqual(allowed, ["a"])
        self.assertEqual(pairs, [])
        self.assertEqual(
            cal.inference_view(data, allowed),
            {
                "schema": "lab4-public-v1",
                "observations": [{"id": "a"}],
                "pairs": [],
            },
        )

    def test_common_refinement_is_group_atomic(self):
        slot = next(
            s
            for s in cal.plan("refine-test")
            if s["cohort"] == "euler" and s["index"] == 0
        )
        c = cal.design_config(slot, 0)
        calls = []

        class Result:
            metrics = {}
            generation_seconds = validation_seconds = 0.0

        def fake(mid, c, n, previous=None):
            calls.append((mid, n, previous))
            r = Result()
            r.gates = {"refinement": not (mid == "M15" and n == 256)}
            return r, n

        with patch.object(cal, "euler_level", side_effect=fake):
            objs, history, level = cal.generate_group(slot, c)
        self.assertEqual(level, 512)
        self.assertEqual(len(objs), 2)
        self.assertEqual(
            calls,
            [
                ("M06", 256, None),
                ("M15", 256, None),
                ("M06", 512, 256),
                ("M15", 512, 256),
            ],
        )

    def test_layout_independent_noise_and_roundtrip(self):
        a = np.random.default_rng(3).normal(size=(13, 7, 9))
        b = np.asfortranarray(a)
        d = Domain(
            "grid",
            ("t", "x", "y"),
            ("1", "1", "1"),
            tuple(np.arange(n, dtype=float) for n in a.shape),
        )

        def obs(x):
            return Observation(
                "opaque",
                {"s0": d},
                [
                    ObservationBlock(
                        "q0", "scalar", "1", "response", "s0", (), x
                    )
                ],
            )

        x, y = obs(a), obs(b)
        for kind in ("add_noise", "mask", "shuffle"):
            p, q = (
                pf.perturb(x, "scalar", kind, 4, 0.02, 0.1),
                pf.perturb(y, "scalar", kind, 4, 0.02, 0.1),
            )
            np.testing.assert_array_equal(p[0].values, q[0].values)
        y = Observation.from_dict(x.to_dict())
        np.testing.assert_array_equal(
            pf.perturb(x, "scalar", "add_noise", 4, 0.02, 0.1)[0].values,
            pf.perturb(y, "scalar", "add_noise", 4, 0.02, 0.1)[0].values,
        )

    def test_gl_equivalent_acceleration(self):
        slot = next(
            s
            for s in cal.plan("gl-test")
            if s["cohort"] == "rlc" and s["index"] == 10
        )
        c = cal.design_config(slot, 0)
        t = np.linspace(0, c["T"], 1001)
        for mid in pm.COHORTS["rlc"]:
            p = pm.rlc_parameters(mid, c)
            self.assertLess(
                pm.relative(
                    ca.rlc_fast(mid, p, c, t), pm.gl_response(mid, p, c, t)
                ),
                1e-8,
            )

    def test_calibration_archive_if_complete(self):
        path = (
            Path(__file__).resolve().parents[1]
            / ".archive/dataset/calibration_v1"
        )
        if not (path / "private_manifest.json").exists():
            self.skipTest("Calibration still running")
        m = json.loads((path / "private_manifest.json").read_text())
        self.assertEqual(m["counts"]["attempted"], 96)
        shards = {g["shard"] for g in m["groups"] if g["accepted"]}
        seen = set()
        for shard in shards:
            data = Dataset.load(path / shard)
            group = {
                t.observation_id: t.provenance["group"] for t in data.truth
            }
            self.assertFalse(seen & set(group))
            seen.update(group)
            for p in data.pairs:
                self.assertEqual(group[p.reference], group[p.modified])
            for g in [g for g in m["groups"] if g.get("shard") == shard]:
                self.assertTrue(
                    all(
                        r["accepted"]
                        for r in g["attempts"][-1]["results"]
                        if r["level"] == g["level"]
                    )
                )
        self.assertEqual(len(seen), m["counts"]["observations"])
