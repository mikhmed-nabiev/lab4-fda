"""Production reservation and checkpoint invariants (no extra physical draws)."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src.data import production as prod
from src.data.calibration import build as cal
from src.physics import fit_adapters as pm


class ProductionTests(unittest.TestCase):
    def test_balance_preserves_reserved_identity(self):
        original = cal.release_manifest("private-test-" + "a" * 64)
        a = original["groups"]
        b = prod.balance(a, original["namespace"])

        def key(s):
            return (
                s["group"],
                s["seed"],
                s["cohort"],
                s["index"],
                s["partition"],
            )

        self.assertEqual({key(s) for s in a}, {key(s) for s in b})
        counts = Counter()
        for co in pm.COHORTS:
            for part, n in cal.RELEASE_SPLITS:
                g = [
                    s for s in b if s["cohort"] == co and s["partition"] == part
                ]
                self.assertEqual(len(g), n)
                self.assertEqual(
                    len({s["profile"] for s in g}), 3 if co == "euler" else 4
                )
                self.assertLessEqual(
                    max(Counter(s["regime"] for s in g).values())
                    - min(Counter(s["regime"] for s in g).values()),
                    1,
                )
                for s in g:
                    counts.update(
                        v
                        for _, v, _, _ in cal.specs_for(
                            s, cal.design_config(s, 0), False
                        )
                    )
        self.assertEqual(
            counts, {"base": 1520, "parameter": 380, "condition": 190}
        )

    def test_exhausted_checkpoint_does_not_retry(self):
        slot = cal.plan("private-test", False)[0]
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p / "trusted").mkdir()
            (p / "private_attempts").mkdir()
            with patch.object(
                cal, "generate_group", return_value=(None, [], None)
            ) as generate:
                self.assertFalse(prod.complete_group(p, slot)["accepted"])
                self.assertEqual(generate.call_count, 3)
                self.assertFalse(prod.complete_group(p, slot)["accepted"])
                self.assertEqual(generate.call_count, 3)
            self.assertEqual(len(prod.checkpoints(p)), 1)
