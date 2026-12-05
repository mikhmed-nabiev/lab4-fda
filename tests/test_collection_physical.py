"""Check fit dispatch, restricted graphs and held-out response isolation."""

import json
import unittest
from dataclasses import replace

import numpy as np

from src.forecasting.full.grammar import GRAPHS
from src.forecasting.observation_features import acquisition
from src.forecasting.physical.collection import (
    assess_frozen_graph,
    closed_bindings,
    fit_frozen_graph,
    match_adapter,
    prefix_length,
)
from src.forecasting.physical.equation import FitProblem
from src.forecasting.pilot.collection_evaluation import (
    DATA,
    OUTPUT,
    PARTITIONS,
    groups,
)
from src.forecasting.pilot.data import graph_key
from src.forecasting.structure import decode_graph, encode_graph
from src.graph import ExpressionDAG
from src.observations import Observation


class CollectionPhysicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.observations = {}
        for _, path in groups(PARTITIONS[2:]):
            raw = json.loads((path / "public.json").read_text())[
                "observations"
            ][0]
            o = Observation.from_dict(raw)
            cls.observations.setdefault(acquisition(o), o)
            if len(cls.observations) == 8:
                break

    def test_adapter_proves_rooted_equivalence_and_binding_order(self):
        for c, alternatives in GRAPHS.items():
            o = self.observations[c]
            for g in alternatives:
                b = closed_bindings(o, g)
                expected = match_adapter(o, g, b)
                enc = encode_graph(g, b)
                enc.symbol_names.clear()
                d = decode_graph(enc)
                before = d.graph.to_dict()
                d.graph.symbol("unrelated", "parameter")
                result = match_adapter(o, d.graph, d.field_bindings)
                self.assertEqual(result.options, expected.options)
                self.assertEqual(set(result.names), set(expected.names))
                self.assertEqual(
                    d.graph.to_dict()["equations"], before["equations"]
                )
                if c == "maxwell":
                    swapped = dict(
                        zip(
                            d.field_bindings,
                            reversed(tuple(d.field_bindings.values())),
                            strict=True,
                        )
                    )
                    with self.assertRaisesRegex(
                        FitProblem, "solver's measurement"
                    ):
                        match_adapter(o, d.graph, swapped)

    def test_same_schema_does_not_imply_a_fitter(self):
        o = self.observations["ns"]
        g = ExpressionDAG.from_dict(GRAPHS["ns"][0].to_dict())
        b = closed_bindings(o, g)
        i, _ = g.equations[0]
        g.equations[0] = (i, i)
        self.assertEqual(fit_frozen_graph(o, g, b).status, "unsupported_graph")
        self.assertEqual(fit_frozen_graph(o, None, {}).status, "invalid_decode")
        self.assertEqual(
            assess_frozen_graph(o, g, b)[0]["status"], "unsupported_graph"
        )

    def test_suffix_responses_cannot_change_fit_or_criterion(self):
        for cohort, index in (
            ("rlc", 1),
            ("yeoh", 1),
            ("plate", 1),
            ("plate", 2),
        ):
            with self.subTest(cohort=cohort, index=index):
                o = self.observations[cohort]
                g = GRAPHS[cohort][index]
                b = closed_bindings(o, g)
                cut = prefix_length(o, cohort)
                blocks = []
                for block in o.blocks:
                    if block.role != "response":
                        blocks.append(block)
                        continue
                    n = len(block.values)
                    stop = n * cut // (cut + 1) if cohort == "plate" else cut
                    values = block.values.copy()
                    values[stop:] *= 1.015
                    mask = (
                        np.ones(values.shape, bool)
                        if block.mask is None
                        else block.mask.copy()
                    )
                    mask[stop - 1] = False
                    blocks.append(replace(block, values=values, mask=mask))
                perturbed = replace(o, blocks=blocks)
                original = replace(
                    o,
                    blocks=[
                        replace(a, mask=b.mask)
                        for a, b in zip(o.blocks, blocks, strict=True)
                    ],
                )
                full = fit_frozen_graph(original, g, b)
                other = fit_frozen_graph(perturbed, g, b)
                self.assertTrue(full.parameters)
                self.assertEqual(full.parameters, other.parameters)
                self.assertEqual(full.rank, other.rank)
                self.assertEqual(
                    assess_frozen_graph(original, g, b)[0],
                    assess_frozen_graph(perturbed, g, b)[0],
                )
                for key, value in full.predictions.items():
                    np.testing.assert_array_equal(value, other.predictions[key])

    def test_failed_gent_suffix_keeps_the_prefix_estimate(self):
        o = self.observations["plate"]
        g = GRAPHS["plate"][1]
        b = closed_bindings(o, g)
        original = fit_frozen_graph(o, g, b)
        self.assertTrue(original.parameters)
        u = o.blocks[0]
        final = o.supports["s0"].coordinates[:, 0]
        values = u.values.copy()
        values[final == final[-1]] *= 1000
        perturbed = replace(
            o, blocks=[replace(u, values=values), *o.blocks[1:]]
        )
        result = fit_frozen_graph(perturbed, g, b)
        self.assertEqual(result.parameters, original.parameters)
        self.assertIsNone(result.residual)
        self.assertIn("held-out force balance unavailable", result.message)

    def test_verified_restrictions_and_nonregular_null(self):
        for c, i in (("rlc", 1), ("yeoh", 1), ("plate", 2)):
            o, g = self.observations[c], GRAPHS[c][i]
            before = graph_key(g)
            a, new = assess_frozen_graph(o, g, closed_bindings(o, g))
            self.assertTrue(a["decisions"][0]["supported"])
            self.assertIn(
                a["decisions"][0]["decision"], {"retain", "uncertain"}
            )
            self.assertIsNone(new)
            self.assertEqual(graph_key(g), before)
        o, g = self.observations["acoustics"], GRAPHS["acoustics"][1]
        a, _ = assess_frozen_graph(o, g, closed_bindings(o, g))
        self.assertFalse(a["decisions"][0]["supported"])
        self.assertIn("unidentified", a["decisions"][0]["reason"])

    def test_example_comes_from_frozen_predictions(self):
        saved = json.loads((OUTPUT / "predictions.json").read_text())
        row = next(
            x
            for x in saved["rows"]
            if x["cohort"] == "scalar" and "index" in x["pde"]
        )
        raw = json.loads(
            (DATA / "trusted" / row["group"] / "public.json").read_text()
        )
        o = Observation.from_dict(
            next(x for x in raw["observations"] if x["id"] == row["id"])
        )
        item = saved["graphs"][row["pde"]["index"]]
        f = fit_frozen_graph(
            o, ExpressionDAG.from_dict(item["graph"]), item["bindings"]
        )
        self.assertEqual(f.method, "generic_scalar")
        self.assertEqual(f.reconstruction_status, "ok")
        self.assertIsNotNone(f.residual)
