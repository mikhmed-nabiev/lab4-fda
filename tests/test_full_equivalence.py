"""Regression against the frozen implementation, checkpoints and metrics."""

import ast
import importlib
import json
import sys
import types
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

import numpy as np
import torch

from src.forecasting.full import training as training_module
from src.forecasting.full.cache import batch_groups, load
from src.forecasting.full.criteria import evidence
from src.forecasting.full.data import (
    apply_measurement_intervention,
    features,
    load_observation,
)
from src.forecasting.full.fit import fit_candidates
from src.forecasting.full.forecast import load_forecaster
from src.forecasting.full.grammar import CHOICES, COHORTS, graph
from src.forecasting.full.metrics import direct, evaluate, summary
from src.forecasting.full.training import MODES, predict
from src.forecasting.scalar.experiment import PARTITIONS

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / ".archive/results/full_collection_v1"
ROOT = BASE / "dataset/primary_v1"

# The frozen archive uses the original flat module names. Redirect only its
# imports while loading it; the current implementation uses explicit packages.
ARCHIVED_IMPORTS = {
    "coupled": "physics.coupled",
    "constrained": "physics.constrained",
    "constitutive": "physics.constitutive",
    "circuits": "physics.circuits",
    "preflight_models": "physics.fit_adapters",
    "scalar_forecast": "forecasting.scalar.forecast",
    "scalar_fit": "forecasting.scalar.fit",
    "scalar_experiment": "forecasting.scalar.experiment",
    "full_grammar": "forecasting.full.grammar",
    "full_fit": "forecasting.full.fit",
    "full_data": "forecasting.full.data",
}


def original_module(name: str) -> types.ModuleType:
    """Load archived source in an isolated module without modifying files."""
    module_name = f"src.frozen_{name}"
    module = types.ModuleType(module_name)
    module.__package__ = "src"
    module.__file__ = str(BASE / "src" / f"{name}.py")
    sys.modules[module_name] = module
    with ZipFile(BASE / ".archive/full_collection_handoff.zip") as archive:
        source = archive.read(f"src/lab4_dataset/{name}.py")
    aliases = {
        f"src.{old}": importlib.import_module(f"src.{new}")
        for old, new in ARCHIVED_IMPORTS.items()
    }
    with mock.patch.dict(sys.modules, aliases):
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


class EquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.report = json.loads((RESULTS / "results.json").read_text())
        cls.saved = json.loads((RESULTS / "predictions.json").read_text())
        cls.traces = json.loads((RESULTS / "trajectories.json").read_text())
        cls.pairs = json.loads((RESULTS / "interventions.json").read_text())

    def assert_numeric_tree(self, a, b):
        if isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_numeric_tree(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_numeric_tree(x, y)
        elif isinstance(a, (float, np.floating)):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-10)
        else:
            self.assertEqual(a, b)

    def test_graphs_and_public_fits_match_archive(self):
        old_grammar = original_module("full_grammar")
        old_data = original_module("full_data")
        old_fit = original_module("full_fit")
        old_experiment = original_module("full_experiment")
        for cohort in COHORTS:
            with self.subTest(cohort=cohort):
                for bits, expected in zip(
                    CHOICES[cohort], old_grammar.GRAPHS[cohort]
                ):
                    self.assertEqual(
                        graph(cohort, bits).to_dict(), expected.to_dict()
                    )
                row = self.saved[f"pde_evidence/train/{cohort}"][0]
                observation = load_observation(ROOT, row["group"], row["id"])
                for current, old in zip(
                    features(observation, cohort),
                    old_data.features(observation, cohort),
                ):
                    np.testing.assert_array_equal(current, old)
                current_fits, _ = fit_candidates(
                    observation, cohort, keep_predictions=True
                )
                previous_fits, _ = old_fit.fit_candidates(
                    observation, cohort, keep_predictions=True
                )
                current_records, previous_records = [], []
                for current, previous in zip(current_fits, previous_fits):
                    a, b = asdict(current), asdict(previous)
                    for x, y in zip(
                        a.pop("prediction") or [], b.pop("prediction") or []
                    ):
                        np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-10)
                    self.assert_numeric_tree(a, b)
                    current_records.append(a)
                    previous_records.append(b)
                previous = old_experiment.evidence(cohort, previous_records)
                current = evidence(cohort, current_records)
                for a, b in zip(current[:3], previous[:3]):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(current[3], previous[3])

    def test_all_saved_probabilities_and_metrics(self):
        """Replay every checkpoint, partition and cohort; recompute all metrics."""
        models = {mode: load_forecaster(RESULTS, mode)[0] for mode in MODES}
        norm = None
        evaluated, interventions = {}, {}
        max_error = 0.0
        observations = 0
        for partition in PARTITIONS:
            datasets, norm = load(RESULTS, partition, norm)
            for cohort, dataset in datasets.items():
                observations += len(dataset["rows"])
                for mode, model in models.items():
                    key = f"{mode}/{partition}/{cohort}"
                    probs = predict(model, dataset, cohort)
                    expected = np.array(self.traces[key])
                    np.testing.assert_allclose(
                        probs, expected, rtol=1e-5, atol=2e-6
                    )
                    max_error = max(
                        max_error, float(np.max(np.abs(probs - expected)))
                    )
                    np.testing.assert_array_equal(
                        probs.argmax(-1), expected.argmax(-1)
                    )
                    evaluated[key], interventions[key] = evaluate(
                        dataset, cohort, probs[:, -1].argmax(-1)
                    )
                key = f"physical/{partition}/{cohort}"
                selected = direct(
                    dataset, cohort, self.report["physical_penalty"]
                )
                evaluated[key], interventions[key] = evaluate(
                    dataset, cohort, selected
                )
        for key in evaluated:
            self.assert_numeric_tree(
                json.loads(json.dumps(evaluated[key])), self.saved[key]
            )
            self.assertEqual(interventions[key], self.pairs[key])
        for mode in (*MODES, "physical"):
            for partition in (*PARTITIONS, "heldout"):
                parts = (
                    PARTITIONS[2:] if partition == "heldout" else (partition,)
                )
                for cohort in (*COHORTS, "all", "competing"):
                    cohorts = (
                        COHORTS
                        if cohort == "all"
                        else (
                            [c for c in COHORTS if len(CHOICES[c]) > 1]
                            if cohort == "competing"
                            else [cohort]
                        )
                    )
                    rows = [
                        r
                        for p in parts
                        for c in cohorts
                        for r in evaluated[f"{mode}/{p}/{c}"]
                    ]
                    pairs = [
                        r
                        for p in parts
                        for c in cohorts
                        for r in interventions[f"{mode}/{p}/{c}"]
                    ]
                    expected = dict(
                        self.report["metrics"][mode][partition][cohort]
                    )
                    expected.pop("parameter_note", None)
                    self.assert_numeric_tree(summary(rows, pairs), expected)
        print(
            f"Replayed {observations} records x {len(models)} checkpoints; "
            f"maximum absolute probability difference {max_error:.3g}"
        )

    def test_measurement_intervention_is_public_and_nonmutating(self):
        row = self.saved["pde_evidence/train/scalar"][0]
        obs = load_observation(ROOT, row["group"], row["id"])
        before = obs.to_dict()
        for kind in ("add_noise", "mask", "shuffle"):
            modified = apply_measurement_intervention(obs, kind, seed=7)
            self.assertEqual(obs.to_dict(), before)
            self.assertEqual(modified.supports.keys(), obs.supports.keys())
            self.assertNotEqual(modified.to_dict(), before)

    def test_training_loss_and_gradients_match_previous_implementation(self):
        """Compare the extracted objective to the archived training loop."""
        with ZipFile(
            BASE / ".archive/source_before_reorganization.zip"
        ) as archive:
            source = archive.read("src/lab4_dataset/full_training.py")
        tree = ast.parse(source)
        batch = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.For)
            and isinstance(node.iter, ast.Name)
            and node.iter.id == "jobs"
        )
        loss_end = next(
            i
            for i, statement in enumerate(batch.body)
            if isinstance(statement, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "loss"
                for target in statement.targets
            )
        )
        original_loss = compile(
            ast.Module(body=batch.body[: loss_end + 1], type_ignores=[]),
            "archived_training_objective",
            "exec",
        )
        datasets, _ = load(RESULTS, "train")
        for cohort in ("scalar", "rlc"):
            with self.subTest(cohort=cohort):
                model, _ = load_forecaster(RESULTS, "pde_evidence")
                archived_model = deepcopy(model)
                data = datasets[cohort]
                indices = batch_groups(data)[0]
                namespace = dict(
                    vars(training_module),
                    model=archived_model,
                    training=datasets,
                    c=cohort,
                    ids=indices,
                )
                exec(original_loss, namespace)
                expected = namespace["loss"]
                actual = training_module.training_loss(
                    model, data, cohort, indices
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                expected.backward()
                actual.backward()
                for parameter, previous in zip(
                    model.parameters(), archived_model.parameters()
                ):
                    torch.testing.assert_close(
                        parameter.grad, previous.grad, rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
