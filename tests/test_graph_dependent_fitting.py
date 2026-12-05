"""Verification of graph-only scalar fitting on known and manufactured data."""

import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.forecasting.physical import fit_graph
from src.graph import ExpressionDAG
from src.observations import Domain, Observation, ObservationBlock

PROJECT = Path(__file__).resolve().parents[1]
AXES = ("t", "x", "y")


def manufactured(
    *, a=0.36, b=0.24, c=0.70, damped=False, squared=False, one_mode=False
):
    """Make two known sine modes satisfying a restoring wave equation."""
    time = np.linspace(0, 1.6, 101)
    x = np.linspace(0, 1.1, 19)
    y = np.linspace(0, 0.9, 21)
    values = np.zeros((len(time), len(x), len(y)))
    frequencies = [(1, 1, 1.0), (2, 1, 0.75)]
    damping = b / 2 if damped else 0
    restoring = c if damped else b
    for i, j, amplitude in frequencies[: 1 if one_mode else 2]:
        lx, ly = np.pi * i / x[-1], np.pi * j / y[-1]
        omega = np.sqrt(a * (lx**2 + ly**2) + restoring - damping**2)
        trace = (
            amplitude
            * np.exp(-damping * time)
            * (np.cos(omega * time) + 0.1 * np.sin(omega * time))
        )
        values += (
            trace[:, None, None]
            * np.sin(lx * x)[None, :, None]
            * np.sin(ly * y)[None, None, :]
        )

    graph = ExpressionDAG(AXES)
    u = graph.symbol("displacement", depends_on=AXES)
    speed = graph.symbol("speed_or_a", "parameter")
    if squared:
        speed = graph.operation("power", speed, graph.constant(2))
    lap = graph.operation("laplacian", u, axes=("x", "y"))
    wave = graph.operation("multiply", speed, lap)
    restoring_symbol = graph.symbol("restoring", "parameter")
    term = graph.operation("multiply", restoring_symbol, u)
    if damped:
        gamma = graph.symbol("gamma", "parameter")
        dt = graph.operation("differentiate", u, axis="t", order=1)
        force = graph.operation("multiply", graph.constant(2), gamma, dt)
        wave = graph.operation("subtract", wave, force)
    utt = graph.operation("differentiate", u, axis="t", order=2)
    graph.equation(utt, graph.operation("subtract", wave, term))
    domain = Domain("grid", AXES, ("s", "m", "m"), (time, x, y))
    block = ObservationBlock(
        "measured", "u", "m", "response", "grid", (), values
    )
    return (
        Observation("fixture", {"grid": domain}, [block]),
        graph,
        {"measured": "displacement"},
    )


class GraphFittingTests(unittest.TestCase):
    def test_two_out_of_catalogue_equations(self):
        for damped in (False, True):
            with self.subTest(damped=damped):
                observation, graph, bindings = manufactured(damped=damped)
                fit = fit_graph(observation, graph, bindings)
                self.assertEqual(fit.status, "ok", fit.message)
                self.assertEqual(fit.forward_status, "ok", fit.forward_message)
                self.assertAlmostEqual(
                    fit.effective["speed_or_a"], 0.36, places=4
                )
                self.assertAlmostEqual(
                    fit.effective["restoring"],
                    0.70 if damped else 0.24,
                    places=3,
                )
                if damped:
                    self.assertAlmostEqual(
                        fit.effective["2*gamma"], 0.24, places=3
                    )
                    self.assertAlmostEqual(
                        fit.original["gamma"].value, 0.12, places=3
                    )
                self.assertLess(fit.suffix_forward_nmse, 1e-7)
                self.assertLess(fit.suffix_weak_nmse, 1e-7)

    def test_even_power_and_disconnected_nodes(self):
        observation, graph, bindings = manufactured(squared=True, damped=True)
        inert = graph.symbol("unused", "parameter")
        graph.operation("log", inert)
        original = graph.to_dict()
        fit = fit_graph(observation, graph, bindings)
        self.assertEqual(graph.to_dict(), original)
        self.assertEqual(fit.status, "ok")
        self.assertEqual(fit.equation.inactive_parameters, ("unused",))
        self.assertEqual(fit.equation.inactive_nodes, (inert, inert + 1))
        self.assertAlmostEqual(fit.effective["speed_or_a**2"], 0.36, places=4)
        speed = fit.original["speed_or_a"]
        self.assertIsNone(speed.value)
        self.assertEqual(speed.status, "sign_ambiguous")
        self.assertAlmostEqual(speed.magnitude, 0.6, places=4)

    def test_suffix_has_no_effect_on_estimates_or_forward_solution(self):
        observation, graph, bindings = manufactured(damped=True)
        fit = fit_graph(observation, graph, bindings)
        block = observation.blocks[0]
        cut = max(8, int(0.65 * len(block.values)))
        values = block.values.copy()
        values[cut:] *= 3
        changed = replace(observation, blocks=[replace(block, values=values)])
        replay = fit_graph(changed, graph, bindings)
        self.assertEqual(fit.effective, replay.effective)
        np.testing.assert_array_equal(fit.prediction, replay.prediction)
        self.assertGreater(replay.suffix_forward_nmse, 0.4)

    def test_rejection_stages(self):
        observation, graph, bindings = manufactured(one_mode=True)
        fit = fit_graph(observation, graph, bindings)
        self.assertEqual(
            (fit.status, fit.rank, fit.columns), ("rank_deficient", 1, 2)
        )
        self.assertEqual(
            fit_graph(observation, graph, {}).status, "binding_error"
        )
        graph.equations = [(0, 0)]
        self.assertEqual(
            fit_graph(observation, graph, bindings).status,
            "degenerate_equation",
        )
        square = graph.operation("multiply", 0, 0)
        graph.equations = [(0, square)]
        self.assertEqual(
            fit_graph(observation, graph, bindings).status, "unsupported_graph"
        )
        graph.equations = [(0, 999)]
        self.assertEqual(
            fit_graph(observation, graph, bindings).status, "invalid_graph"
        )

    def test_static_fit_exposes_forward_limit(self):
        observation, _, bindings = manufactured(one_mode=True)
        graph = ExpressionDAG(AXES)
        u = graph.symbol("displacement", depends_on=AXES)
        a = graph.symbol("a", "parameter")
        dx = graph.operation("differentiate", u, axis="x", order=1)
        dxx = graph.operation("differentiate", dx, axis="x", order=1)
        graph.equation(dxx, graph.operation("multiply", a, u))
        fit = fit_graph(observation, graph, bindings)
        self.assertEqual(fit.status, "ok")
        self.assertAlmostEqual(fit.effective["a"], -((np.pi / 1.1) ** 2))
        self.assertEqual(fit.forward_status, "forward_unsupported")
        self.assertIsNone(fit.prediction)

    def test_committed_dag_fit_without_catalogue_or_family_fitter(self):
        rows = json.loads(
            (
                PROJECT / ".archive/results/scalar_direct_v1/predictions.json"
            ).read_text()
        )
        row = next(
            row
            for row in rows["interpolation"]["pde_constrained"]
            if row["exact"]
        )
        group = PROJECT / "dataset/primary_v1/trusted" / row["group"]
        script = """
import json
import sys
from importlib.abc import MetaPathFinder
from pathlib import Path

class NoCatalogue(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ('src.physics', 'src.forecasting.full.grammar',
                   'src.forecasting.scalar', 'src.forecasting.full.fitting.waves')
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError(fullname)

sys.meta_path.insert(0, NoCatalogue())
from src.forecasting.physical import fit_graph
from src.graph import ExpressionDAG
from src.observations import Observation

group, id_ = Path(sys.argv[1]), sys.argv[2]
public = json.loads((group / 'public.json').read_text())['observations']
private = json.loads((group / 'private.json').read_text())['truth']
o = Observation.from_dict(next(x for x in public if x['id'] == id_))
t = next(x for x in private if x['observation_id'] == id_)
fit = fit_graph(o, ExpressionDAG.from_dict(t['graph']), t['field_bindings'])
assert fit.status == 'ok' and fit.forward_status == 'ok'
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(group), row["id"]],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
