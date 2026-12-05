"""Verify Lab 2 zero restrictions on typed graphs and isolated prefix data."""

import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

from test_graph_dependent_fitting import manufactured

from src.forecasting.physical.criterion import Decision, _classify, assess_graph
from src.forecasting.physical.equation import Coefficient, compile_equation
from src.forecasting.physical.scalar import GraphFit, fit_graph, fitting_cut
from src.graph import ExpressionDAG

PROJECT = Path(__file__).resolve().parents[1]


class GraphStructuralCriterionTests(unittest.TestCase):
    def test_extra_null_term_is_removed_with_a_refit(self):
        observation, graph, bindings = manufactured(b=0)
        result = assess_graph(observation, graph, bindings)
        decisions = {row.coefficient.name: row for row in result.decisions}
        self.assertEqual(decisions["restoring"].decision, "remove")
        self.assertEqual(decisions["speed_or_a"].decision, "retain")
        self.assertEqual(result.selected, "restoring")
        self.assertEqual(result.graph.parameters, ("speed_or_a",))
        self.assertEqual(graph.parameters, ("speed_or_a", "restoring"))
        self.assertLess(len(result.graph.nodes), len(graph.nodes))
        fit = fit_graph(observation, result.graph, bindings)
        self.assertLess(fit.suffix_forward_nmse, 1e-7)

        observation, graph, bindings = manufactured(damped=True, c=0)
        result = assess_graph(observation, graph, bindings)
        self.assertEqual(result.selected, "restoring")
        decisions = {
            row.coefficient.name: row.decision for row in result.decisions
        }
        self.assertEqual(decisions["2*gamma"], "retain")
        self.assertEqual(decisions["speed_or_a"], "retain")
        self.assertLess(
            fit_graph(observation, result.graph, bindings).suffix_forward_nmse,
            1e-7,
        )

    def test_rank_deficient_graph_abstains_after_supported_refits(self):
        observation, graph, bindings = manufactured(one_mode=True)
        result = assess_graph(observation, graph, bindings)
        self.assertEqual(result.status, "rank_deficient")
        self.assertIs(result.graph, graph)
        self.assertEqual(len(result.decisions), 2)
        for decision in result.decisions:
            self.assertEqual(decision.decision, "uncertain")
            self.assertEqual(decision.reason, "full_rank_deficient")
            self.assertEqual(decision.refit.status, "ok")

    def test_outer_suffix_values_leave_all_decisions_unchanged(self):
        observation, graph, bindings = manufactured(b=0)
        original = assess_graph(observation, graph, bindings)
        block = observation.blocks[0]
        values = block.values.copy()
        values[fitting_cut(len(values)) :] += 17
        perturbed = replace(observation, blocks=[replace(block, values=values)])
        replay = assess_graph(perturbed, graph, bindings)
        self.assertEqual(original.selected, replay.selected)
        self.assertEqual(original.graph.to_dict(), replay.graph.to_dict())
        self.assertEqual(
            [(d.estimate, d.z, d.delta) for d in original.decisions],
            [(d.estimate, d.z, d.delta) for d in replay.decisions],
        )

    def test_unreachable_branch_is_preserved(self):
        observation, graph, bindings = manufactured(b=0)
        hidden = graph.symbol("ghost", "parameter")
        graph.operation("log", hidden)
        result = assess_graph(observation, graph, bindings)
        self.assertEqual(result.selected, "restoring")
        self.assertEqual(
            compile_equation(result.graph).inactive_parameters, ("ghost",)
        )
        self.assertTrue(any(n.op == "log" for n in result.graph.nodes))
        self.assertTrue(
            all(d.coefficient.name != "ghost" for d in result.decisions)
        )

    def test_reused_coefficient_is_one_joint_candidate(self):
        observation, graph, bindings = manufactured(b=0)
        old_left, old_rhs = graph.equations[0]
        p = next(i for i, n in enumerate(graph.nodes) if n.name == "restoring")
        dt = graph.operation("differentiate", 0, axis="t", order=1)
        shared = graph.operation("multiply", p, dt)
        rhs = graph.operation("subtract", old_rhs, shared)
        graph.equations = [(old_left, rhs)]
        result = assess_graph(observation, graph, bindings)
        (candidate,) = [
            d for d in result.decisions if d.coefficient.name == "restoring"
        ]
        self.assertEqual(
            set(candidate.coefficient.terms), {(0, 0, 0), (1, 0, 0)}
        )
        self.assertEqual(candidate.graph.parameters, ("speed_or_a",))

    def test_coupled_and_temporal_restrictions_abstain(self):
        observation, _, bindings = manufactured(b=0)
        graph = ExpressionDAG(("t", "x", "y"))
        u = graph.symbol("displacement", depends_on=graph.coordinates)
        a = graph.symbol("a", "parameter")
        b = graph.symbol("b", "parameter")
        dt = graph.operation("differentiate", u, axis="t", order=1)
        dtt = graph.operation("differentiate", u, axis="t", order=2)
        lap = graph.operation("laplacian", u, axes=("x", "y"))
        graph.equation(dtt, graph.operation("multiply", a, b, lap))
        coupled = assess_graph(observation, graph, bindings)
        self.assertEqual(
            coupled.decisions[0].reason, "coupled_parameterization"
        )
        graph.equations = [
            (
                graph.operation("add", dt, graph.operation("multiply", a, dtt)),
                graph.operation("multiply", b, lap),
            )
        ]
        protected = assess_graph(observation, graph, bindings)
        (essential,) = [
            d for d in protected.decisions if d.coefficient.name == "a"
        ]
        self.assertEqual(essential.decision, "uncertain")
        self.assertEqual(essential.reason, "essential_temporal_order")

    def test_fixed_zero_restriction_and_invalid_inputs(self):
        observation, graph, bindings = manufactured(b=0)
        left, rhs = graph.equations[0]
        wave = graph.nodes[rhs].args[0]
        graph.equations = [(left, wave)]
        result = assess_graph(observation, graph, bindings)
        (only,) = result.decisions
        self.assertEqual(only.refit.status, "ok")
        self.assertEqual(only.refit.columns, 0)
        self.assertEqual(only.refit.forward_status, "ok")
        self.assertEqual(only.decision, "retain")
        self.assertEqual(
            assess_graph(observation, graph, {}).status, "binding_error"
        )
        square = graph.operation("multiply", 0, 0)
        graph.equations = [(left, square)]
        self.assertEqual(
            assess_graph(observation, graph, bindings).status,
            "unsupported_graph",
        )
        graph.equations = [(0, 999)]
        self.assertEqual(
            assess_graph(observation, graph, bindings).status, "invalid_graph"
        )

    def test_signed_null_veto_and_reliability(self):
        signed = Coefficient(1, (("w", 1),), {(0, 0, 0): 1})
        full = GraphFit(
            "ok",
            effective={"w": -3},
            effective_sd={"w": 1},
            condition=1,
            suffix_forward_nmse=0.1,
        )
        row = Decision(signed, refit=GraphFit("ok", suffix_forward_nmse=0.1))
        _classify(row, full)
        self.assertEqual((row.decision, row.z), ("retain", -3))
        full.effective["w"] = -0.25
        row = Decision(signed, refit=GraphFit("ok", suffix_forward_nmse=0.12))
        _classify(row, full)
        self.assertEqual((row.decision, row.reason), ("retain", "forward_veto"))
        full.effective_sd["w"] = None
        row = Decision(signed, refit=GraphFit("ok", suffix_forward_nmse=0.12))
        _classify(row, full)
        self.assertEqual(
            (row.decision, row.reason), ("uncertain", "unreliable_uncertainty")
        )
        nonnegative = Coefficient(1, (("w", 2),), {(0, 0, 0): 1})
        full.effective = {"w**2": 0.25}
        full.effective_sd = {"w**2": 1.0}
        row = Decision(
            nonnegative, refit=GraphFit("ok", suffix_forward_nmse=0.1)
        )
        _classify(row, full)
        self.assertEqual(
            (row.decision, row.reason),
            ("uncertain", "near_nonnegative_boundary"),
        )

    def test_assessment_runs_with_closed_set_imports_blocked(self):
        script = """
import sys
from importlib.abc import MetaPathFinder

class NoCatalogue(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ('src.physics', 'src.forecasting.full.grammar',
                   'src.forecasting.full.criteria', 'src.forecasting.scalar')
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError(fullname)

sys.meta_path.insert(0, NoCatalogue())
sys.path.insert(0, 'tests')
from test_graph_dependent_fitting import manufactured
from src.forecasting.physical.criterion import assess_graph
observation, graph, bindings = manufactured(b=0)
result = assess_graph(observation, graph, bindings)
assert result.selected == 'restoring'
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
