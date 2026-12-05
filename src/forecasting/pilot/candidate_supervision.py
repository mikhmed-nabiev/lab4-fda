"""Training-only physical comparisons over local typed graph candidates."""

import json
from collections import Counter
from dataclasses import replace
from math import isfinite, log1p
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.forecasting.physical.criterion import (
    _selection_observation,
    assess_graph,
)
from src.forecasting.physical.equation import compile_equation
from src.forecasting.physical.scalar import fit_graph
from src.forecasting.pilot.data import Split, _targets
from src.forecasting.pilot.evaluation import direct_predictions
from src.forecasting.pilot.training import structural_loss
from src.forecasting.structure import DecodedGraph, encode_graph
from src.graph import ExpressionDAG
from src.observations import Observation

ERROR_CAP = 20.0
TEMPERATURE = 0.25
PHYSICAL_WEIGHT = 0.30
CRITERION_WEIGHT = 0.25
DIVERSITY_TOLERANCE = 1e-6


def _physical_status(fit):
    error = fit.suffix_forward_nmse if fit else None
    scored = (
        fit is not None
        and fit.status == fit.forward_status == "ok"
        and error is not None
        and isfinite(error)
        and error >= 0
    )
    return {
        "physical_cost": log1p(min(error, ERROR_CAP)) / log1p(ERROR_CAP)
        if scored
        else 1.0,
        "inner_forward_nmse": error if scored else None,
        "fit_status": fit.status if fit else "not_attempted",
        "forward_status": fit.forward_status if fit else "not_attempted",
    }


def _packed(graph, bindings, context, **capacity):
    return _targets(encode_graph(graph, bindings, context=context), **capacity)


def _candidate_key(packed):
    # Include binding pointers and ignore display names. Tensor order is fixed.
    return tuple(np.asarray(value).tobytes() for value in packed.values())


def decisive_preferences(comparisons):
    """Return supported pairs and unambiguous pair-to-loser decisions."""
    preference = {}
    supported = set()
    for edge in comparisons:
        parent, reduced = edge["full"], edge["reduced"]
        if reduced is None or parent == reduced:
            continue
        pair = tuple(sorted((parent, reduced)))
        supported.add(pair)
        name = edge["decision"]
        if name in {"retain", "remove"}:
            loser = reduced if name == "retain" else parent
            preference.setdefault(pair, set()).add(loser)
    return supported, {
        pair: next(iter(losers))
        for pair, losers in preference.items()
        if len(losers) == 1
    }


def _criterion_costs(count, comparisons):
    """Penalize the disfavored endpoint of each unambiguous local judgment."""
    supported, decisive = decisive_preferences(comparisons)
    costs = np.bincount(list(decisive.values()), minlength=count) / max(
        len(decisive), 1
    )
    return costs.tolist(), {
        "supported": len(supported),
        "decisive": len(decisive),
        "uncertain_or_conflicting": len(supported) - len(decisive),
    }


def _local_candidates(observation, context, seeds):
    entries = []
    indices = {}
    comparisons = []
    assessments = []

    def add(graph, bindings, source):
        key = _candidate_key(_packed(graph, bindings, context))
        if key not in indices:
            indices[key] = len(entries)
            entries.append(
                {
                    "graph": graph.to_dict(),
                    "bindings": bindings,
                    "sources": [],
                    "assessment_status": "restriction_only",
                    **_physical_status(None),
                }
            )
        index = indices[key]
        if source not in entries[index]["sources"]:
            entries[index]["sources"].append(source)
        return index

    # Deduplicate before assessment as well as after generating restrictions.
    unique_seeds = {}
    for source, candidate in seeds:
        index = add(candidate.graph, candidate.field_bindings, source)
        unique_seeds.setdefault(index, candidate)
    fit_calls = 0
    for parent, candidate in unique_seeds.items():
        graph, bindings = candidate.graph, candidate.field_bindings
        result = assess_graph(observation, graph, bindings)
        assessments.append(
            {
                "candidate": parent,
                "status": result.status,
                "message": result.message,
            }
        )
        fit = result.original_fit
        if result.status == "no_candidates":
            eq = compile_equation(graph, allow_fixed=True)
            prefix, _ = _selection_observation(observation, eq, bindings)
            fit = fit_graph(prefix, graph, bindings, allow_fixed=True)
        fit_calls += fit is not None
        entries[parent].update(
            _physical_status(fit), assessment_status=result.status
        )
        for decision in result.decisions:
            reduced = None
            if decision.supported and decision.graph is not None:
                reduced = add(decision.graph, bindings, "zero_restriction")
                if reduced not in unique_seeds:
                    entries[reduced].update(_physical_status(decision.refit))
                fit_calls += decision.refit is not None
            comparisons.append(
                {
                    "full": parent,
                    "reduced": reduced,
                    "term": decision.coefficient.name,
                    "decision": decision.decision,
                    "reason": decision.reason,
                    "z": decision.z,
                    "inner_forward_delta": decision.delta,
                }
            )
    costs, evidence = _criterion_costs(len(entries), comparisons)
    for row, cost in zip(entries, costs):
        row["criterion_cost"] = cost
    return {
        "candidates": entries,
        "comparisons": comparisons,
        "assessments": assessments,
        "pair_evidence": evidence,
        "fit_calls": fit_calls,
    }


def _training_observations(root, split):
    groups = json.loads((root / "private_reservation.json").read_text())[
        "groups"
    ]
    allowed = {
        row["group"]
        for row in groups
        if row["partition"] == "train" and row["cohort"] == "scalar"
    }
    requested = set(split.group_ids)
    if not requested <= allowed:
        raise ValueError(
            "Candidate caching only accepts scalar training groups"
        )
    rows = {}
    for group in sorted(requested):
        path = root / "trusted" / group / "public.json"
        for item in json.loads(path.read_text())["observations"]:
            obs = Observation.from_dict(item)
            rows[obs.id] = obs
    if rows.keys() != set(split.ids):
        raise ValueError(
            "Candidate cache requires the complete frozen scalar training split"
        )
    return rows


def build_cache(root: Path, split: Split, frozen_pde) -> dict:
    """Use frozen fit-free seeds, then assess their local restrictions once."""
    start = perf_counter()
    observations = _training_observations(root, split)
    forecasts, times = direct_predictions(frozen_pde, split)
    rows = {}
    for i, id_ in enumerate(split.ids):
        truth = DecodedGraph(
            ExpressionDAG.from_dict(split.graph_records[i]), split.bindings[i]
        )
        seeds = [("truth", truth)]
        failures = {}
        for decoder, predictions in forecasts.items():
            graph, error = predictions[i]
            if graph is None:
                failures[decoder] = error
            else:
                seeds.append((f"frozen_{decoder}", graph))
        rows[id_] = _local_candidates(
            observations[id_], split.contexts[i], seeds
        )
        rows[id_]["frozen_decode_errors"] = failures
    return {
        "observations": rows,
        "frozen_inference_seconds": times,
        "seconds": perf_counter() - start,
    }


def cache_summary(cache):
    """Count structural diversity and cost contrasts separately."""
    examples = list(cache["observations"].values())
    sets = [row["candidates"] for row in examples]
    contrast = {
        cost: int(
            sum(
                np.ptp([c[cost] for c in group]) > DIVERSITY_TOLERANCE
                for group in sets
            )
        )
        for cost in ("physical_cost", "criterion_cost")
    }
    return {
        "records": len(sets),
        "size_histogram": dict(sorted(Counter(map(len, sets)).items())),
        "mean_candidates": float(np.mean([len(group) for group in sets])),
        "total_candidates": sum(map(len, sets)),
        "fit_calls": sum(r["fit_calls"] for r in examples),
        "comparative_physical": contrast["physical_cost"],
        "comparative_criterion": contrast["criterion_cost"],
        "contrast_tolerance": DIVERSITY_TOLERANCE,
        "frozen_valid": {
            decoder: sum(
                decoder not in row["frozen_decode_errors"] for row in examples
            )
            for decoder in ("raw", "constrained")
        },
        "scored_inner_forward": sum(
            c["inner_forward_nmse"] is not None for s in sets for c in s
        ),
        "assessment_statuses": dict(
            Counter(r["assessment_status"] for group in sets for r in group)
        ),
        "criterion_evidence": {
            key: sum(r["pair_evidence"][key] for r in examples)
            for key in ("supported", "decisive", "uncertain_or_conflicting")
        },
        "seconds": cache["seconds"],
    }


def expected_costs(logits, target, groups, costs):
    """Compute per-record expectations from final-step candidate compatibility."""
    loss = structural_loss(logits, target, per_row=True)[:, -1]
    values = []
    for chunk, cost in zip(loss.split(groups), costs.split(groups)):
        scores = -chunk / TEMPERATURE
        # Missing costs must not contribute probability mass or gradients.
        supported = torch.isfinite(cost)
        scores = (
            scores[:, None].expand_as(cost).masked_fill(~supported, -torch.inf)
        )
        scores = scores.masked_fill(~supported.any(dim=0), 0)
        values.append(
            (scores.softmax(dim=0) * cost.detach().nan_to_num()).sum(dim=0)
        )
    return torch.stack(values)


class CandidateObjective:
    """Hold fixed structural targets and cost tensors for one training split."""

    def __init__(self, cache: dict, training: Split, **capacity):
        self.rows = []
        if set(cache["observations"]) != set(training.ids):
            raise ValueError(
                "Cached candidates do not match the training split"
            )
        for id_, context in zip(training.ids, training.contexts):
            candidates = cache["observations"][id_]["candidates"]
            if len(candidates) < 2:
                self.rows.append(None)
                continue
            costs = torch.tensor(
                [
                    [
                        float("nan") if c[k] is None else c[k]
                        for k in ("physical_cost", "criterion_cost")
                    ]
                    for c in candidates
                ]
            )
            if not any(
                v.numel() > 1 and (v.max() - v.min() > DIVERSITY_TOLERANCE)
                for col in costs.T
                if (v := col[col.isfinite()]).numel()
            ):
                self.rows.append(None)
                continue
            targets = [
                _packed(
                    ExpressionDAG.from_dict(c["graph"]),
                    c["bindings"],
                    context,
                    **capacity,
                )
                for c in candidates
            ]
            packed = {
                key: torch.from_numpy(
                    np.stack([t[key] for t in targets])
                ).long()
                for key in targets[0]
            }
            self.rows.append((packed, costs))

    def __call__(self, logits, indices):
        active = [
            (i, self.rows[row])
            for i, row in enumerate(indices)
            if self.rows[row] is not None
        ]
        if not active:
            return logits.node_count.new_zeros(())
        groups = [len(item[1]) for _, item in active]
        selection = [
            i for ((i, _), count) in zip(active, groups) for _ in range(count)
        ]
        factors = {
            key: getattr(logits, key)[selection, -1:]
            for key in (
                "node_count",
                "equation_count",
                "operands",
                "roots",
                "bindings",
            )
        }
        final = replace(
            logits,
            nodes={key: x[selection, -1:] for key, x in logits.nodes.items()},
            **factors,
        )
        targets = {
            key: torch.cat([item[0][key] for _, item in active])
            for key in active[0][1][0]
        }
        costs = torch.cat([item[1] for _, item in active])
        totals = expected_costs(final, targets, groups, costs).sum(dim=0)
        return (
            PHYSICAL_WEIGHT * totals[0] + CRITERION_WEIGHT * totals[1]
        ) / len(indices)
