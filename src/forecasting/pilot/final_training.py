"""Train the final matched models with a masked finite-candidate objective."""

import argparse
import json
from collections import Counter, defaultdict
from math import isfinite, log1p
from time import perf_counter

import numpy as np
import torch

from src.forecasting.observation_features import COHORTS
from src.forecasting.physical.collection import (
    FitProblem,
    _selection,
    assess_frozen_graph,
    fit_frozen_graph,
    prefix_length,
)
from src.forecasting.pilot.candidate_supervision import (
    CRITERION_WEIGHT,
    DIVERSITY_TOLERANCE,
    ERROR_CAP,
    PHYSICAL_WEIGHT,
    TEMPERATURE,
    CandidateObjective,
    _candidate_key,
    _criterion_costs,
    _packed,
    decisive_preferences,
)
from src.forecasting.pilot.collection_evaluation import groups
from src.forecasting.pilot.collection_training import (
    ARCHIVED_RESULTS,
    CAPACITY,
    DATA,
    EPOCHS,
    MODES,
    ROOT,
    SEED,
    save,
    train,
)
from src.forecasting.pilot.collection_training import (
    OUTPUT as FROZEN,
)
from src.forecasting.pilot.data import load_splits
from src.forecasting.pilot.evaluation import direct_predictions
from src.forecasting.pilot.model import load_direct_checkpoint
from src.graph import ExpressionDAG
from src.observations import Observation

OUTPUT = ROOT / "results/collection_final_v1"
ARCHIVED_FINAL = ARCHIVED_RESULTS / OUTPUT.name
TARGET_CAPACITY = {k: CAPACITY[k] for k in ("slots", "quantities")}


def _score_physics(fit, cohort):
    """Choose one observable score per cohort and retain failures in the ledger."""
    if cohort == "plate":
        kind, value = fit.residual_kind, fit.residual
    else:
        kind, value = fit.reconstruction_kind, fit.reconstruction_nmse
    if (
        fit.status not in {"ok", "partial_identifiability"}
        or value is None
        or not isfinite(value)
        or value < 0
    ):
        value = None
    return dict(
        fit_status=fit.status,
        score_kind=kind,
        inner_score=value,
        fit_note=fit.message,
        reconstruction_status=fit.reconstruction_status,
    )


def set_costs(entries, comparisons):
    """Only comparable finite scores and unambiguous judgments define costs."""
    by_kind = defaultdict(list)
    for i, c in enumerate(entries):
        if c["inner_score"] is not None:
            by_kind[c["score_kind"]].append(i)
        c.update(physical_cost=None, criterion_cost=None)
    # A single prescribed score kind is used within each cohort.
    if len(by_kind) > 1:
        raise ValueError("Candidate scores use different diagnostics")
    for indices in by_kind.values():
        if len(indices) >= 2:
            for i in indices:
                entries[i]["physical_cost"] = log1p(
                    min(entries[i]["inner_score"], ERROR_CAP)
                ) / log1p(ERROR_CAP)
    supported, decisive = decisive_preferences(comparisons)
    costs, _ = _criterion_costs(len(entries), comparisons)
    for i in {i for pair in decisive for i in pair}:
        entries[i]["criterion_cost"] = costs[i]
    return len(supported), len(decisive)


def local_candidates(observation, cohort, context, seeds):
    entries, indices, evaluations, edges = [], {}, [], []

    def add(g, b, source):
        key = _candidate_key(_packed(g, b, context, **TARGET_CAPACITY))
        if key not in indices:
            indices[key] = len(entries)
            evaluations.append((g, b))
            entries.append(dict(graph=g.to_dict(), bindings=b, sources=[]))
        i = indices[key]
        if source not in entries[i]["sources"]:
            entries[i]["sources"].append(source)
        return i

    parents = {add(g, b, source) for source, g, b in seeds}
    for i in sorted(parents):
        g, b = evaluations[i]
        restrictions = []
        try:
            report, _ = assess_frozen_graph(
                observation, g, b, restrictions=restrictions
            )
        except FitProblem as exc:
            report = {"status": exc.status, "decisions": []}
        entries[i]["assessment_status"] = report["status"]
        for name, decision, reduced in restrictions:
            j = add(reduced, b, "zero_restriction")
            edges.append(dict(full=i, reduced=j, term=name, decision=decision))
        for d in report["decisions"]:
            if not d["supported"]:
                edges.append(
                    dict(
                        full=i,
                        reduced=None,
                        term=d["parameter"],
                        decision="uncertain",
                        reason=d["reason"],
                    )
                )
    selection = _selection(
        observation, cohort, prefix_length(observation, cohort)
    )
    for entry, (g, b) in zip(entries, evaluations, strict=True):
        fit = fit_frozen_graph(selection, g, b, allow_fixed=True)
        entry.update(_score_physics(fit, cohort))
    supported, decisive = set_costs(entries, edges)
    return dict(
        candidates=entries,
        comparisons=edges,
        supported=supported,
        decisive=decisive,
    )


def _training_groups(training):
    """Verify train membership before any candidate is fitted."""
    allowed = {path.name for _, path in groups(("train",))}
    requested = {
        group for split in training.values() for group in split.group_ids
    }
    if requested != allowed:
        raise ValueError(
            "Candidate caching requires all and only frozen training groups"
        )
    return allowed


def build_cache(training):
    allowed = _training_groups(training)
    start = perf_counter()
    models = {m: load_direct_checkpoint(FROZEN / f"{m}.pt")[0] for m in MODES}
    output = {}
    for c, split in training.items():
        forecasts = {
            m: direct_predictions(model, split)[0]
            for m, model in models.items()
        }
        by_group = defaultdict(list)
        for i, group in enumerate(split.group_ids):
            by_group[group].append(i)
        for group, indices in by_group.items():
            assert group in allowed
            path = DATA / "trusted" / group / "public.json"
            public = {
                r["id"]: r for r in json.loads(path.read_text())["observations"]
            }
            if public.keys() != {split.ids[i] for i in indices}:
                raise ValueError(
                    "Candidate ids differ from the frozen training group"
                )
            for i in indices:
                id_ = split.ids[i]
                seeds = [
                    (
                        "truth",
                        ExpressionDAG.from_dict(split.graph_records[i]),
                        split.bindings[i],
                    )
                ]
                errors = {}
                for m, methods in forecasts.items():
                    for decoder, rows in methods.items():
                        d, reason = rows[i]
                        key = f"{m}_{decoder}"
                        if d is not None:
                            seeds.append((key, d.graph, d.field_bindings))
                        else:
                            errors[key] = reason
                output[id_] = local_candidates(
                    Observation.from_dict(public[id_]),
                    c,
                    split.contexts[i],
                    seeds,
                ) | dict(cohort=c, group=group, decode_errors=errors)
        print("Cached", c, len(split.ids), flush=True)
    return dict(observations=output, seconds=perf_counter() - start)


def cache_summary(cache):
    subsets = {c: [] for c in ("all", *COHORTS)}
    for row in cache["observations"].values():
        subsets["all"].append(row)
        subsets[row["cohort"]].append(row)
    result = {}
    for c, rows in subsets.items():
        entries = [entry for row in rows for entry in row["candidates"]]
        contrasts = Counter()
        for row in rows:
            for k in ("physical_cost", "criterion_cost"):
                costs = [d[k] for d in row["candidates"] if d[k] is not None]
                contrasts[k] += int(
                    len(costs) > 1 and np.ptp(costs) > DIVERSITY_TOLERANCE
                )
        result[c] = dict(
            observations=len(rows),
            candidates=len(entries),
            finite_scores=sum(d["inner_score"] is not None for d in entries),
            fit_status=Counter(d["fit_status"] for d in entries),
            sizes=Counter(len(r["candidates"]) for r in rows),
            supported_pairs=sum(r["supported"] for r in rows),
            decisive_pairs=sum(r["decisive"] for r in rows),
            contrasts=contrasts,
        )
    return result


class MixedCandidates:
    """Index the scalar surrogate in the same concatenation order as the batch."""

    def __init__(self, cache, training):
        self.offsets = {}
        objective = None
        count = 0
        for c, split in training.items():
            self.offsets[c] = count
            count += len(split.ids)
            subset = {
                "observations": {
                    id_: cache["observations"][id_] for id_ in split.ids
                }
            }
            chunk = CandidateObjective(subset, split, **TARGET_CAPACITY)
            if objective is None:
                objective = chunk
            else:
                objective.rows.extend(chunk.rows)
        self.objective = objective

    def __call__(self, logits, batches):
        rows = [
            self.offsets[c] + i
            for c, indices in batches.items()
            for i in indices
        ]
        return self.objective(logits, rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reuse-cache", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if any((OUTPUT / f"{m}.pt").exists() for m in MODES):
        raise FileExistsError("Final checkpoints already exist")
    start = perf_counter()
    training, validation, norm, sizes = {}, {}, {}, {}
    for c in COHORTS:
        splits, stats = load_splits(
            DATA, c, ("train", "validation"), collection=True, **TARGET_CAPACITY
        )
        training[c], validation[c] = splits["train"], splits["validation"]
        norm[c] = {k: torch.from_numpy(v) for k, v in stats.items()}
        sizes[c] = {
            k: [len(s.groups), len(s.ids), len(s.pairs)]
            for k, s in splits.items()
        }
    for m in MODES:
        _, previous = load_direct_checkpoint(FROZEN / f"{m}.pt")
        assert all(
            torch.equal(v, previous[c][k])
            for c, s in norm.items()
            for k, v in s.items()
        )
    report = dict(
        load_seconds=perf_counter() - start,
        sizes=sizes,
        models={},
        seed=SEED,
        epochs=EPOCHS,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        capacity=CAPACITY,
        physical_weight=PHYSICAL_WEIGHT,
        criterion_weight=CRITERION_WEIGHT,
        temperature=TEMPERATURE,
        error_cap=ERROR_CAP,
    )
    p = OUTPUT / "train_candidates.json"
    if args.reuse_cache:
        cache = json.loads(p.read_text())
        _training_groups(training)
        for c, s in training.items():
            if any(
                (
                    cache["observations"][i]["cohort"],
                    cache["observations"][i]["group"],
                )
                != (c, g)
                for i, g in zip(s.ids, s.group_ids, strict=True)
            ):
                raise ValueError(
                    "Cache provenance does not match the frozen training split"
                )
        if set(cache["observations"]) != {
            i for s in training.values() for i in s.ids
        }:
            raise ValueError(
                "Candidate cache ids differ from the training split"
            )
    else:
        cache = build_cache(training)
        save(p, cache)
    report.update(cache_seconds=cache["seconds"], cache=cache_summary(cache))
    auxiliary = MixedCandidates(cache, training)
    del cache
    save(OUTPUT / "training.json", report)
    for m, d in MODES.items():
        weights, report["models"][m] = train(
            training, validation, d, auxiliary=auxiliary
        )
        torch.save(
            dict(
                weights=weights,
                diffusivity=d,
                normalization=norm,
                capacity=CAPACITY,
            ),
            OUTPUT / f"{m}.pt",
        )
        save(OUTPUT / "training.json", report)


if __name__ == "__main__":
    main()
