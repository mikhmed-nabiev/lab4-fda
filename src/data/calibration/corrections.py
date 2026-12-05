"""Bound correction overlay: preserve original calibration shards and lineage.

Only affected parameter siblings are regenerated, at the common accepted
resolution of their already-validated base group. No new independent groups.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from src.data.calibration import build as cal
from src.dataset import Dataset, GroundTruth, Intervention, Pair
from src.physics import fit_adapters as pm


def effective_groups(path):
    """Read the selected calibration exactly once per independent group."""
    path = Path(path)
    m = json.loads((path / "private_manifest.json").read_text())
    cor = json.loads((path / "private_corrections.json").read_text())["groups"]
    cached_shard = None
    cached = None
    for g in m["groups"]:
        if not g["accepted"]:
            continue
        gid = g["group"]
        if gid in cor:
            yield Dataset.load(path / cor[gid]["replacement_shard"])
            continue
        if g["shard"] != cached_shard:
            cached = Dataset.load(path / g["shard"])
            cached_shard = g["shard"]
        truth = [t for t in cached.truth if t.provenance["group"] == gid]
        ids = {t.observation_id for t in truth}
        pairs = [
            p for p in cached.pairs if p.reference in ids and p.modified in ids
        ]
        pids = {p.id for p in pairs}
        yield Dataset(
            [o for o in cached.observations if o.id in ids],
            pairs,
            truth,
            [i for i in cached.interventions if i.pair_id in pids],
        )


def run(path, group_ids=None):
    path = Path(path)
    results = {}
    if group_ids is None:
        audit = json.loads((path / "private_audit.json").read_text())
        original = json.loads((path / "private_manifest.json").read_text())
        flagged = {r["group"] for r in audit["parameter_regime_corrections"]}
        groups = original["groups"]
    else:
        flagged = set(group_ids)
        groups = [
            json.loads((path / "private_groups" / (gid + ".json")).read_text())
            for gid in flagged
        ]
    if flagged:
        (path / "corrections").mkdir(exist_ok=True)
    for g in groups:
        if g["group"] not in flagged:
            continue
        gid = g["group"]
        co = g["cohort"]
        level = g["level"]
        s = perf_counter()
        old = Dataset.load(path / g["shard"])
        report = path / "corrections" / gid / "private_correction.json"
        if report.exists():
            results[gid] = json.loads(report.read_text())
            continue
        ids = {
            t.observation_id for t in old.truth if t.provenance["group"] == gid
        }
        excluded = {
            t.observation_id
            for t in old.truth
            if t.observation_id in ids
            and t.provenance["variant"] == "parameter"
        }
        obs = [o for o in old.observations if o.id in ids - excluded]
        truth = [t for t in old.truth if t.observation_id in ids - excluded]
        pairs = [
            p
            for p in old.pairs
            if p.reference in ids - excluded and p.modified in ids - excluded
        ]
        pids = {p.id for p in pairs}
        ivs = [i for i in old.interventions if i.pair_id in pids]
        data = Dataset(obs, pairs, truth, ivs)
        base = {
            t.provenance["structure"]: t
            for t in truth
            if t.provenance["kind"] == "generated"
            and t.provenance["variant"] == "base"
        }
        candidates = []
        rows = []
        for mid, bt in base.items():
            c, key = cal.parameter_config(co, mid, bt.provenance["config"])
            row = dict(structure=mid, config=c, level=level)
            try:
                if co == "euler":
                    r, _ = cal.euler_level(mid, c, level)
                else:
                    r = pm.GENERATORS[co](
                        mid,
                        {**c, "internal_factor": level} if co == "rlc" else c,
                    )
                row.update(
                    gates=r.gates,
                    metrics=r.metrics,
                    accepted=all(r.gates.values()),
                    generation_seconds=r.generation_seconds,
                    validation_seconds=r.validation_seconds,
                )
                if row["accepted"]:
                    candidates.append((mid, bt, c, r))
            except Exception as e:
                row.update(accepted=False, error=f"{type(e).__name__}: {e}")
            rows.append(row)
        accepted = len(candidates) == len(base)
        if accepted:
            for mid, bt, c, r in candidates:
                oid = cal.opaque(gid, mid, "parameter_corrected")
                new = replace(r.observation, id=oid)
                changed = [
                    k
                    for k in bt.parameters
                    if bt.parameters[k] != r.parameters[k]
                ]
                tr = GroundTruth(
                    oid,
                    bt.model_id,
                    r.graph,
                    r.parameters,
                    {
                        **bt.provenance,
                        "variant": "parameter",
                        "config": c,
                        "correction": "material_stratum",
                    },
                    r.bindings,
                )
                pid = cal.opaque(gid, bt.observation_id, oid, "parameter")
                data.observations.append(new)
                data.truth.append(tr)
                data.pairs.append(Pair(pid, bt.observation_id, oid))
                data.interventions.append(
                    Intervention(
                        pid,
                        "parameter",
                        changed[0],
                        "scale",
                        {"changed_parameters": changed},
                        {"group": gid},
                    )
                )
        # If any corrected sibling fails, omit the complete parameter subgroup.
        data.validate()
        destination = path / "corrections" / gid
        data.save(destination)
        Dataset.load(destination)
        results[gid] = dict(
            cohort=co,
            original_shard=g["shard"],
            replacement_shard=str(destination.relative_to(path)),
            parameter_subgroup_accepted=accepted,
            superseded=sorted(excluded),
            observations=len(data.observations),
            pairs=len(data.pairs),
            results=rows,
            seconds=perf_counter() - s,
        )
        cal.write_json(report, results[gid])
        print(
            co,
            g["index"],
            "corrected" if accepted else "parameter subgroup excluded",
            round(results[gid]["seconds"], 1),
            flush=True,
        )
    out = dict(
        groups=results,
        seconds=sum(r["seconds"] for r in results.values()),
        note="Select each replaced group from correction shard, not both copies; all other groups from original shards.",
    )
    if group_ids is None:
        cal.write_json(path / "private_corrections.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--groups", nargs="+")
    a = p.parse_args()
    run(a.directory, a.groups)
