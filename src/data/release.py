"""Trusted group loader, globally shuffled inference export and release audit."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data import production as prod
from src.data.calibration import analysis as ca
from src.data.calibration import build as cal
from src.data.calibration.audit import fingerprints
from src.data.preflight import run as pf
from src.dataset import Dataset
from src.graph import require
from src.physics import fit_adapters as pm


class TrustedDataset:
    """Private loader; group evaluation preserves all sibling relationships."""

    def __init__(self, root, partition=None, held_out=None):
        self.root = Path(root)
        r = prod.read(self.root / "private_reservation.json")
        if held_out is not None:
            require(
                held_out in r["held_out_folds"], "Unreserved held-out structure"
            )
        self.held_out = held_out
        self.partition = partition
        self.groups = {
            g["group"]: g
            for g in prod.checkpoints(self.root)
            if g["accepted"]
            and (partition is None or g["partition"] == partition)
        }
        self.index = {}
        self._cache = None
        for gid, g in self.groups.items():
            if held_out is None:
                self.index.update((oid, gid) for oid in g["observation_ids"])
            else:
                d = self.group(gid)
                self.index.update((o.id, gid) for o in d.observations)
        self.ids = sorted(self.index)

    def group(self, gid):
        g = self.groups[gid]
        if self._cache is None or self._cache[0] != gid:
            self._cache = (gid, Dataset.load(self.root / g["shard"]))
        d = self._cache[1]
        if self.held_out is None:
            return d
        if g["partition"] in ("train", "validation"):
            truth = [
                t for t in d.truth if t.provenance["structure"] != self.held_out
            ]
        elif g["partition"] == "interpolation":
            truth = [
                t for t in d.truth if t.provenance["structure"] == self.held_out
            ]
        else:
            truth = []
        ids = {t.observation_id for t in truth}
        pairs = [p for p in d.pairs if p.reference in ids and p.modified in ids]
        pids = {p.id for p in pairs}
        return Dataset(
            [o for o in d.observations if o.id in ids],
            pairs,
            truth,
            [i for i in d.interventions if i.pair_id in pids],
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        oid = self.ids[key] if isinstance(key, int) else key
        d = self.group(self.index[oid])
        return next(o for o in d.observations if o.id == oid), next(
            t for t in d.truth if t.observation_id == oid
        )

    def iter_groups(self):
        for gid in sorted(self.groups):
            d = self.group(gid)
            if d.observations:
                yield gid, d


class InferenceDataset:
    """Public loader; opens only globally permuted topology-free shards."""

    def __init__(self, root):
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.json"))
        self.index = {}
        self._cache = None
        for f in self.files:
            d = prod.read(f)
            require(
                set(d) == {"schema", "observations", "pairs"}
                and not d["pairs"],
                "Unsafe inference file",
            )
            for i, o in enumerate(d["observations"]):
                require(o["id"] not in self.index, "Duplicate inference record")
                self.index[o["id"]] = (f, i)
        self.ids = sorted(self.index)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        oid = self.ids[key] if isinstance(key, int) else key
        f, i = self.index[oid]
        if self._cache is None or self._cache[0] != f:
            self._cache = (f, Dataset.read_public(f)[0])
        return self._cache[1][i]


def export(root):
    """Repack by opaque record ID, not by group, model, cohort or generation order."""
    root = Path(root)
    loader = TrustedDataset(root)
    require(
        len(loader) == 3610 and len(loader.groups) == 640,
        "Incomplete dataset cannot be released",
    )
    dest = root / "inference"
    require(not dest.exists(), "Inference already exists")
    # On-disk spool avoids loading the roughly 5 GiB of observations in RAM.
    spool = root / "private_export_spool"
    spool.mkdir()
    pending = root / "inference_pending"
    pending.mkdir()
    for _, d in loader.iter_groups():
        for o in d.observations:
            with (spool / (o.id + ".json")).open("x") as f:
                json.dump(
                    o.to_dict(), f, separators=(",", ":"), allow_nan=False
                )
    ids = loader.ids
    for k in range(0, len(ids), 24):
        chunk = ids[k : k + 24]
        name = f"{k // 24:04d}.json"
        p = pending / name
        with p.open("x") as f:
            f.write('{"schema":"lab4-public-v1","observations":[')
            for j, oid in enumerate(chunk):
                if j:
                    f.write(",")
                f.write((spool / (oid + ".json")).read_text())
            f.write('],"pairs":[]}\n')
        obs, pairs = Dataset.read_public(p)
        require(
            not pairs and [o.id for o in obs] == chunk,
            "Export round-trip failure",
        )
    public = InferenceDataset(pending)
    require(public.ids == ids, "Inference ID coverage mismatch")
    pending.rename(dest)
    # Only remove the exact generated spool files after verified export.
    for oid in ids:
        (spool / (oid + ".json")).unlink()
    spool.rmdir()


def split_probe(rows, feature):
    """Simple nearest-neighbor leakage diagnostic on the reserved partitions."""
    train = [r for r in rows if r["partition"] == "train"]
    classes = {r["label"] for r in train}
    if len(classes) < 2:
        return None
    X = np.stack([r[feature] for r in train])
    y = np.asarray([r["label"] for r in train])
    std = X.std(0)
    std[std < 1e-12] = 1.0
    out = {}
    rng = np.random.default_rng(44)
    for part in (
        "validation",
        "interpolation",
        "parameter_extrapolation",
        "condition_extrapolation",
    ):
        scores = defaultdict(list)
        for r in rows:
            if r["partition"] != part:
                continue
            d = np.sum(((X - r[feature]) / std) ** 2, axis=1)
            near = y[np.isclose(d, d.min(), rtol=1e-9, atol=1e-12)]
            scores[r["group"]].append(float(np.mean(near == r["label"])))
        if scores:
            vals = np.array([np.mean(x) for x in scores.values()])
            boot = rng.choice(vals, (2000, len(vals)), replace=True).mean(1)
            out[part] = dict(
                accuracy=float(vals.mean()),
                groups=len(vals),
                chance=1 / len(classes),
                group_bootstrap_95=np.quantile(boot, [0.025, 0.975]).tolist(),
            )
    return out


def audit(root, fit=False, output_name="private_audit.json"):
    root = Path(root)
    start = perf_counter()
    r = prod.read(root / "private_reservation.json")
    reserved = {s["group"]: s for s in r["groups"]}
    loader = TrustedDataset(root)
    counts = Counter()
    partition_counts = Counter()
    structures = Counter()
    seen = set()
    hashes = {}
    dups = []
    rows = defaultdict(list)
    distances = []
    fits = []
    prior_ids = set()
    metadata = excitation = replay = 0
    graphs = {}
    train_structures = set()
    samples = defaultdict(list)
    for folder in (
        "pilot_v1",
        "coupled_v1",
        "constrained_v1",
        "constitutive_v1",
        "circuits_v1",
        "preflight_v1",
        "preflight_v2",
        "calibration_v1",
    ):
        for directory in prod.prior_dataset_paths(root, folder):
            p = directory / "private_manifest.json"
            if p.exists():
                prior_ids.update(
                    oid
                    for g in prod.read(p).get("groups", [])
                    for oid in g.get("observation_ids", [])
                )
            p = directory / "private.json"
            if p.exists():
                prior_ids.update(
                    t["observation_id"] for t in prod.read(p)["truth"]
                )
    selected = set()
    if fit:
        for co in pm.COHORTS:
            if not pf.STRUCTURAL[co]:
                continue
            for part in (
                "interpolation",
                "parameter_extrapolation",
                "condition_extrapolation",
            ):
                groups = sorted(
                    gid
                    for gid, g in loader.groups.items()
                    if g["cohort"] == co and g["partition"] == part
                )
                if groups:
                    selected.add(groups[0])
    for gid, d in loader.iter_groups():
        g = loader.groups[gid]
        slot = reserved[gid]
        co = g["cohort"]
        part = g["partition"]
        d.validate()
        require(
            all(
                g[k] == slot[k]
                for k in (
                    "seed",
                    "cohort",
                    "index",
                    "partition",
                    "profile",
                    "regime",
                )
            ),
            "Changed reserved design",
        )
        require(
            len(g["attempts"]) <= 3 and g["attempts"][-1]["accepted"],
            "Invalid attempt history",
        )
        for a in g["attempts"]:
            require(
                a["config"] == cal.design_config(slot, a["attempt"]),
                "Draw not deterministic",
            )
        c = g["config"]
        require(c == g["attempts"][-1]["config"], "Accepted config mismatch")
        spec = {
            (mid, v): cfg for mid, v, cfg, _ in cal.specs_for(slot, c, False)
        }
        final = {
            (x["structure"], x["variant"]): x
            for x in g["attempts"][-1]["results"]
            if x["level"] == g["level"]
        }
        require(
            set(final) == set(spec)
            and all(
                x["accepted"]
                and all(x["gates"].values())
                and x["config"] == spec[k]
                for k, x in final.items()
            ),
            "Rejected or missing sibling",
        )
        truth = {t.observation_id: t for t in d.truth}
        obs = {o.id: o for o in d.observations}
        iv = {i.pair_id: i for i in d.interventions}
        require(
            not seen.intersection(obs) and not prior_ids.intersection(obs),
            "Duplicate/prior observation ID",
        )
        seen.update(obs)
        partition_counts[(co, part)] += 1
        records = {}
        for t in d.truth:
            p = t.provenance
            mid = p["structure"]
            kind = (
                "measurement"
                if p["kind"] == "measurement_perturbation"
                else p["variant"]
            )
            require(
                p["group"] == gid
                and p["config"] == spec[(mid, p["variant"])]
                and p["accepted"],
                "Private provenance/config mismatch",
            )
            graph = t.graph.to_dict()
            if mid in graphs:
                require(graph == graphs[mid], "Inconsistent structural label")
            else:
                graphs[mid] = graph
            if part == "train":
                train_structures.add(mid)
            counts[kind] += 1
            structures[(co, part, mid, kind)] += 1
            records[(mid, kind)] = obs[t.observation_id]
            if kind == "base":
                o = obs[t.observation_id]
                h, subsample = fingerprints(o, co)
                if (co, h) in hashes and hashes[(co, h)] != gid:
                    dups.append((co, hashes[(co, h)], gid))
                hashes[(co, h)] = gid
                samples[co].append((gid, part, mid, subsample))
                rows[co].append(
                    dict(
                        group=gid,
                        label=mid,
                        partition=part,
                        metadata=ca.metadata_features(o).tolist(),
                        initial=ca.snapshot(o, co).tolist(),
                    )
                )
        require(
            set(records)
            == set(spec) | {(mid, "measurement") for mid in pm.COHORTS[co]},
            "Sibling record balance mismatch",
        )
        for p in d.pairs:
            a, b = obs[p.reference], obs[p.modified]
            i = iv[p.id]
            require(
                truth[a.id].provenance["group"]
                == truth[b.id].provenance["group"]
                == gid,
                "Cross-group pair",
            )
            if i.category == "structural":
                metadata += pf.metadata(a) != pf.metadata(b)
                excitation += any(
                    not np.array_equal(x.values, y.values)
                    for x, y in zip(a.blocks, b.blocks)
                    if x.role != "response"
                )
            elif i.category == "observation":
                s = g["measurement"]
                expected = pf.perturb(
                    a, co, s["kind"], s["seed"], s["sigma"], s["missing"]
                )
                replay += sum(
                    not np.array_equal(x.values, y.values)
                    or not np.array_equal(x.mask, y.mask)
                    for x, y in zip(expected, b.blocks)
                )
        for a, b, _ in pf.STRUCTURAL[co]:
            x, y = records[a, "base"], records[b, "base"]
            p = records[a, "measurement"]
            m = ca.measurement(x, p, g["measurement"]["kind"])
            distances.append(
                dict(
                    group=gid,
                    cohort=co,
                    partition=part,
                    source=a,
                    target=b,
                    matched=pf.distance(x, y),
                    **m,
                    source_numerical_error=final[a, "base"]["metrics"][
                        "numerical_error"
                    ],
                    target_numerical_error=final[b, "base"]["metrics"][
                        "numerical_error"
                    ],
                )
            )
        if gid in selected:
            fits.extend(ca.analyze_group(g, d)["fits"])
    require(
        not metadata and not excitation and not replay,
        "Matched acquisition or replay mismatch",
    )
    complete = len(loader.groups) == 640
    require(not dups, "Exact cross-group response duplicates")
    near_flags = []
    near_min = {}
    near_pairs = 0
    for co, entries in samples.items():
        for i, (gid, part, mid, a) in enumerate(entries):
            for gid2, part2, mid2, b in entries[:i]:
                if (
                    gid == gid2
                    or part == part2
                    or len(a) != len(b)
                    or any(x.shape != y.shape for x, y in zip(a, b))
                ):
                    continue
                distance = ca.relative_arrays(a, b)
                near_pairs += 1
                near_min[co] = min(near_min.get(co, float("inf")), distance)
                if distance < 1e-3:
                    near_flags.append(
                        dict(
                            cohort=co,
                            groups=[gid, gid2],
                            structures=[mid, mid2],
                            distance=distance,
                        )
                    )
    if complete:
        require(
            counts
            == {
                "base": 1520,
                "measurement": 1520,
                "parameter": 380,
                "condition": 190,
            },
            "Final record count mismatch",
        )
        require(
            all(
                partition_counts[co, p] == n
                for co in pm.COHORTS
                for p, n in cal.RELEASE_SPLITS
            ),
            "Partition counts mismatch",
        )
    leakage = {
        co: {k: ca.group_cv(rs, k) for k in ("metadata", "initial")}
        for co, rs in rows.items()
    }
    split_leakage = {
        co: {k: split_probe(rs, k) for k in ("metadata", "initial")}
        for co, rs in rows.items()
    }
    held_out = {}
    for mid in r["held_out_folds"]:
        if mid not in graphs:
            continue

        def operators(g):
            return {n["op"] for n in g["nodes"] if n["kind"] == "operation"}

        available = train_structures - {mid}
        seen_ops = set().union(*(operators(graphs[m]) for m in available))
        held_out[mid] = dict(
            graph_unseen=not any(graphs[mid] == graphs[m] for m in available),
            unseen_operator_types=sorted(operators(graphs[mid]) - seen_ops),
            training_structures_available=sorted(available),
            partial=not complete,
        )
    out = dict(
        complete=complete,
        groups=len(loader.groups),
        counts=dict(counts),
        partition_counts={"|".join(k): v for k, v in partition_counts.items()},
        structure_counts={"|".join(k): v for k, v in structures.items()},
        metadata_mismatches=metadata,
        excitation_mismatches=excitation,
        perturbation_replay_mismatches=replay,
        exact_cross_group_duplicates=dups,
        near_duplicate_cross_partition_pairs=near_pairs,
        near_duplicate_minima=near_min,
        near_duplicate_flags=near_flags,
        leakage=leakage,
        reserved_split_leakage=split_leakage,
        matched_distances=distances,
        directional_fits=fits,
        held_out_operator_coverage=held_out,
        seconds=perf_counter() - start,
    )
    cal.write_json(root / output_name, out)
    print(
        "AUDIT",
        complete,
        len(loader.groups),
        dict(counts),
        "fitted",
        len(fits),
        flush=True,
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    result = audit(a.root, a.fit)
    if a.export and result["complete"]:
        export(a.root)
