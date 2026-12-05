"""Audit final calibration lineage, bounds, metadata and observed sensitivities."""

import argparse
import hashlib
import json
import secrets
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data.calibration import build as cal
from src.data.preflight import run as pf
from src.dataset import Dataset
from src.physics import fit_adapters as pm


def fingerprints(obs, co):
    out = []
    exact = hashlib.sha256()
    for b in pf.responses(obs):
        a = np.ascontiguousarray(b.values)
        exact.update(a.tobytes())
        if co == "plate":
            a = a.reshape(4, -1)
            a = a[:, np.linspace(0, a.shape[1] - 1, 128, dtype=int)]
        else:
            for j in range(a.ndim - len(b.value_shape)):
                a = np.take(
                    a,
                    np.linspace(
                        0, a.shape[j] - 1, min(8, a.shape[j]), dtype=int
                    ),
                    axis=j,
                )
        out.append(a)
    return exact.hexdigest(), out


def run(path):
    path = Path(path)
    start = perf_counter()
    manifest = json.loads((path / "private_manifest.json").read_text())
    group = {g["group"]: g for g in manifest["groups"] if g["accepted"]}
    shards = sorted({g["shard"] for g in group.values()})
    entries = []
    bounds = []
    parameter = []
    counts = Counter()
    exact_duplicates = []
    hashes = {}
    pair_cross = 0
    for shard in shards:
        d = Dataset.load(path / shard)
        obs = {o.id: o for o in d.observations}
        truth = {t.observation_id: t for t in d.truth}
        iv = {i.pair_id: i for i in d.interventions}
        # The actual public-only parser enforces exact allowed top-level keys,
        # observation schema, quantity semantics and pair endpoints.
        public, pairs = Dataset.read_public(path / shard / "public.json")
        assert len(public) == len(d.observations)
        assert len(cal.inference_view(d)["pairs"]) == 0
        for t in d.truth:
            p = t.provenance
            g = group[p["group"]]
            co = g["cohort"]
            mid = p["structure"]
            counts[(co, mid, p["kind"], p["variant"])] += 1
            if p["kind"] == "generated" and p["variant"] == "base":
                h, v = fingerprints(obs[t.observation_id], co)
                key = (co, h)
                if key in hashes and hashes[key] != p["group"]:
                    exact_duplicates.append((co, hashes[key], p["group"]))
                hashes[key] = p["group"]
                entries.append((co, p["group"], mid, v))
        for p in d.pairs:
            a, b = truth[p.reference], truth[p.modified]
            ga, gb = a.provenance["group"], b.provenance["group"]
            pair_cross += ga != gb
            if iv[p.id].category != "parameter":
                continue
            g = group[ga]
            co = g["cohort"]
            mid = a.provenance["structure"]
            base = a.provenance["config"]
            actual = b.provenance["config"]
            expected, key = cal.parameter_config(co, mid, base)
            if actual[key] != expected[key]:
                bounds.append(
                    dict(
                        group=ga,
                        cohort=co,
                        structure=mid,
                        regime=g["regime"],
                        record=b.observation_id,
                        parameter=key,
                        base=base[key],
                        actual=actual[key],
                        expected=expected[key],
                    )
                )
            o, q = obs[p.reference], obs[p.modified]
            rel = pf.distance(o, q)
            delta = abs(np.log(actual[key] / base[key]))
            parameter.append(
                dict(
                    group=ga,
                    cohort=co,
                    structure=mid,
                    profile=g["profile"],
                    parameter=key,
                    relative_response=rel,
                    log_parameter_step=delta,
                    finite_sensitivity=rel / max(delta, 1e-30),
                )
            )
    near_count = 0
    minima = {}
    flags = []
    for i, (co, g, mid, a) in enumerate(entries):
        for co2, g2, mid2, b in entries[:i]:
            if (
                co != co2
                or g == g2
                or len(a) != len(b)
                or any(x.shape != y.shape for x, y in zip(a, b))
            ):
                continue
            near_count += 1
            dist = float(
                np.sqrt(np.mean([pm.relative(x, y) ** 2 for x, y in zip(a, b)]))
            )
            minima[co] = min(minima.get(co, float("inf")), dist)
            if dist < 1e-3:
                flags.append(
                    dict(
                        cohort=co,
                        groups=[g, g2],
                        structures=[mid, mid2],
                        distance=dist,
                    )
                )
    # The production namespace is private. A public deterministic hash of an
    # enumerable model/index alphabet is reversible by dictionary lookup.
    reservation = cal.release_manifest(secrets.token_hex(32))
    reserved = {g["seed"] for g in reservation["groups"]}
    calibration = {g["seed"] for g in manifest["groups"]}
    out = dict(
        public_schema_passed=True,
        private_schema_passed=True,
        shards=len(shards),
        cross_group_pairs=pair_cross,
        exact_cross_group_response_duplicates=exact_duplicates,
        near_duplicate_ordinal_pairs=near_count,
        near_duplicate_minima=minima,
        near_duplicate_flags=flags,
        calibration_release_seed_overlap=len(reserved & calibration),
        parameter_regime_corrections=bounds,
        matched_parameter_sensitivity=parameter,
        counts={" | ".join(k): v for k, v in counts.items()},
        seconds=perf_counter() - start,
    )
    cal.write_json(path / "private_audit.json", out)
    cal.write_json(path / "private_release_plan_v2.json", reservation)
    print(
        json.dumps(
            {
                k: v
                for k, v in out.items()
                if k not in ("counts", "matched_parameter_sensitivity")
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    run(p.parse_args().directory)
