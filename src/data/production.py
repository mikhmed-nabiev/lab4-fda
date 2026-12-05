"""Frozen, resumable primary release using the calibrated group generator."""

import argparse
import hashlib
import json
import resource
import tempfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data.calibration import build as cal
from src.data.preflight import run as pf
from src.dataset import Dataset
from src.graph import require
from src.physics import fit_adapters as pm


def read(path):
    return json.loads(Path(path).read_text())


def prior_dataset_paths(root: Path, folder: str) -> tuple[Path, Path]:
    """Locate historical datasets in both original and archived layouts."""
    dataset_dir = root.parent
    return (
        dataset_dir / folder,
        dataset_dir.parent / ".archive" / "dataset" / folder,
    )


def atomic_json(path, obj):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix="." + path.name + "-", delete=False
    ) as f:
        json.dump(pf.jsonable(obj), f, indent=2, allow_nan=False)
        tmp = Path(f.name)
    tmp.replace(path)


def balance(slots, namespace):
    """Preserve identity, seed, partition and variant allocation; balance design cells."""
    result = []
    for co in pm.COHORTS:
        lanes = (
            cal.PROFILES[co]
            if co != "euler"
            else (
                "low_variation",
                "independent_velocity",
                "strong_variation",
                "independent_velocity",
            )
        )
        for j, (part, n) in enumerate(cal.RELEASE_SPLITS):
            selected = sorted(
                (
                    s
                    for s in slots
                    if s["cohort"] == co and s["partition"] == part
                ),
                key=lambda s: s["index"],
            )
            require(len(selected) == n, "Reservation partition count mismatch")
            if n == 48:
                cells = [
                    (p, r) for p in lanes for r in cal.REGIMES for _ in range(4)
                ]
            else:
                # Each lane occurs twice, omitting one regime per lane; the
                # omitted regime rotates across evaluation partitions.
                cells = [
                    (p, r)
                    for k, p in enumerate(lanes)
                    for regime_index, r in enumerate(cal.REGIMES)
                    if regime_index != (k + j) % 3
                ]
            rng = np.random.default_rng(
                cal.seed_for(namespace, co, part, "balance")
            )
            order = rng.permutation(n)
            result.extend(
                {**s, "profile": cells[int(k)][0], "regime": cells[int(k)][1]}
                for s, k in zip(selected, order)
            )
    return result


def profile_table(slots):
    return {
        co: {
            part: {
                "profiles": dict(
                    Counter(
                        s["profile"]
                        for s in slots
                        if s["cohort"] == co and s["partition"] == part
                    )
                ),
                "regimes": dict(
                    Counter(
                        s["regime"]
                        for s in slots
                        if s["cohort"] == co and s["partition"] == part
                    )
                ),
            }
            for part, _ in cal.RELEASE_SPLITS
        }
        for co in pm.COHORTS
    }


def freeze(source, root):
    source = Path(source)
    root = Path(root)
    require(not root.exists(), "Output already exists")
    parent = read(source)
    ns = parent["namespace"]
    require(
        parent == pf.jsonable(cal.release_manifest(ns)),
        "Unexpected reservation",
    )
    slots = balance(parent["groups"], ns)
    require(len(slots) == 640, "Expected 640 slots")
    # Preflight configuration construction only, not physical generation.
    counts = Counter()
    for s in slots:
        for i in range(3):
            configs = cal.specs_for(s, cal.design_config(s, i), False)
            if i == 0:
                counts.update(v for _, v, _, _ in configs)
    require(
        counts == {"base": 1520, "parameter": 380, "condition": 190},
        "Release count mismatch",
    )
    prior = set()
    for p in ("pilot_v1", "preflight_v1", "preflight_v2", "calibration_v1"):
        for directory in prior_dataset_paths(root, p):
            f = directory / "private_manifest.json"
            if f.exists():
                prior.update(g.get("seed") for g in read(f).get("groups", []))
    require(
        not prior.intersection(s["seed"] for s in slots),
        "Prior dataset seed collision",
    )
    root.mkdir(parents=True)
    (root / "trusted").mkdir()
    (root / "private_attempts").mkdir()
    # The stage is selected before any numerical result is known. Cover all
    # cohorts and both OOD partitions with a mixture of intervention variants.
    stage = []
    for part, indices in [
        ("train", (0, 1, 3)),
        ("parameter_extrapolation", (64, 65, 67)),
        ("condition_extrapolation", (72, 73, 75)),
    ]:
        for k, co in enumerate(pm.COHORTS):
            i = indices[k % 3]
            stage.append(
                next(
                    s["group"]
                    for s in slots
                    if s["cohort"] == co and s["index"] == i
                )
            )
    final = {
        **parent,
        "groups": slots,
        "supplementary_impedance": None,
        "stage": stage,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "planned_counts": dict(counts),
        "before_balance": profile_table(parent["groups"]),
        "after_balance": profile_table(slots),
        "note": "Frozen primary reservation; only profile/regime assignments rebalanced within partitions.",
    }
    cal.write_json(root / "private_reservation.json", final)
    print("Frozen 640 groups; stage 24; 3610 observations planned", flush=True)
    return final


def complete_group(root, slot):
    """Atomically publish an accepted group, with durable draw-level checkpoints."""
    root = Path(root)
    gid = slot["group"]
    dest = root / "trusted" / gid
    attempt_dir = root / "private_attempts" / gid
    attempt_dir.mkdir(exist_ok=True)
    start = perf_counter()
    if dest.exists():
        return read(dest / "private_group.json")
    attempts = []
    for k in range(3):
        checkpoint = attempt_dir / f"{k}.json"
        if checkpoint.exists():
            row = read(checkpoint)
            attempts.append(row)
            # A failed completed draw never gets another chance. An accepted
            # draw interrupted before commit is replayed identically.
            if not row["accepted"]:
                continue
            attempts.pop()
        c = cal.design_config(slot, k)
        t = perf_counter()
        objs, h, level = cal.generate_group(slot, c, False)
        row = dict(
            attempt=k,
            config=c,
            results=h,
            accepted=objs is not None,
            level=level,
            seconds=perf_counter() - t,
        )
        attempts.append(row)
        if not checkpoint.exists():
            atomic_json(checkpoint, row)
        if objs is None:
            print(
                "REJECT",
                slot["cohort"],
                slot["index"],
                k,
                [
                    (
                        r["structure"],
                        r["variant"],
                        [x for x, y in r.get("gates", {}).items() if not y],
                        r.get("error"),
                    )
                    for r in h
                    if not r["accepted"]
                ],
                flush=True,
            )
            continue
        data, settings = cal.make_dataset(slot, objs, c, level)
        data = cal.combine([data], cal.seed_for(slot["seed"], "trusted-order"))
        # A stale interrupted staging directory is retained, never overwritten.
        tmp = root / "trusted" / (".pending-" + gid)
        if tmp.exists():
            tmp.rename(
                tmp.with_name(
                    tmp.name
                    + "-"
                    + str(len(list(root.glob("trusted/.pending-" + gid + "*"))))
                )
            )
        data.save(tmp)
        restored = Dataset.load(tmp)
        require(
            data.public_dict() == restored.public_dict()
            and pf.jsonable(data.private_dict())
            == pf.jsonable(restored.private_dict()),
            "Round-trip mismatch",
        )
        g = {
            **slot,
            "accepted": True,
            "attempts": attempts,
            "config": c,
            "level": level,
            "measurement": settings,
            "observation_ids": [o.id for o in data.observations],
            "pair_ids": [p.id for p in data.pairs],
            "shard": str(dest.relative_to(root)),
            "seconds": sum(a["seconds"] for a in attempts),
            "commit_seconds": perf_counter() - start,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024,
        }
        cal.write_json(tmp / "private_group.json", g)
        tmp.rename(dest)
        print(
            "ACCEPT",
            slot["cohort"],
            slot["index"],
            slot["partition"],
            "level",
            level,
            "records",
            len(data.observations),
            "seconds",
            round(g["seconds"], 2),
            flush=True,
        )
        return g
    g = {
        **slot,
        "accepted": False,
        "attempts": attempts,
        "seconds": sum(a["seconds"] for a in attempts),
    }
    f = attempt_dir / "exhausted.json"
    if not f.exists():
        atomic_json(f, g)
    print(
        "EXHAUSTED",
        slot["cohort"],
        slot["index"],
        slot["partition"],
        flush=True,
    )
    return g


def checkpoints(root):
    root = Path(root)
    return [
        read(p)
        for p in sorted((root / "trusted").glob("x-*/private_group.json"))
    ] + [
        read(p)
        for p in sorted((root / "private_attempts").glob("*/exhausted.json"))
    ]


def run(root, workers=3):
    root = Path(root)
    r = read(root / "private_reservation.json")
    slots = {s["group"]: s for s in r["groups"]}
    start = perf_counter()
    done = {g["group"]: g for g in checkpoints(root)}
    try:
        if any(not g["accepted"] for g in done.values()):
            return
        # Stage sequentially: an exhausted slot prevents any subsequent draw.
        for gid in r["stage"]:
            if gid not in done:
                print(
                    "STAGE",
                    slots[gid]["cohort"],
                    slots[gid]["index"],
                    flush=True,
                )
                done[gid] = complete_group(root, slots[gid])
                if not done[gid]["accepted"]:
                    return
        print("STAGE PASSED", flush=True)
        # Bounded queue: no new group is submitted once an exhausted slot is
        # reported. Already-running groups can finish and commit safely.
        pending = [s for s in r["groups"] if s["group"] not in done]
        rng = np.random.default_rng(
            cal.seed_for(r["namespace"], "execution-order")
        )
        rng.shuffle(pending)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            it = iter(pending)
            live = {}
            halt = False

            def submit():
                s = next(it, None)
                if s is not None:
                    live[pool.submit(complete_group, root, s)] = s

            for _ in range(workers):
                submit()
            while live:
                ready, _ = wait(live, return_when=FIRST_COMPLETED)
                for f in ready:
                    s = live.pop(f)
                    g = f.result()
                    done[s["group"]] = g
                    halt |= not g["accepted"]
                if not halt:
                    for _ in ready:
                        submit()
    finally:
        groups = checkpoints(root)
        accepted = [g for g in groups if g["accepted"]]
        manifest = dict(
            completed=len(accepted) == 640,
            groups=groups,
            counts=dict(
                accepted=len(accepted),
                attempted=len(groups),
                observations=sum(len(g["observation_ids"]) for g in accepted),
                pairs=sum(len(g["pair_ids"]) for g in accepted),
            ),
            wall_seconds_this_run=perf_counter() - start,
        )
        atomic_json(root / "private_manifest.json", manifest)
        print(
            "MANIFEST",
            manifest["counts"],
            "completed",
            manifest["completed"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reservation", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.reservation:
        freeze(a.reservation, a.root)
    run(a.root, a.workers)
