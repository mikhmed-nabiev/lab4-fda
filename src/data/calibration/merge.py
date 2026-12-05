"""Assemble the two disjoint calibration execution legs without copying arrays."""

import argparse
import json
from pathlib import Path

from src.data.calibration import build as cal


def merge(path):
    path = Path(path)
    continuation = path / "remaining"
    raw = [
        json.loads(p.read_text())
        for p in (path / "private_groups").glob("*.json")
    ]
    a = [g for g in raw if g["cohort"] in ("scalar", "acoustics", "euler")]
    extra = [
        g for g in raw if g["cohort"] not in ("scalar", "acoustics", "euler")
    ]
    # A few deterministic replay groups completed before the overlapping
    # first process could be interrupted. Quarantine them, never count them
    # as independent calibration groups or append them to selected shards.
    if extra:
        unused = path / "unused_replay"
        unused.mkdir()
        (unused / "private_groups").mkdir()
        keep = {g.get("shard") for g in a}
        for sh in path.glob("x-*"):
            if sh.is_dir() and sh.name not in keep:
                sh.rename(unused / sh.name)
        for g in extra:
            p = path / "private_groups" / (g["group"] + ".json")
            p.rename(unused / "private_groups" / p.name)
    bmanifest = json.loads((continuation / "private_manifest.json").read_text())
    b = bmanifest["groups"]
    first = {g["group"]: g for g in a}
    second = {g["group"]: g for g in b}
    assert not set(first) & set(second)
    recovery = path / "recovery"
    recovery_manifest = None
    if (recovery / "private_manifest.json").exists():
        recovery_manifest = json.loads(
            (recovery / "private_manifest.json").read_text()
        )
        for g in recovery_manifest["groups"]:
            old = first[g["group"]]
            assert not old["accepted"]
            if g["accepted"]:
                g["shard"] = "recovery/" + g["shard"]
            g["attempts"] = old["attempts"] + g["attempts"]
            g["seconds"] += old["seconds"]
            p = path / "private_groups" / (g["group"] + ".json")
            p.rename(p.with_name("rejected-" + p.name))
            cal.write_json(p, g)
            first[g["group"]] = g
        a = list(first.values())
    namespace = bmanifest["namespace"]
    expect = {s["group"] for s in cal.plan(namespace)}
    assert set(first) | set(second) == expect
    for g in b:
        if g["accepted"]:
            g["shard"] = "remaining/" + g["shard"]
        p = path / "private_groups" / (g["group"] + ".json")
        if p.exists():
            raise ValueError(f"Duplicate group checkpoint {p}")
        cal.write_json(p, g)
    order = {s["group"]: i for i, s in enumerate(cal.plan(namespace))}
    groups = sorted(a + b, key=lambda g: order[g["group"]])
    shards = {g["shard"] for g in groups if g["accepted"]}
    a_wall = (
        max(
            (path / "private_groups" / (g["group"] + ".json")).stat().st_mtime
            for g in a
        )
        - (path / "private_release_plan.json").stat().st_mtime
    )
    begin = (path / "private_release_plan.json").stat().st_mtime
    end = max(
        (continuation / "private_manifest.json").stat().st_mtime, begin + a_wall
    )
    if recovery_manifest:
        end = max(end, (recovery / "private_manifest.json").stat().st_mtime)
    counts = dict(
        accepted=sum(g["accepted"] for g in groups),
        attempted=len(groups),
        observations=sum(len(g.get("observation_ids", [])) for g in groups),
        pairs=sum(len(g.get("pair_ids", [])) for g in groups),
        shards=len(shards),
    )
    peak = max(
        [bmanifest["peak_rss_mib"]]
        + [
            r.get("peak_rss_mib", 0.0)
            for g in a
            for attempt in g["attempts"]
            for r in attempt["results"]
        ]
    )
    cal.write_json(
        path / "private_manifest.json",
        dict(
            namespace=namespace,
            groups=groups,
            counts=counts,
            wall_seconds=end - begin,
            peak_rss_mib=peak,
            execution_legs=[
                dict(
                    cohorts=["scalar", "acoustics", "euler"],
                    wall_seconds=a_wall,
                    peak_rss_method="sampled per physical generation",
                ),
                dict(
                    cohorts=["ns", "maxwell", "plate", "yeoh", "rlc"],
                    wall_seconds=bmanifest["wall_seconds"],
                    peak_rss_method="process high-water",
                ),
            ],
            unused_replay_groups=len(extra),
            note="Disjoint selected groups; two overlapping execution legs, common dataset namespace. Wall time covers earliest start to latest finish. Accidental deterministic replay groups from first leg quarantined.",
        ),
    )
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    merge(p.parse_args().directory)
