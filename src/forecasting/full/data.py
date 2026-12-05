"""Shared domain encoder and frozen-group cache (only public data in features)."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from src.forecasting.full.fit import fit_candidates
from src.forecasting.full.grammar import (
    COHORTS,
    acquisition,
    label,
)
from src.forecasting.observation_features import features as features
from src.graph import ExpressionDAG
from src.observations import Observation
from src.physics.dependencies import configure_dependencies


def load_group(root: str | Path, group_id: str) -> list[Observation]:
    """Read the public measurement blocks from a single committed group."""
    group = Path(root) / "trusted" / group_id
    if not (group / "private_group.json").is_file():
        raise FileNotFoundError(f"Group is not committed: {group_id}")
    public = json.loads((group / "public.json").read_text())
    return [Observation.from_dict(row) for row in public["observations"]]


def load_observation(
    root: str | Path, group_id: str, observation_id: str
) -> Observation:
    """Load a committed public observation without opening private metadata.

    Args:
        root: Production dataset directory containing trusted/ (not calibration).
        group_id: Opaque committed group identifier.
        observation_id: Opaque observation identifier.

    Returns:
        Coordinate-aware measurement blocks, including masks and known inputs.

    Raises:
        KeyError: If the observation is absent from the committed group.
    """
    for observation in load_group(root, group_id):
        if observation.id == observation_id:
            return observation
    raise KeyError(observation_id)


def apply_measurement_intervention(
    observation: Observation,
    kind: str,
    *,
    seed: int,
    sigma: float = 0.05,
    missing: float = 0.2,
) -> Observation:
    """Return an in-memory measurement perturbation, not a new physical model.

    Only response blocks are modified. The sample domain, excitation and known
    variables are preserved. Use committed paired records for benchmark metrics.
    """
    from src.data.preflight.run import perturb

    if kind not in {"add_noise", "mask", "shuffle"}:
        raise ValueError(f"Unsupported measurement intervention: {kind}")
    if sigma < 0 or not 0 <= missing <= 1:
        raise ValueError("Invalid noise or missing fraction")
    configure_dependencies()
    blocks = perturb(
        observation, acquisition(observation), kind, seed, sigma, missing
    )
    return replace(observation, blocks=blocks)


def prepare_group(item: tuple[Path, dict]) -> tuple:
    """Build training/evaluation records; only features and fits use observations."""
    configure_dependencies()
    p, s = item
    part = s["partition"]
    rows = []
    xx = []
    mm = []
    pub = json.loads((p / "public.json").read_text())
    priv = json.loads((p / "private.json").read_text())
    truth = {t["observation_id"]: t for t in priv["truth"]}
    for row in pub["observations"]:
        o = Observation.from_dict(row)
        c = acquisition(o)
        assert c == s["cohort"]
        x, m = features(o, c)
        fs, seconds = fit_candidates(o, c)
        t = truth[o.id]
        y = label(c, ExpressionDAG.from_dict(t["graph"]))
        params = {
            k: float(v)
            for k, v in t["parameters"].items()
            if type(v) in (int, float)
        }
        rows.append(
            dict(
                id=o.id,
                group=s["group"],
                cohort=c,
                partition=part,
                y=y,
                truth_parameters=params,
                fits=[asdict(f) for f in fs],
                seconds=seconds,
            )
        )
        xx.append(x)
        mm.append(m)
    iv = {i["pair_id"]: i for i in priv["interventions"]}
    pairs = [
        (
            a["reference"],
            a["modified"],
            iv[a["id"]]["category"],
            iv[a["id"]]["mechanism"],
        )
        for a in pub["pairs"]
    ]
    return rows, xx, mm, pairs


def build_cache(
    root: str | Path,
    out: str | Path,
    partitions: list[str] | tuple[str, ...],
    workers: int = 4,
) -> None:
    """Cache committed groups in the requested frozen partitions."""
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    slots = json.loads((root / "private_reservation.json").read_text())[
        "groups"
    ]
    start = perf_counter()
    for part in partitions:
        rows = []
        pairs = []
        xx = []
        mm = []
        jobs = [
            (root / "trusted" / s["group"], s)
            for s in slots
            if s["partition"] == part
            and (root / "trusted" / s["group"] / "private_group.json").exists()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rr, x, m, pp in pool.map(prepare_group, jobs):
                rows.extend(rr)
                xx.extend(x)
                mm.extend(m)
                pairs.extend(pp)
                if len(rows) % 100 < 12:
                    print(
                        part,
                        len(rows),
                        "elapsed",
                        round(perf_counter() - start, 1),
                        flush=True,
                    )
        # Store homogeneous batches per acquisition schema, not one padded 3D tensor.
        arrays = {}
        for c in COHORTS:
            idx = [i for i, r in enumerate(rows) if r["cohort"] == c]
            arrays[c + "_x"] = np.stack([xx[i] for i in idx])
            arrays[c + "_mask"] = np.stack([mm[i] for i in idx])
            for j, i in enumerate(idx):
                rows[i]["index"] = j
        np.savez_compressed(out / (part + ".npz"), **arrays)
        (out / (part + ".json")).write_text(
            json.dumps(dict(rows=rows, pairs=pairs), allow_nan=False)
        )
        print(
            "cached",
            part,
            len(rows),
            "seconds",
            round(perf_counter() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("output")
    p.add_argument("partitions", nargs="+")
    a = p.parse_args()
    build_cache(a.root, a.output, a.partitions)
