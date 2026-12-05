"""Inspect committed intervention pairs for evaluation, never predictor input."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from src.graph import ExpressionDAG
from src.observations import Observation


@dataclass
class InterventionPair:
    """Trusted evaluation metadata and the two public measurements."""

    reference: Observation
    modified: Observation
    reference_graph: ExpressionDAG
    modified_graph: ExpressionDAG
    category: str
    mechanism: str
    target: str
    settings: dict
    reference_parameters: dict
    modified_parameters: dict


def iter_interventions(
    root: str | Path, partition: str = "train", cohort: str = "scalar"
) -> Iterator[InterventionPair]:
    """Yield committed pairs in a frozen partition; exclude calibration archives.

    Private truth is opened solely for evaluation and teaching. Pass only
    reference or modified observations to the forecasting interface.
    """
    root = Path(root)
    reservation = json.loads((root / "private_reservation.json").read_text())
    for group in reservation["groups"]:
        if group["partition"] != partition or group["cohort"] != cohort:
            continue
        path = root / "trusted" / group["group"]
        if not (path / "private_group.json").exists():
            continue
        public = json.loads((path / "public.json").read_text())
        private = json.loads((path / "private.json").read_text())
        observations = {row["id"]: row for row in public["observations"]}
        truth = {row["observation_id"]: row for row in private["truth"]}
        interventions = {
            row["pair_id"]: row for row in private["interventions"]
        }
        for pair in public["pairs"]:
            a, b = pair["reference"], pair["modified"]
            intervention = interventions[pair["id"]]
            yield InterventionPair(
                Observation.from_dict(observations[a]),
                Observation.from_dict(observations[b]),
                ExpressionDAG.from_dict(truth[a]["graph"]),
                ExpressionDAG.from_dict(truth[b]["graph"]),
                intervention["category"],
                intervention["mechanism"],
                intervention["target"],
                intervention["settings"],
                truth[a]["parameters"],
                truth[b]["parameters"],
            )
