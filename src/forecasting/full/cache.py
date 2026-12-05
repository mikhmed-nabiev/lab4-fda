"""Load frozen physical-fit caches and prepare supervised tensors."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.forecasting.full.criteria import evidence
from src.forecasting.full.grammar import COHORTS, GRAPHS
from src.forecasting.full.model import OPS


def load(
    out: str | Path, part: str, norm: dict | None = None
) -> tuple[dict, dict]:
    """Load a supervised split and its normalization.

    Fit normalization only on train (norm=None); reuse it on other splits.
    The returned dictionaries contain predictor tensors and separate labels,
    cost tensors, pair metadata and rows for training/evaluation. The public
    inference function does not accept this cache.
    """
    directory = Path(out)
    metadata = json.loads((directory / (part + ".json")).read_text())
    datasets = {}
    norm = {} if norm is None else norm
    with np.load(directory / (part + ".npz")) as arrays:
        for cohort in COHORTS:
            rows = [row for row in metadata["rows"] if row["cohort"] == cohort]
            x = arrays[cohort + "_x"]
            mask = arrays[cohort + "_mask"]
            shape = (1, -1) + (1,) * (x.ndim - 2)
            if cohort not in norm:
                axes = (0, *range(2, x.ndim))
                norm[cohort] = (
                    x.mean(axes).reshape(shape),
                    x.std(axes).clip(0.03).reshape(shape),
                )
            mean, sd = norm[cohort]
            physical, accuracy, criterion, decisions = zip(
                *(evidence(cohort, row["fits"]) for row in rows)
            )
            for row, decision in zip(rows, decisions):
                row["decisions"] = decision
            labels = np.array([row["y"] for row in rows])
            operators = np.array(
                [
                    [
                        float(
                            operator
                            in {
                                node.op
                                for node in GRAPHS[cohort][row["y"]].nodes
                                if node.kind == "operation"
                            }
                        )
                        for operator in OPS
                    ]
                    for row in rows
                ],
                np.float32,
            )
            observation_ids = {row["id"] for row in rows}
            datasets[cohort] = dict(
                rows=rows,
                x=torch.tensor((x - mean) / sd),
                mask=torch.tensor(mask),
                physical=torch.tensor(np.stack(physical)),
                accuracy=torch.tensor(np.stack(accuracy)),
                criterion=torch.tensor(np.stack(criterion)),
                labels=torch.tensor(labels),
                ops=torch.tensor(operators),
                pairs=[
                    pair
                    for pair in metadata["pairs"]
                    if pair[0] in observation_ids
                ],
            )
    return datasets, norm


def batch_groups(data: dict) -> list[list[int]]:
    """Return row indices grouped by independent experimental unit."""
    groups = defaultdict(list)
    for index, row in enumerate(data["rows"]):
        groups[row["group"]].append(index)
    return list(groups.values())
