"""Read frozen observation groups and encode DAG supervision directly."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.forecasting.observation_features import COHORTS, acquisition, features
from src.forecasting.pilot.model import (
    SLOTS,
    collection_context,
    public_context,
)
from src.forecasting.structure import NO_NODE, GraphContext, encode_graph
from src.graph import ExpressionDAG
from src.observations import Observation

PARTITIONS = (
    "train",
    "validation",
    "interpolation",
    "parameter_extrapolation",
    "condition_extrapolation",
)


def graph_key(graph: ExpressionDAG) -> tuple:
    """Canonical graph identity preserving ordered ports and root order."""
    target = encode_graph(graph)
    return (
        target.context.coordinates,
        target.node_count,
        target.equation_count,
        *(values.tobytes() for values in target.nodes.values()),
        target.z.tobytes(),
        target.roots.tobytes(),
    )


@dataclass
class Split:
    """Public inputs and separately derived supervision for one frozen split."""

    x: torch.Tensor
    mask: torch.Tensor
    targets: dict[str, torch.Tensor]
    ids: list[str]
    groups: list[list[int]]
    graph_records: list[dict]
    bindings: list[dict]
    contexts: list[GraphContext]
    pairs: list[tuple[int, int]]
    group_ids: list[str]
    raw_x: torch.Tensor
    preprocessing_seconds: float


def _targets(encoded, slots=SLOTS, quantities=1):
    """Pack categorical target classes and padding masks for the compact heads."""
    if encoded.node_count > slots:
        raise ValueError("Graph exceeds pilot node capacity")
    occupied = encoded.z[:slots, :slots].transpose(1, 2, 0)
    operands = np.where(occupied.any(axis=-1), occupied.argmax(axis=-1), slots)
    if len(encoded.bindings) > quantities:
        raise ValueError("Too many observation bindings")
    bindings = np.full(quantities, -1)
    bindings[: len(encoded.bindings)] = np.where(
        encoded.bindings == NO_NODE, slots, encoded.bindings
    )
    return {
        "node_count": encoded.node_count - 1,
        "equation_count": encoded.equation_count - 1,
        **{key: values[:slots] for key, values in encoded.nodes.items()},
        "operands": operands,
        "roots": encoded.roots,
        "bindings": bindings,
    }


def load_scalar_splits(root: Path) -> tuple[dict[str, Split], dict]:
    """Load committed scalar rows and fit normalization on training inputs."""
    return load_splits(root, "scalar")


def load_splits(
    root,
    cohort,
    partitions=PARTITIONS,
    *,
    slots=SLOTS,
    quantities=1,
    collection=False,
):
    """Keep grids homogeneous and normalization fixed after the training split."""
    if not partitions or partitions[0] != "train":
        raise ValueError("Load training normalization first")
    reservations = json.loads((root / "private_reservation.json").read_text())[
        "groups"
    ]
    splits = {}
    for partition in partitions:
        x, masks, targets, ids, groups = [], [], [], [], []
        graph_records, bindings, contexts, pairs = [], [], [], []
        group_ids = []
        preprocessing_seconds = 0.0
        for group in reservations:
            if group["cohort"] != cohort or group["partition"] != partition:
                continue
            path = root / "trusted" / group["group"]
            if not (path / "private_group.json").exists():
                continue
            public = json.loads((path / "public.json").read_text())
            private = json.loads((path / "private.json").read_text())
            truth = {row["observation_id"]: row for row in private["truth"]}
            interventions = {
                row["pair_id"]: row for row in private["interventions"]
            }
            locations = {}
            for row in public["observations"]:
                observation = Observation.from_dict(row)
                start = perf_counter()
                schema = acquisition(observation)
                if schema != cohort:
                    raise ValueError("Public acquisition mismatch")
                context = (
                    collection_context(observation)
                    if collection
                    else public_context(observation)
                )
                features_x, features_mask = features(observation, schema)
                preprocessing_seconds += perf_counter() - start
                record = truth[observation.id]
                graph = ExpressionDAG.from_dict(record["graph"])
                encoded = encode_graph(
                    graph, record["field_bindings"], context=context
                )
                locations[observation.id] = len(ids)
                ids.append(observation.id)
                group_ids.append(group["group"])
                x.append(features_x)
                masks.append(features_mask)
                targets.append(_targets(encoded, slots, quantities))
                graph_records.append(record["graph"])
                bindings.append(record["field_bindings"])
                contexts.append(context)
            groups.append(list(locations.values()))
            for pair in public["pairs"]:
                intervention = interventions[pair["id"]]
                if (
                    intervention["category"] != "structural"
                    and intervention["mechanism"] != "shuffle"
                ):
                    pairs.append(
                        (
                            locations[pair["reference"]],
                            locations[pair["modified"]],
                        )
                    )

        values = np.stack(x)
        if partition == "train":
            axes = (0, *range(2, values.ndim))
            shape = (1, -1) + (1,) * (values.ndim - 2)
            normalization = {
                "mean": values.mean(axes).reshape(shape),
                "sd": values.std(axes).clip(0.03).reshape(shape),
            }
            if collection:
                # Per-schema centering would erase the public schema indicators.
                normalization["mean"][:, -len(COHORTS) :] = 0
                normalization["sd"][:, -len(COHORTS) :] = 1
        splits[partition] = Split(
            torch.from_numpy(
                (values - normalization["mean"]) / normalization["sd"]
            ),
            torch.from_numpy(np.stack(masks)),
            {
                key: torch.from_numpy(
                    np.stack([row[key] for row in targets])
                ).long()
                for key in targets[0]
            },
            ids,
            groups,
            graph_records,
            bindings,
            contexts,
            pairs,
            group_ids,
            torch.from_numpy(values),
            preprocessing_seconds,
        )
    return splits, normalization
