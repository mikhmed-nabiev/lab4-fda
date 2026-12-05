"""Training and batched inference for the shared forecasting network."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from src.forecasting.full.cache import batch_groups
from src.forecasting.full.grammar import CHOICES, GRAPHS
from src.forecasting.full.model import SharedPDE, probabilities

MODES = {
    "pde_evidence": (0.2, True, False),
    "ode_evidence": (0.0, True, False),
    "pde_no_evidence": (0.2, False, False),
    "direct_evidence": (0.0, True, True),
}
# Keep legacy checkpoint names and their original reproduction loop intact.
OBSERVATION_MODES = {
    "pde_no_evidence": MODES["pde_no_evidence"],
    "ode_observation": (0.0, False, False),
    "direct_observation": (0.0, False, True),
}
ALL_MODES = MODES | OBSERVATION_MODES

LEARNING_RATE = 0.003
WEIGHT_DECAY = 1e-4
GROUPS_PER_BATCH = 6
MAX_GRADIENT_NORM = 5.0
VALIDATION_INTERVAL = 10
PREDICTION_BATCH_SIZE = 32
GRAPH_SIZE_SCALE = 43
TRAJECTORY_WEIGHT = 0.25
ACCURACY_WEIGHT = 0.30
COMPLEXITY_WEIGHT = 0.06
CRITERION_WEIGHT = 0.25
ROBUSTNESS_WEIGHT = 0.5
OPERATOR_WEIGHT = 0.1


def training_loss(
    model: SharedPDE, data: dict, cohort: str, indices: list[int]
) -> torch.Tensor:
    """Compute the accepted supervised, physical and intervention objective.

    Args:
        model: Shared forecasting network.
        data: Cached observations, labels, candidate costs and pair metadata.
        cohort: Acquisition schema defining the legal structural combinations.
        indices: Observation indices for complete experimental groups.

    Returns:
        Differentiable scalar objective for the selected batch.
    """
    logits, auxiliary, _ = model(
        data["x"][indices],
        data["mask"][indices],
        data["physical"][indices] if model.use_evidence else None,
    )
    trajectory = probabilities(logits, cohort)
    labels = data["labels"][indices]
    final = trajectory[:, -1]
    nll = -torch.log(
        trajectory.gather(
            -1, labels[:, None, None].expand(-1, trajectory.shape[1], 1)
        )
        .squeeze(-1)
        .clamp_min(1e-8)
    )
    complexity = final.new_tensor(
        [len(graph.nodes) / GRAPH_SIZE_SCALE for graph in GRAPHS[cohort]]
    )
    expected_cost = (
        (
            final
            * (
                ACCURACY_WEIGHT * data["accuracy"][indices]
                + COMPLEXITY_WEIGHT * complexity
                + CRITERION_WEIGHT * data["criterion"][indices]
            )
        )
        .sum(1)
        .mean()
    )

    locations = {
        data["rows"][index]["id"]: position
        for position, index in enumerate(indices)
    }
    matched = [
        (locations[reference], locations[modified])
        for reference, modified, category, mechanism in data["pairs"]
        if category != "structural"
        and mechanism != "shuffle"
        and reference in locations
        and modified in locations
    ]
    consistency = (
        (final[[a for a, b in matched]] - final[[b for a, b in matched]])
        .square()
        .mean()
        if matched
        else final.new_zeros(())
    )
    return (
        nll[:, -1].mean()
        + TRAJECTORY_WEIGHT * nll.mean()
        + expected_cost
        + ROBUSTNESS_WEIGHT * consistency
        + OPERATOR_WEIGHT
        * F.binary_cross_entropy_with_logits(
            auxiliary[:, -1], data["ops"][indices]
        )
    )


def train(
    training: dict, valid: dict, name: str, seed: int, epochs: int
) -> tuple[SharedPDE, list[dict], int]:
    """Train on complete groups and select the checkpoint by validation only.

    The dictionaries come from cache.load. Physical fits and target
    graph indices are fixed before optimization. All losses are differentiable
    expectations over the legal structural combinations.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SharedPDE(*ALL_MODES[name])
    opt = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history = []
    best = None
    for ep in range(epochs):
        model.train()
        jobs = []
        for cohort, data in training.items():
            groups = batch_groups(data)
            rng.shuffle(groups)
            jobs.extend(
                (
                    cohort,
                    [
                        i
                        for group in groups[k : k + GROUPS_PER_BATCH]
                        for i in group
                    ],
                )
                for k in range(0, len(groups), GROUPS_PER_BATCH)
            )
        rng.shuffle(jobs)
        for cohort, indices in jobs:
            loss = training_loss(model, training[cohort], cohort, indices)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), MAX_GRADIENT_NORM
            )
            opt.step()
        if (ep + 1) % VALIDATION_INTERVAL == 0 or ep == epochs - 1:
            model.eval()
            group_accuracies = []
            for cohort, data in valid.items():
                if len(CHOICES[cohort]) == 1:
                    continue
                predictions = predict(model, data, cohort)
                group_accuracies.extend(
                    [
                        np.mean(
                            predictions[group, -1].argmax(-1)
                            == data["labels"][group].numpy()
                        )
                        for group in batch_groups(data)
                    ]
                )
            val = float(np.mean(group_accuracies))
            history.append(dict(epoch=ep + 1, validation_group_exact=val))
            print(name, ep + 1, round(val, 4), flush=True)
            if best is None or val > best[0]:
                best = (val, ep + 1, deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model.eval(), history, best[1]


def predict(model: SharedPDE, data: dict, cohort: str) -> np.ndarray:
    """Return (records, checkpoints, legal graphs) probabilities in cache order."""
    with torch.no_grad():
        return torch.cat(
            [
                probabilities(
                    model(
                        data["x"][i : i + PREDICTION_BATCH_SIZE],
                        data["mask"][i : i + PREDICTION_BATCH_SIZE],
                        data["physical"][i : i + PREDICTION_BATCH_SIZE]
                        if model.use_evidence
                        else None,
                    )[0],
                    cohort,
                )
                for i in range(0, len(data["rows"]), PREDICTION_BATCH_SIZE)
            ]
        ).numpy()
