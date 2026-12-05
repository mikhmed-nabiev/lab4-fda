"""Observation-first forecasting, optionally with one local feedback checkpoint."""

from time import perf_counter

import numpy as np
import torch

from src.forecasting.full.data import features
from src.forecasting.full.grammar import GRAPHS, SLOTS, acquisition
from src.forecasting.full.local_criteria import LocalFits
from src.forecasting.full.model import SharedPDE, probabilities
from src.observations import Observation

FEEDBACK_STEP = 4
MAX_FEEDBACK_FORCE = 1.0


def encode_observation(observation: Observation, normalization: dict) -> tuple:
    """Construct model tensors from measured values, masks and coordinates."""
    cohort = acquisition(observation)
    values, mask = features(observation, cohort)
    mean, sd = normalization[f"{cohort}_mean"], normalization[f"{cohort}_sd"]
    return (
        cohort,
        torch.tensor((values[None] - mean) / sd),
        torch.tensor(mask[None]),
    )


def forecast_structure(
    model: SharedPDE,
    observation: Observation,
    normalization: dict,
    retain_states: bool = False,
) -> dict:
    """Predict a complete structural trajectory without fitting any model."""
    if model.use_evidence:
        raise ValueError("Use an observation-conditioned checkpoint")
    start = perf_counter()
    cohort, x, mask = encode_observation(observation, normalization)
    preprocessing = perf_counter() - start
    start = perf_counter()
    with torch.no_grad():
        logits, _, states = model(x, mask, states=retain_states)
        trajectory = probabilities(logits, cohort)[0].numpy()
    return {
        "cohort": cohort,
        "probabilities": trajectory,
        "states": states,
        "preprocessing_seconds": preprocessing,
        "neural_seconds": perf_counter() - start,
    }


def feedback_force(
    model: SharedPDE, cohort: str, diagnosis: dict, step: int
) -> torch.Tensor:
    """Project signed, bounded criterion support into the existing state space.

    If R is the active readout, solve R f = s / remaining_time in the
    minimum-norm sense. The force is bounded and held until the final step.
    Neither the backbone nor a new feedback network is trained or tuned.
    """
    slots = list(SLOTS[cohort])
    if not slots:
        return model.readout.weight.new_zeros((1, model.readout.in_features))
    evidence = diagnosis["features"][slots]
    strength = np.maximum.reduce(
        [
            np.abs(evidence[:, 0]),
            np.abs(evidence[:, 1]),
            0.25 * evidence[:, 2],
        ]
    )
    signed = evidence[:, 3] * strength
    readout = model.readout.weight[slots]
    remaining = (model.steps - step) * model.dt
    force = torch.linalg.pinv(readout, rtol=1e-5) @ readout.new_tensor(
        signed / remaining
    )
    force = force * (
        MAX_FEEDBACK_FORCE / force.norm().clamp_min(MAX_FEEDBACK_FORCE)
    )
    return force[None]


def run_forecast(
    model: SharedPDE,
    observation: Observation,
    normalization: dict,
    *,
    sequential: bool = False,
    retain_states: bool = False,
) -> dict:
    """Forecast, then fit and evaluate the selected graph.

    The optional extension fits the current graph after step four, evaluates
    only its active slots, and evolves the remaining steps with the resulting
    force. The primary model is fit-free until its final structural forecast.
    Final criterion decisions are advisory, never a hidden graph override.
    """
    if model.use_evidence:
        raise ValueError("Use an observation-conditioned checkpoint")
    if sequential and (model.direct or model.steps <= FEEDBACK_STEP):
        raise ValueError("Feedback requires the eight-step evolution")
    checkpoints = {}
    feedback_seconds = 0.0
    if not sequential:
        result = forecast_structure(
            model, observation, normalization, retain_states
        )
        cohort = result["cohort"]
        ledger = LocalFits(observation, cohort)
    else:
        start = perf_counter()
        cohort, x, mask = encode_observation(observation, normalization)
        preparation = perf_counter() - start
        ledger = LocalFits(observation, cohort)

        def checkpoint(step: int, logits: torch.Tensor) -> torch.Tensor | None:
            nonlocal feedback_seconds
            if step != FEEDBACK_STEP:
                return None
            start = perf_counter()
            index = int(probabilities(logits, cohort)[0].argmax())
            diagnosis = ledger.assess(index, "checkpoint")
            feedback_seconds += perf_counter() - start
            force = feedback_force(model, cohort, diagnosis, step)
            diagnosis["force"] = force[0].numpy().tolist()
            checkpoints[step] = diagnosis
            return force

        start = perf_counter()
        with torch.no_grad():
            logits, _, states = model(
                x, mask, states=retain_states, feedback=checkpoint
            )
            trajectory = probabilities(logits, cohort)[0].numpy()
        result = {
            "cohort": cohort,
            "probabilities": trajectory,
            "states": states,
            "preprocessing_seconds": preparation,
            "neural_seconds": max(
                0.0, perf_counter() - start - feedback_seconds
            ),
        }
    trajectory = result["probabilities"]
    final_step = len(trajectory)
    index = int(trajectory[-1].argmax())
    checkpoints[final_step] = ledger.assess(index, "final")
    result.update(
        graph=GRAPHS[cohort][index],
        index=index,
        checkpoints=checkpoints,
        fit_calls=ledger.calls,
        fit_seconds=ledger.seconds,
        criterion_seconds=ledger.criterion_seconds,
    )
    return result
