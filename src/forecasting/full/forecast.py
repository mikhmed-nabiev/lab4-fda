"""Public-observation forecasting and successive candidate fitting."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.forecasting.full.criteria import evidence
from src.forecasting.full.fit import fit_candidate
from src.forecasting.full.grammar import CHOICES, GRAPHS
from src.forecasting.full.model import SharedPDE, probabilities
from src.forecasting.full.training import ALL_MODES
from src.observations import Observation


def load_forecaster(
    results: str | Path, mode: str = "pde_no_evidence"
) -> tuple[SharedPDE, dict]:
    """Restore a saved checkpoint and training-only normalization on CPU."""
    results = Path(results)
    model = SharedPDE(*ALL_MODES[mode])
    model.load_state_dict(
        torch.load(
            results / f"{mode}.pt", map_location="cpu", weights_only=True
        )
    )
    with np.load(results / "normalization.npz") as archive:
        normalization = {key: archive[key] for key in archive.files}
    return model.eval(), normalization


def forecast_trajectory(
    model: SharedPDE, observation: Observation, mean: np.ndarray, sd: np.ndarray
) -> tuple:
    """Observation-first forecast, or explicit historical exhaustive hybrid.

    Returns:
        Cohort, (steps, legal candidates) probabilities, state tensors,
        candidate records, cumulative evidence seconds, neural seconds.
        Each record holds its decoded DAG, Fit, fixed criterion decisions,
        and compatible estimates inherited from the preceding fit.
    """
    from dataclasses import asdict

    from src.forecasting.full.data import features
    from src.forecasting.full.fit import fit_candidates
    from src.forecasting.full.grammar import acquisition

    cohort = acquisition(observation)
    if not model.use_evidence:
        from src.forecasting.full.forward import run_forecast

        result = run_forecast(
            model,
            observation,
            {f"{cohort}_mean": mean, f"{cohort}_sd": sd},
            retain_states=True,
        )
        records = []
        for step, index in enumerate(result["probabilities"].argmax(-1), 1):
            diagnosis = result["checkpoints"].get(step, {})
            records.append(
                {
                    "index": int(index),
                    "graph": GRAPHS[cohort][index],
                    "fit": diagnosis.get("fit"),
                    "decisions": diagnosis.get("decisions", {}),
                    "inherited": {},
                }
            )
        return (
            cohort,
            result["probabilities"],
            result["states"],
            records,
            result["fit_seconds"],
            result["neural_seconds"],
        )
    features_array, mask = features(observation, cohort)
    candidate_fits, fit_seconds = fit_candidates(observation, cohort)
    physical, _, _, decisions = evidence(
        cohort, [asdict(fit) for fit in candidate_fits]
    )
    x = torch.tensor((features_array[None] - mean) / sd)
    mask_tensor = torch.tensor(mask[None])
    physical_tensor = torch.tensor(physical[None])
    start = perf_counter()
    with torch.no_grad():
        logits, _, states = model(x, mask_tensor, physical_tensor, states=True)
        trajectory = probabilities(logits, cohort)[0].numpy()
    neural_seconds = perf_counter() - start
    previous = {}
    records = []
    for candidate_index in trajectory.argmax(-1):
        candidate_index = int(candidate_index)
        bits = CHOICES[cohort][candidate_index]
        warm = dict(previous)
        fit = fit_candidate(observation, cohort, bits, warm=warm)
        if fit.success:
            previous = fit.parameters
        records.append(
            dict(
                index=candidate_index,
                graph=GRAPHS[cohort][candidate_index],
                fit=fit,
                decisions=decisions,
                inherited={
                    name: value
                    for name, value in warm.items()
                    if name in fit.parameters
                    and cohort in ("scalar", "rlc", "acoustics")
                },
            )
        )
    return cohort, trajectory, states, records, fit_seconds, neural_seconds


def forecast(
    model: SharedPDE, observation: Observation, normalization: dict
) -> tuple:
    """Predict without a label, true parameter, provenance or pairing input."""
    from src.forecasting.full.grammar import acquisition

    cohort = acquisition(observation)
    return forecast_trajectory(
        model,
        observation,
        normalization[f"{cohort}_mean"],
        normalization[f"{cohort}_sd"],
    )
