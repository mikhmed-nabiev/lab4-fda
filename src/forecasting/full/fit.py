"""Fit complete legal graphs using cohort-specific physical adapters."""

from time import perf_counter

import numpy as np

from src.forecasting.full.fitting.circuits import rlc
from src.forecasting.full.fitting.common import Fit
from src.forecasting.full.fitting.common import filled as filled
from src.forecasting.full.fitting.elasticity import plate, yeoh
from src.forecasting.full.fitting.elasticity import (
    plate_forward_example as plate_forward_example,
)
from src.forecasting.full.fitting.fluids import (
    euler,
    navier_stokes,
)
from src.forecasting.full.fitting.waves import (
    acoustics,
    maxwell,
    scalar,
)
from src.forecasting.full.grammar import CHOICES
from src.observations import Observation
from src.physics.dependencies import configure_dependencies

FITTERS = {
    "scalar": scalar,
    "yeoh": yeoh,
    "rlc": rlc,
    "euler": euler,
    "ns": navier_stokes,
    "maxwell": maxwell,
    "acoustics": acoustics,
    "plate": plate,
}


def fit_candidate(
    observation: Observation,
    cohort: str,
    bits: tuple[int, ...],
    warm: dict[str, float] | None = None,
) -> Fit:
    """Fit one legal graph from public measurements.

    Args:
        observation: Public coordinate-aware observations.
        cohort: Acquisition schema inferred from the observation.
        bits: Legal structural decision vector from CHOICES[cohort].
        warm: Compatible estimates from an earlier candidate.

    Returns:
        Fit with coefficients, uncertainty and available predictions. Numerical
        failures are explicit; a plate force fit has no trajectory prediction.
    """
    configure_dependencies()
    if tuple(bits) not in CHOICES[cohort]:
        raise ValueError(f"Illegal structural decisions for {cohort}: {bits}")
    try:
        return FITTERS[cohort](observation, bits, warm=warm)
    except (
        ValueError,
        FloatingPointError,
        np.linalg.LinAlgError,
        RuntimeError,
        OverflowError,
    ) as exc:
        return Fit(note=str(exc))


def fit_candidates(
    o: Observation,
    cohort: str,
    keep_predictions: bool = False,
) -> tuple[list[Fit], float]:
    """Fit all legal candidates and return fits in grammar order plus seconds."""
    configure_dependencies()
    fits = []
    start = perf_counter()
    for bits in CHOICES[cohort]:
        try:
            f = FITTERS[cohort](o, bits)
            if (f.error is not None and not np.isfinite(f.error)) or (
                f.residual is not None and not np.isfinite(f.residual)
            ):
                raise ValueError("nonfinite diagnostic")
        except (
            ValueError,
            FloatingPointError,
            np.linalg.LinAlgError,
            RuntimeError,
            OverflowError,
        ) as exc:
            f = Fit(note=str(exc))
        if not keep_predictions:
            f.prediction = None
        fits.append(f)
    return fits, perf_counter() - start
