"""Fit only forecasted graphs and their single-mechanism reductions."""

from dataclasses import fields
from time import perf_counter

import numpy as np

from src.forecasting.full.criteria import evidence, score
from src.forecasting.full.fit import fit_candidate
from src.forecasting.full.fitting.common import Fit
from src.forecasting.full.grammar import CHOICES, MECHANISMS, SLOTS
from src.observations import Observation


def fit_record(fit: Fit) -> dict:
    """Serialize diagnostics without copying or exporting trajectory arrays."""
    return {
        field.name: getattr(fit, field.name)
        for field in fields(Fit)
        if field.name != "prediction"
    } | {"prediction": None}


class LocalFits:
    """Per-observation fit ledger, with no access to supervision or fit cache.

    Fits are memoized only within one forecast. Consecutive selected graphs
    inherit compatible coefficients; reduced candidates start from the
    current selected fit. Some adapters have no warm-start optimizer.
    """

    def __init__(self, observation: Observation, cohort: str):
        self.observation = observation
        self.cohort = cohort
        self.fits: dict[int, Fit] = {}
        self.calls: list[dict] = []
        self.previous: dict[str, float] = {}
        self.criterion_seconds = 0.0

    @property
    def seconds(self) -> float:
        return sum(call["seconds"] for call in self.calls)

    def fit(self, index: int, phase: str, warm: dict) -> Fit:
        """Estimate a graph once; record every actual attempted physical fit."""
        if index not in self.fits:
            start = perf_counter()
            fit = fit_candidate(
                self.observation,
                self.cohort,
                CHOICES[self.cohort][index],
                warm=warm,
            )
            if any(
                value is not None and not np.isfinite(value)
                for value in (fit.error, fit.residual)
            ):
                fit = Fit(note="nonfinite diagnostic")
            self.fits[index] = fit
            self.calls.append(
                {
                    "index": index,
                    "phase": phase,
                    "seconds": perf_counter() - start,
                    "inherited": {
                        name: value
                        for name, value in warm.items()
                        if name in fit.parameters
                        and self.cohort in ("scalar", "rlc", "acoustics")
                    },
                    "success": fit.success,
                }
            )
        return self.fits[index]

    def assess(self, index: int, phase: str) -> dict:
        """Apply the existing Lab 2 criterion to active mechanisms only.

        Compare the selected graph with a legal one-slot reduction. Nonnested
        temporal-order, pressure-closure, Gent and fractional alternatives
        use the existing refitted-error rule. Absent mechanisms are never
        probed, and 'not_evaluated' is distinct from 'uncertain' and 'remove'.
        """
        start = perf_counter()
        before = self.seconds
        choices = CHOICES[self.cohort]
        bits = choices[index]
        warm = dict(self.previous)
        full = self.fit(index, f"{phase}_forecast", warm)
        if full.success:
            self.previous = dict(full.parameters)
        features = np.zeros((len(MECHANISMS), 4), np.float32)
        decisions = {}
        details = {}
        full_record = fit_record(full)
        for position, slot in enumerate(SLOTS[self.cohort]):
            if not bits[position]:
                decisions[slot] = "not_evaluated"
                continue
            reduced_bits = list(bits)
            reduced_bits[position] = 0
            if (
                tuple(reduced_bits) not in choices
                or score(full_record, self.cohort) is None
            ):
                decisions[slot] = "uncertain"
                continue
            reduced_index = choices.index(tuple(reduced_bits))
            reduced = self.fit(
                reduced_index, f"{phase}_reduced", full.parameters
            )
            # The original criterion operates on exactly this pair; no other
            # candidate can substitute for the currently selected full graph.
            sparse = [fit_record(Fit()) for _ in choices]
            sparse[index] = full_record
            sparse[reduced_index] = fit_record(reduced)
            vector, _, _, compared = evidence(self.cohort, sparse)
            features[slot] = vector.reshape(-1, 4)[slot]
            decisions[slot] = compared[slot]
            left, right = (
                score(sparse[reduced_index], self.cohort),
                score(full_record, self.cohort),
            )
            null = {2: "epsilon", 4: "C01", 6: "C20", 8: "R"}.get(slot)
            if slot == 1:
                null = "gamma" if bits[0] else "beta"
            details[slot] = {
                "reduced_index": reduced_index,
                "full_score": right,
                "reduced_score": left,
                "delta": left - right
                if left is not None and right is not None
                else None,
                "parameter": null,
                "estimate": full.parameters.get(null),
                "sd": full.sd.get(null),
                "rank": full.rank,
                "condition": full.condition,
                "reliable": bool(features[slot, 2]),
            }
        self.criterion_seconds += max(
            0.0, perf_counter() - start - (self.seconds - before)
        )
        return {
            "index": index,
            "fit": full,
            "decisions": decisions,
            "details": details,
            "features": features,
        }
