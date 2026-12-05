"""Public acquisition schema -> restricted, typed mechanism grammar.

These constructors predate forecasting. Only the structural decisions are
learned; no model identifier is a target or predictor feature.
"""

from itertools import product

import numpy as np

from src.forecasting.observation_features import COHORTS as COHORTS
from src.forecasting.observation_features import acquisition as acquisition
from src.forecasting.scalar.forecast import (
    canonical,
    reconstruct_graph,
)
from src.graph import ExpressionDAG
from src.physics import (
    circuits,
    constitutive,
    constrained,
    coupled,
)

MECHANISMS = (
    "second_time_derivative",
    "dissipation",
    "modulated_compressibility",
    "kinetic_energy_subtraction",
    "second_invariant",
    "finite_stretch",
    "quadratic_energy",
    "fractional_memory",
    "resistance",
)
SLOTS = {
    "scalar": (0, 1),
    "acoustics": (2,),
    "euler": (3,),
    "ns": (),
    "maxwell": (),
    "plate": (4, 5),
    "yeoh": (6,),
    "rlc": (7, 8),
}


def graph(cohort: str, bits: tuple[int, ...]) -> ExpressionDAG:
    """Decode legal mechanism indicators into a complete typed equation DAG."""
    if cohort == "scalar":
        return reconstruct_graph(1 + bits[0], bool(bits[1]))
    if cohort == "acoustics":
        return coupled.coupled_graph("M05" if bits[0] else "M04")
    if cohort == "euler":
        return coupled.coupled_graph("M06" if bits[0] else "M15")
    if cohort == "ns":
        return constrained.constrained_graph("M07")
    if cohort == "maxwell":
        return constrained.constrained_graph("M08")
    if cohort == "plate":
        if tuple(bits) == (1, 1):
            raise ValueError("Mutually exclusive constitutive alternatives")
        return constitutive.constitutive_graph(
            "M18" if bits[1] else "M17" if bits[0] else "M09"
        )
    if cohort == "yeoh":
        return constitutive.constitutive_graph("M10", bool(bits[0]))
    if cohort == "rlc":
        return circuits.circuit_graph(
            "M12" if bits[0] else "M11", resistor=bool(bits[1])
        )
    raise ValueError(cohort)


CHOICES = {
    c: tuple(
        b
        for b in product((0, 1), repeat=len(SLOTS[c]))
        if c != "plate" or b != (1, 1)
    )
    for c in COHORTS
}
GRAPHS = {c: [graph(c, b) for b in CHOICES[c]] for c in COHORTS}
SIGNATURES = {c: [canonical(g) for g in gs] for c, gs in GRAPHS.items()}


def label(cohort: str, g: ExpressionDAG) -> int:
    """Locate a supervised DAG by its canonical expression signature."""
    return SIGNATURES[cohort].index(canonical(g))


def target(cohort: str, index: int) -> np.ndarray:
    """Embed local structural decisions in the nine shared mechanism slots."""
    y = np.zeros(len(MECHANISMS), np.float32)
    y[list(SLOTS[cohort])] = CHOICES[cohort][index]
    return y
