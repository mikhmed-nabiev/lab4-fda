"""Observation-only structural criteria and physical evidence."""

import numpy as np

from src.forecasting.full.grammar import CHOICES, MECHANISMS, SLOTS

NULL_SUPPORT_THRESHOLD = 2.0
MAX_CONDITION_NUMBER = 1e4
RECONSTRUCTION_VETO = 0.01
NON_NESTED_TOLERANCE = 1e-5
FAILURE_ERROR_CAP = 20.0


def score(f, cohort):
    if not f["success"]:
        return None
    return f["residual"] if cohort == "plate" else f["error"]


def evidence(
    cohort: str, fits: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Compute evidence, accuracy cost, disagreement cost and decisions.

    Fits are serialized Fit objects in CHOICES order. Each slot consists of
    bounded null support, reconstruction difference, reliability and signed
    decision. Unreliable null tests abstain unless reconstruction vetoes removal.
    """
    features = np.zeros((len(MECHANISMS), 4), np.float32)
    decisions = {}
    cost = np.zeros(len(fits), np.float32)
    ss = [score(f, cohort) for f in fits]
    cs = CHOICES[cohort]
    for j, slot in enumerate(SLOTS[cohort]):
        off = [k for k, b in enumerate(cs) if not b[j] and ss[k] is not None]
        on = [k for k, b in enumerate(cs) if b[j] and ss[k] is not None]
        if not off or not on:
            decisions[slot] = "uncertain"
            continue
        a = min(off, key=lambda i: ss[i])
        b = min(on, key=lambda i: ss[i])
        delta = ss[a] - ss[b]
        full = fits[b]
        null = {2: "epsilon", 4: "C01", 6: "C20", 8: "R"}.get(slot)
        if slot == 1:
            null = "gamma" if cs[b][0] else "beta"
        # Nested comparisons hold the other mechanism fixed.
        if null:
            reduced = list(cs[b])
            reduced[j] = 0
            if tuple(reduced) not in cs or ss[cs.index(tuple(reduced))] is None:
                decisions[slot] = "uncertain"
                continue
            a = cs.index(tuple(reduced))
            delta = ss[a] - ss[b]
            sd = full["sd"].get(null)
            z = None if sd is None or sd <= 0 else full["parameters"][null] / sd
            reliable = (
                z is not None
                and np.isfinite(z)
                and full["condition"] is not None
                and full["condition"] < MAX_CONDITION_NUMBER
            )
            decision = (
                "keep"
                if delta > RECONSTRUCTION_VETO
                or (reliable and z >= NULL_SUPPORT_THRESHOLD)
                else "remove"
                if reliable
                else "uncertain"
            )
            support = (
                np.tanh((z - NULL_SUPPORT_THRESHOLD) / NULL_SUPPORT_THRESHOLD)
                if reliable
                else 0.0
            )
        else:
            # Non-nested pressure closure, fractional order and Gent limit:
            # compare fitted predictive/force errors; near ties abstain.
            reliable = True
            support = 0.0
            tol = NON_NESTED_TOLERANCE
            decision = (
                "keep"
                if delta > tol
                else "remove"
                if delta < -tol
                else "uncertain"
            )
        d = {"keep": 1, "remove": -1, "uncertain": 0}[decision]
        features[slot] = [
            support,
            np.tanh(delta / RECONSTRUCTION_VETO),
            reliable,
            d,
        ]
        decisions[slot] = decision
        if d:
            cost += np.array(
                [float(bits[j] != (d > 0)) for bits in cs], np.float32
            ) / max(len(SLOTS[cohort]), 1)
    # Unsupported candidates have no fabricated error; explicit bounded failure cost.
    accuracy = np.array(
        [
            np.log1p(min(v, FAILURE_ERROR_CAP))
            if v is not None
            else np.log(FAILURE_ERROR_CAP + 1.0)
            for v in ss
        ],
        np.float32,
    )
    return features.ravel(), accuracy, cost, decisions
