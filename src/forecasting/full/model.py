"""Shared reaction–diffusion dynamics and restricted graph probabilities."""

from collections.abc import Callable

import torch
from torch import nn

from src.forecasting.dynamics import (
    DEFAULT_DIFFUSIVITY as DEFAULT_DIFFUSIVITY,
)
from src.forecasting.dynamics import (
    ENCODING_CHANNELS as ENCODING_CHANNELS,
)
from src.forecasting.dynamics import (
    FORECAST_STEP as FORECAST_STEP,
)
from src.forecasting.dynamics import (
    FORECAST_STEPS as FORECAST_STEPS,
)
from src.forecasting.dynamics import (
    INPUT_CHANNELS as INPUT_CHANNELS,
)
from src.forecasting.dynamics import (
    MAX_DOMAIN_DIMENSION as MAX_DOMAIN_DIMENSION,
)
from src.forecasting.dynamics import (
    REACTION_CHANNELS as REACTION_CHANNELS,
)
from src.forecasting.dynamics import (
    STATE_CHANNELS as STATE_CHANNELS,
)
from src.forecasting.dynamics import (
    ObservationDynamics,
)
from src.forecasting.dynamics import (
    laplace as laplace,
)
from src.forecasting.full.grammar import (
    CHOICES,
    GRAPHS,
    MECHANISMS,
    SLOTS,
)

EVIDENCE_CHANNELS = 4 * len(MECHANISMS)

OPS = sorted(
    {
        n.op
        for gs in GRAPHS.values()
        for g in gs
        for n in g.nodes
        if n.kind == "operation"
    }
)


class SharedPDE(ObservationDynamics):
    """Shared eight-channel structural state, never a physical field solver."""

    def __init__(
        self,
        d: float = DEFAULT_DIFFUSIVITY,
        use_evidence: bool = True,
        direct: bool = False,
    ):
        super().__init__(d)
        self.direct = direct
        self.use_evidence = use_evidence
        self.force = nn.Linear(EVIDENCE_CHANNELS, STATE_CHANNELS, bias=False)
        nn.init.zeros_(self.force.weight)
        self.readout = nn.Linear(STATE_CHANNELS, len(MECHANISMS))
        self.aux = nn.Linear(STATE_CHANNELS, len(OPS))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        phys: torch.Tensor | None = None,
        states: bool = False,
        feedback: Callable[[int, torch.Tensor], torch.Tensor | None]
        | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Evolve from zero state using explicit Euler (or the direct control).

        Args:
            x: Normalized (batch, 54, *grid) observations.
            mask: (batch, *grid) active-cell indicators.
            phys: (batch, 36) evidence features for the historical hybrid only.
            states: Whether to retain the eight-channel state at every step.
            feedback: Optional checkpoint callback returning a state force for
                subsequent steps. Only for observation-conditioned evolution.

        Returns:
            Mechanism logits (batch, steps, 9), operator logits, and states.
        """
        if self.use_evidence and phys is None:
            raise ValueError("The exhaustive-evidence hybrid requires evidence")
        if feedback is not None and (self.use_evidence or self.direct):
            raise ValueError(
                "Sequential feedback requires observation evolution"
            )
        encoded, h, cell_mask = self.encode(x, mask)
        structural_logits = []
        operator_logits = []
        trace = []
        force = (
            self.force(phys).reshape(
                len(x), STATE_CHANNELS, *([1] * (x.ndim - 2))
            )
            if self.use_evidence
            else 0.0
        )
        for step in range(1 if self.direct else self.steps):
            h = self.advance(h, encoded, cell_mask, force, self.direct)
            pooled = self.pool(h, cell_mask)
            structural_logits.append(self.readout(pooled))
            operator_logits.append(self.aux(pooled))
            if states:
                trace.append(h)
            if feedback is not None and step + 1 < self.steps:
                update = feedback(step + 1, structural_logits[-1])
                if update is not None:
                    force = update.reshape(
                        len(x), STATE_CHANNELS, *([1] * (x.ndim - 2))
                    )
        return (
            torch.stack(structural_logits, 1),
            torch.stack(operator_logits, 1),
            trace,
        )


def probabilities(logits: torch.Tensor, cohort: str) -> torch.Tensor:
    """Normalize structural scores over legal decision combinations only."""
    slots = SLOTS[cohort]
    if not slots:
        return logits.new_ones((*logits.shape[:-1], 1))
    active_logits = logits[..., list(slots)]
    legal_bits = active_logits.new_tensor(CHOICES[cohort])
    return (active_logits[..., None, :] * legal_bits).sum(-1).softmax(-1)
