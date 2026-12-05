"""Observation-conditioned structural dynamics shared by both readouts."""

import torch
from torch import nn

INPUT_CHANNELS = 54
ENCODING_CHANNELS = 16
STATE_CHANNELS = 8
REACTION_CHANNELS = 24
FORECAST_STEP = 0.4
FORECAST_STEPS = 8
DEFAULT_DIFFUSIVITY = 0.2
MAX_DOMAIN_DIMENSION = 3


def laplace(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Unit-grid Laplacian on (batch, channels, *grid) with zero-flux mask.

    Mask shape is (batch, 1, *grid). Each active neighboring pair exchanges
    equal and opposite flux; outside cells and holes have no flux.
    """
    result = torch.zeros_like(h)
    for axis in range(2, h.ndim):
        for shift in (-1, 1):
            neighbor = torch.roll(h, shift, axis)
            active_pair = torch.roll(mask, shift, axis) * mask
            border = [slice(None)] * h.ndim
            border[axis] = 0 if shift == 1 else -1
            active_pair[tuple(border)] = 0
            result += (neighbor - h) * active_pair
    return result


class ObservationDynamics(nn.Module):
    """Existing public encoder and explicit-Euler structural dynamics."""

    def __init__(self, d: float = DEFAULT_DIFFUSIVITY):
        super().__init__()
        self.d, self.dt, self.steps = d, FORECAST_STEP, FORECAST_STEPS
        if d < 0 or self.dt * d > 1 / (2 * MAX_DOMAIN_DIMENSION):
            raise ValueError(
                "Diffusivity violates the explicit unit-grid stability bound"
            )
        self.encoder = nn.Sequential(
            nn.Linear(INPUT_CHANNELS, ENCODING_CHANNELS), nn.Tanh()
        )
        self.reaction = nn.Sequential(
            nn.Linear(STATE_CHANNELS + ENCODING_CHANNELS, REACTION_CHANNELS),
            nn.Tanh(),
            nn.Linear(REACTION_CHANNELS, STATE_CHANNELS),
        )

    def encode(self, x, mask):
        """Return cell features, zero structural state and a channel mask."""
        encoded = self.encoder(x.movedim(1, -1))
        h = x.new_zeros((len(x), STATE_CHANNELS, *x.shape[2:]))
        return encoded, h, mask[:, None]

    def advance(self, h, encoded, cell_mask, force=0.0, direct=False):
        """Advance one masked reaction–diffusion step."""
        reaction = (
            self.reaction(torch.cat((h.movedim(1, -1), encoded), -1)).movedim(
                -1, 1
            )
            + force
        )
        return (
            reaction
            if direct
            else h + self.dt * (self.d * laplace(h, cell_mask) + reaction)
        ) * cell_mask

    @staticmethod
    def pool(h, cell_mask):
        """Average the hidden state over active cells."""
        return h.flatten(2).sum(-1) / cell_mask.flatten(2).sum(-1).clamp_min(1)
