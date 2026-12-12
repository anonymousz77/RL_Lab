"""Actor-critic CNN for historical DoorKey observations.

Network design follows LLM4Teach ``algos/model.py`` (MLPBase, Apache-2.0): three 3x3
convolutions (16/32/64 channels) with ReLU and separate actor/critic MLP heads. Changes
(ADR-0010): a 2x2 max-pool after the second convolution, 128-unit heads, and inputs
scaled per channel to [0, 1].
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

# Maximum code per observation channel: object type, colour, state, agent direction.
CHANNEL_SCALE = (10.0, 5.0, 2.0, 4.0)


def conv_trunk(in_channels: int, channels: Sequence[int], pool: bool) -> nn.Sequential:
    c1, c2, c3 = channels
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, c1, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(c1, c2, 3, padding=1),
        nn.ReLU(),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2, ceil_mode=True))
    layers += [nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(), nn.Flatten()]
    return nn.Sequential(*layers)


def to_input(obs: torch.Tensor) -> torch.Tensor:
    """(B, W, H, 4) integer codes -> (B, 4, W, H) floats in [0, 1]."""
    scale = torch.tensor(CHANNEL_SCALE, dtype=torch.float32, device=obs.device)
    return (obs.float() / scale).permute(0, 3, 1, 2)


class ActorCritic(nn.Module):
    """Policy logits and state value from one observation batch."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        n_actions: int,
        channels: Sequence[int] = (16, 32, 64),
        hidden: int = 128,
        pool: bool = True,
    ) -> None:
        super().__init__()
        width, height, depth = obs_shape
        self.obs_shape = obs_shape
        self.n_actions = n_actions
        self.trunk = conv_trunk(depth, channels, pool)
        with torch.no_grad():
            n_features = int(self.trunk(torch.zeros(1, depth, width, height)).shape[1])
        self.actor = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
        )
        self.critic = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(to_input(obs))
        return self.actor(features), self.critic(features).squeeze(-1)


class FeatureNet(nn.Module):
    """Conv trunk + linear embedding, used for RND target and predictor."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        out_dim: int = 64,
        channels: Sequence[int] = (16, 32, 64),
        pool: bool = True,
        hidden: int = 0,
    ) -> None:
        super().__init__()
        width, height, depth = obs_shape
        self.trunk = conv_trunk(depth, channels, pool)
        with torch.no_grad():
            n_features = int(self.trunk(torch.zeros(1, depth, width, height)).shape[1])
        head: list[nn.Module]
        if hidden:
            head = [nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, out_dim)]
        else:
            head = [nn.Linear(n_features, out_dim)]
        self.head = nn.Sequential(*head)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(to_input(obs)))  # type: ignore[no-any-return]
