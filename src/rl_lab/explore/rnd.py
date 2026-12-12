"""Random Network Distillation bonus (Burda et al., 2019)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from rl_lab.agent.model import FeatureNet


class RunningStd:
    """Welford running variance of a scalar stream."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, values: npt.NDArray[np.float64]) -> None:
        for v in values.ravel():
            self.count += 1
            delta = float(v) - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (float(v) - self.mean)

    @property
    def std(self) -> float:
        if self.count < 2:
            return 1.0
        return float(np.sqrt(self.m2 / (self.count - 1))) + 1e-8


class RNDBonus:
    """Intrinsic reward = beta * prediction error / running std of the error."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int],
        beta: float,
        feature_dim: int = 64,
        lr: float = 1e-4,
        update_proportion: float = 0.25,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.beta = beta
        self.update_proportion = update_proportion
        self.target = FeatureNet(obs_shape, feature_dim).to(device)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = FeatureNet(obs_shape, feature_dim, hidden=128).to(device)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self.stats = RunningStd()

    @torch.no_grad()
    def __call__(self, next_images: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        obs = torch.as_tensor(next_images, device=self.device)
        err = (self.predictor(obs) - self.target(obs)).pow(2).sum(-1).double().cpu().numpy()
        self.stats.update(err)
        out: npt.NDArray[np.float32] = (self.beta * err / self.stats.std).astype(np.float32)
        return out

    def update(self, obs: torch.Tensor, minibatches: int) -> float:
        """Train the predictor on a random ``update_proportion`` of ``obs``."""
        size = obs.shape[0]
        keep = torch.rand(size) < self.update_proportion
        sample = obs[keep.to(obs.device)]
        if sample.shape[0] == 0:
            return 0.0
        losses = []
        for chunk in torch.chunk(sample, max(1, minibatches)):
            loss = (self.predictor(chunk) - self.target(chunk)).pow(2).sum(-1).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.predictor.parameters(), 0.5)
            self.optimizer.step()
            losses.append(float(loss.detach()))
        return float(np.mean(losses))

    def state_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.state_dict(),
            "predictor": self.predictor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "stats": (self.stats.count, self.stats.mean, self.stats.m2),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.target.load_state_dict(state["target"])
        self.predictor.load_state_dict(state["predictor"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.stats.count, self.stats.mean, self.stats.m2 = state["stats"]
