"""Teacher-off evaluation on fixed held-out seeds, batched across episodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from rl_lab.envs.registry import make_env
from rl_lab.envs.vector import Outcome, classify

EVAL_SEED_BASE = 10_000_000


@dataclass
class EvalResult:
    episodes: int
    success: float
    mean_return: float
    mean_length: float
    lava: float
    timeout: float

    def as_dict(self, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}/success": self.success,
            f"{prefix}/return": self.mean_return,
            f"{prefix}/length": self.mean_length,
            f"{prefix}/lava": self.lava,
            f"{prefix}/timeout": self.timeout,
        }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    env_name: str,
    episodes: int,
    greedy: bool = False,
    seed: int = 0,
    seed_base: int = EVAL_SEED_BASE,
    batch: int = 64,
    device: str = "cpu",
) -> EvalResult:
    """Run ``episodes`` episodes (layout seeds ``seed_base + i``) with the student only.

    Action sampling uses a private generator seeded with ``seed`` so evaluation never
    perturbs the training RNG streams.
    """
    gen = torch.Generator().manual_seed(seed)
    returns: list[float] = []
    lengths: list[int] = []
    outcomes: list[Outcome] = []
    for start in range(0, episodes, batch):
        count = min(batch, episodes - start)
        envs = [make_env(env_name) for _ in range(count)]
        obs = np.stack(
            [e.reset(seed=seed_base + start + i)[0]["image"] for i, e in enumerate(envs)]
        )
        active = np.ones(count, dtype=bool)
        ep_ret = np.zeros(count)
        ep_len = np.zeros(count, dtype=np.int64)
        while active.any():
            idx = np.flatnonzero(active)
            logits, _ = model(torch.as_tensor(obs[idx], device=device))
            logits = logits.cpu()
            if greedy:
                acts = logits.argmax(-1)
            else:
                acts = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(1)
            for j, a in zip(idx, acts.tolist(), strict=True):
                o, r, term, trunc, _ = envs[j].step(int(a))
                ep_ret[j] += r
                ep_len[j] += 1
                obs[j] = o["image"]
                if term or trunc:
                    active[j] = False
                    returns.append(float(ep_ret[j]))
                    lengths.append(int(ep_len[j]))
                    outcomes.append(classify(float(r), bool(term), bool(trunc)))
        for e in envs:
            e.close()
    oc = np.array([int(o) for o in outcomes])
    return EvalResult(
        episodes=episodes,
        success=float(np.mean(oc == Outcome.SUCCESS)),
        mean_return=float(np.mean(returns)),
        mean_length=float(np.mean(lengths)),
        lava=float(np.mean(oc == Outcome.LAVA)),
        timeout=float(np.mean(oc == Outcome.TIMEOUT)),
    )
