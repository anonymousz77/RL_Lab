"""Generalised Advantage Estimation with separate termination and truncation."""

from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    last_values: torch.Tensor,
    trunc_values: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE(lambda) over a ``[T, N]`` rollout.

    Args:
        rewards: reward received after acting in ``s_t``.
        values: ``V(s_t)`` at collection time.
        terminated: episode ended at a terminal state (no bootstrap).
        truncated: episode cut by the time limit (bootstrap with ``trunc_values``).
        last_values: ``V(s_T)`` of the state each env is in after the last step.
        trunc_values: ``V(final_obs)`` where ``truncated`` is set, 0 elsewhere.

    Returns:
        ``(advantages, returns)`` with ``returns = advantages + values``.
    """
    steps = rewards.shape[0]
    term = terminated.to(rewards.dtype)
    trunc = truncated.to(rewards.dtype)
    done = torch.clamp(term + trunc, max=1.0)
    advantages = torch.zeros_like(rewards)
    last_adv = torch.zeros_like(last_values)
    for t in reversed(range(steps)):
        next_value = last_values if t == steps - 1 else values[t + 1]
        bootstrap = next_value * (1.0 - done[t]) + trunc_values[t] * trunc[t]
        delta = rewards[t] + gamma * bootstrap - values[t]
        last_adv = delta + gamma * lam * (1.0 - done[t]) * last_adv
        advantages[t] = last_adv
    return advantages, advantages + values
