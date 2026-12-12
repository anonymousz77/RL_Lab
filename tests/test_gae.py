"""GAE against a direct O(T^2) reference implementation of the definition."""

from __future__ import annotations

import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from rl_lab.agent.gae import compute_gae


def reference_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    term: np.ndarray,
    trunc: np.ndarray,
    last_values: np.ndarray,
    trunc_values: np.ndarray,
    gamma: float,
    lam: float,
) -> np.ndarray:
    """A_t = sum_{l>=0} (gamma*lam)^l delta_{t+l}, stopping at episode boundaries."""
    T, N = rewards.shape
    adv = np.zeros((T, N))
    for n in range(N):
        deltas = np.zeros(T)
        for t in range(T):
            if term[t, n]:
                nxt = 0.0
            elif trunc[t, n]:
                nxt = trunc_values[t, n]
            else:
                nxt = last_values[n] if t == T - 1 else values[t + 1, n]
            deltas[t] = rewards[t, n] + gamma * nxt - values[t, n]
        for t in range(T):
            total, coef = 0.0, 1.0
            for k in range(t, T):
                total += coef * deltas[k]
                if term[k, n] or trunc[k, n]:
                    break
                coef *= gamma * lam
            adv[t, n] = total
    return adv


@settings(max_examples=60, deadline=None)
@given(
    T=st.integers(1, 12),
    N=st.integers(1, 4),
    seed=st.integers(0, 10_000),
    gamma=st.floats(0.5, 1.0),
    lam=st.floats(0.0, 1.0),
)
def test_gae_matches_reference(T: int, N: int, seed: int, gamma: float, lam: float) -> None:
    rng = np.random.default_rng(seed)
    rewards = rng.normal(size=(T, N))
    values = rng.normal(size=(T, N))
    end = rng.random((T, N))
    term = end < 0.15
    trunc = (end >= 0.15) & (end < 0.3)
    last_values = rng.normal(size=N)
    trunc_values = np.where(trunc, rng.normal(size=(T, N)), 0.0)
    adv, ret = compute_gae(
        torch.tensor(rewards),
        torch.tensor(values),
        torch.tensor(term),
        torch.tensor(trunc),
        torch.tensor(last_values),
        torch.tensor(trunc_values),
        gamma,
        lam,
    )
    expected = reference_gae(rewards, values, term, trunc, last_values, trunc_values, gamma, lam)
    np.testing.assert_allclose(adv.numpy(), expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ret.numpy(), expected + values, rtol=1e-9, atol=1e-9)


def test_gae_lambda_one_gives_discounted_return_minus_value() -> None:
    rewards = torch.tensor([[1.0], [0.0], [2.0]], dtype=torch.float64)
    values = torch.tensor([[0.5], [0.4], [0.3]], dtype=torch.float64)
    zeros = torch.zeros(3, 1, dtype=torch.bool)
    adv, _ = compute_gae(
        rewards,
        values,
        zeros,
        zeros,
        torch.tensor([0.1], dtype=torch.float64),
        torch.zeros(3, 1, dtype=torch.float64),
        gamma=0.9,
        lam=1.0,
    )
    g0 = 1.0 + 0.9 * 0.0 + 0.81 * 2.0 + 0.729 * 0.1
    assert abs(float(adv[0, 0]) - (g0 - 0.5)) < 1e-12
