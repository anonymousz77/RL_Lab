from __future__ import annotations

import math

import torch

from rl_lab.agent.ppo import clipped_policy_loss, teacher_kl, value_loss


def test_clipped_policy_loss_hand_computed() -> None:
    old = torch.log(torch.tensor([0.5, 0.5, 0.5]))
    new = torch.log(torch.tensor([0.8, 0.3, 0.5]))  # ratios 1.6, 0.6, 1.0
    adv = torch.tensor([1.0, -2.0, 3.0])
    loss, _, clip_frac = clipped_policy_loss(new, old, adv, clip=0.2)
    # per-sample max(-A r, -A clip(r)): [-1.2, 1.6, -3.0] -> mean = -0.8667
    assert math.isclose(float(loss), (-1.2 + 1.6 - 3.0) / 3, rel_tol=1e-6)
    assert math.isclose(float(clip_frac), 2 / 3, rel_tol=1e-6)


def test_policy_gradient_sign_increases_prob_of_positive_advantage() -> None:
    logits = torch.zeros(1, 3, requires_grad=True)
    logp = torch.log_softmax(logits, -1)[0, 1].unsqueeze(0)
    loss, _, _ = clipped_policy_loss(logp, logp.detach(), torch.tensor([1.0]), clip=0.2)
    loss.backward()
    assert logits.grad is not None
    assert float(logits.grad[0, 1]) < 0  # descending the loss raises logit 1


def test_value_loss_clipping() -> None:
    old = torch.tensor([0.0])
    ret = torch.tensor([1.0])
    new = torch.tensor([0.9])
    # unclipped (0.9-1)^2=0.01 ; clipped value 0.2 -> 0.64 ; max -> 0.64 ; *0.5
    assert math.isclose(float(value_loss(new, old, ret, 0.2, True)), 0.32, rel_tol=1e-6)
    assert math.isclose(float(value_loss(new, old, ret, 0.2, False)), 0.005, rel_tol=1e-5)


def test_teacher_kl_zero_when_equal_and_respects_mask() -> None:
    probs = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    logits = probs.log()
    assert float(teacher_kl(logits, probs, torch.tensor([True, True]))) < 1e-7
    other = torch.zeros(2, 3)
    full = float(teacher_kl(other, probs, torch.tensor([True, True])))
    first = float(teacher_kl(other, probs, torch.tensor([True, False])))
    assert full > 0 and first > 0
    expected_first = float((probs[0] * (probs[0].log() - math.log(1 / 3))).sum())
    assert math.isclose(first, expected_first, rel_tol=1e-6)
