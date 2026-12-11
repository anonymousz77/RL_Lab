"""PPO losses and the minibatch update, with an optional teacher-distillation term."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def clipped_policy_loss(
    new_logp: torch.Tensor, old_logp: torch.Tensor, advantages: torch.Tensor, clip: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PPO clipped surrogate (to minimise). Returns (loss, approx_kl, clip_fraction)."""
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    loss = torch.max(unclipped, clipped).mean()
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_frac = ((ratio - 1.0).abs() > clip).float().mean()
    return loss, approx_kl, clip_frac


def value_loss(
    new_values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    clip: float,
    clip_vloss: bool = True,
) -> torch.Tensor:
    """0.5 * squared error, optionally with PPO-style value clipping."""
    unclipped = (new_values - returns).pow(2)
    if not clip_vloss:
        return 0.5 * unclipped.mean()
    clipped_values = old_values + torch.clamp(new_values - old_values, -clip, clip)
    clipped = (clipped_values - returns).pow(2)
    return 0.5 * torch.max(unclipped, clipped).mean()


def teacher_kl(
    logits: torch.Tensor, teacher_probs: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean over masked samples of KL(pi_T || pi_theta)."""
    log_student = F.log_softmax(logits, dim=-1)
    log_teacher = torch.log(teacher_probs.clamp_min(1e-12))
    kl = (teacher_probs * (log_teacher - log_student)).sum(-1)
    weight = mask.float()
    return (kl * weight).sum() / weight.sum().clamp_min(1.0)


@dataclass
class PPOHyper:
    clip: float
    epochs: int
    minibatches: int
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    norm_adv: bool = True
    clip_vloss: bool = True


@dataclass
class Batch:
    obs: torch.Tensor  # (B, W, H, 4) uint8
    actions: torch.Tensor  # (B,)
    logp: torch.Tensor
    values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    teacher_probs: torch.Tensor | None  # (B, A)
    teacher_mask: torch.Tensor | None  # (B,)


def ppo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Batch,
    hp: PPOHyper,
    distill_coef: float,
) -> dict[str, float]:
    """Run ``epochs`` passes of minibatch PPO. Returns mean loss statistics."""
    size = batch.obs.shape[0]
    mb = size // hp.minibatches
    sums: dict[str, float] = {
        "loss/policy": 0.0,
        "loss/value": 0.0,
        "loss/entropy": 0.0,
        "loss/distill_kl": 0.0,
        "ppo/approx_kl": 0.0,
        "ppo/clip_frac": 0.0,
    }
    count = 0
    use_teacher = distill_coef > 0.0 and batch.teacher_probs is not None
    for _ in range(hp.epochs):
        perm = torch.randperm(size)  # CPU generator: identical RNG stream on every device
        for start in range(0, mb * hp.minibatches, mb):
            idx = perm[start : start + mb].to(batch.obs.device)
            logits, values = model(batch.obs[idx])
            log_probs = F.log_softmax(logits, dim=-1)
            new_logp = log_probs.gather(1, batch.actions[idx].unsqueeze(1)).squeeze(1)
            entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
            adv = batch.advantages[idx]
            if hp.norm_adv:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg, approx_kl, clip_frac = clipped_policy_loss(new_logp, batch.logp[idx], adv, hp.clip)
            v_loss = value_loss(
                values, batch.values[idx], batch.returns[idx], hp.clip, hp.clip_vloss
            )
            loss = pg + hp.vf_coef * v_loss - hp.ent_coef * entropy
            kl = torch.zeros((), device=loss.device)
            if use_teacher:
                assert batch.teacher_probs is not None and batch.teacher_mask is not None
                kl = teacher_kl(logits, batch.teacher_probs[idx], batch.teacher_mask[idx])
                loss = loss + distill_coef * kl
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), hp.max_grad_norm)
            optimizer.step()
            sums["loss/policy"] += float(pg.detach())
            sums["loss/value"] += float(v_loss.detach())
            sums["loss/entropy"] += float(entropy.detach())
            sums["loss/distill_kl"] += float(kl.detach())
            sums["ppo/approx_kl"] += float(approx_kl.detach())
            sums["ppo/clip_frac"] += float(clip_frac.detach())
            count += 1
    return {k: v / max(count, 1) for k, v in sums.items()}
