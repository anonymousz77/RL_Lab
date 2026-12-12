"""Deterministic seeding for numpy, torch, Python and environments."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def env_seeds(seed: int, count: int) -> list[int]:
    """Independent per-environment layout seeds derived from the run seed."""
    children = np.random.SeedSequence(seed).spawn(count)
    return [int(c.generate_state(1)[0]) for c in children]
