"""Forward+backward cost of the policy network on CPU (1 thread) and CUDA, per grid size.

Usage: python bench/model_throughput.py [--sizes 8 10 14] [--batch 512] [--repeats 10]
Prints one JSON line per (device, size). Used for ADR-0005 / ADR-0010.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from rl_lab.agent.model import ActorCritic
from rl_lab.hostperf import disable_power_throttling


def bench(device: str, size: int, batch: int, repeats: int, pool: bool) -> dict[str, object]:
    model = ActorCritic((size, size, 4), 7, pool=pool).to(device)
    x = torch.randint(0, 5, (batch, size, size, 4), dtype=torch.uint8, device=device)
    x16 = x[:16]

    def step() -> None:
        logits, value = model(x)
        (logits.sum() + value.sum()).backward()

    for _ in range(3):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(repeats):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    fb = (time.perf_counter() - t) / repeats
    with torch.no_grad():
        for _ in range(10):
            model(x16)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(100):
            model(x16)
        if device == "cuda":
            torch.cuda.synchronize()
    fwd16 = (time.perf_counter() - t) / 100
    return {
        "device": device,
        "grid": size,
        "pool": pool,
        "batch": batch,
        "fwd_bwd_ms": round(fb * 1e3, 2),
        "fwd16_ms": round(fwd16 * 1e3, 3),
        "params": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__,
        "cpu": platform.processor(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 14])
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--no-pool", action="store_true")
    args = ap.parse_args()
    disable_power_throttling()
    torch.set_num_threads(1)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        for size in args.sizes:
            print(json.dumps(bench(device, size, args.batch, args.repeats, not args.no_pool)))


if __name__ == "__main__":
    main()
