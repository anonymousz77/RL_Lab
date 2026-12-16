"""Export a trained policy to ONNX and check it against PyTorch with onnxruntime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from rl_lab.agent.model import ActorCritic
from rl_lab.train.checkpoint import load_policy

OPSET = 17


def load_actor_critic(policy_path: Path) -> tuple[ActorCritic, dict[str, Any]]:
    state = load_policy(policy_path)
    meta = state["meta"]
    model = ActorCritic(
        tuple(meta["obs_shape"]), meta["n_actions"], meta["channels"], meta["hidden"], meta["pool"]
    )
    model.load_state_dict(state["model"])
    model.eval()
    return model, meta


class _OnnxPolicy(nn.Module):
    """float32 observation codes (B, W, H, 4) -> action logits.

    The value head is not needed to act, so it is left out of the graph (about half the
    weights), which keeps the files the site downloads small.
    """

    def __init__(self, model: ActorCritic) -> None:
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(obs)
        return logits  # type: ignore[no-any-return]


def export_onnx(
    policy_path: Path, out: Path, check_obs: npt.NDArray[np.uint8] | None = None
) -> dict[str, Any]:
    """Write ``out`` and return parity statistics on ``check_obs`` (max |logit diff|)."""
    import onnxruntime as ort

    model, meta = load_actor_critic(policy_path)
    wrapper = _OnnxPolicy(model)
    width, height, depth = meta["obs_shape"]
    dummy = torch.zeros(1, width, height, depth, dtype=torch.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out),
        input_names=["obs"],
        output_names=["logits"],
        dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,
    )
    report: dict[str, Any] = {"onnx": out.name, "opset": OPSET, "obs_shape": meta["obs_shape"]}
    if check_obs is not None and len(check_obs):
        session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        x = check_obs.astype(np.float32)
        ort_logits = session.run(["logits"], {"obs": x})[0]
        with torch.no_grad():
            torch_logits = model(torch.as_tensor(x))[0].numpy()
        diff = float(np.max(np.abs(ort_logits - torch_logits)))
        agree = float(np.mean(ort_logits.argmax(-1) == torch_logits.argmax(-1)))
        report.update({"checked": len(x), "max_abs_logit_diff": diff, "argmax_agreement": agree})
        if diff > 1e-4:
            raise AssertionError(f"ONNX parity failed: max |logit diff| = {diff:.2e}")
    return report
