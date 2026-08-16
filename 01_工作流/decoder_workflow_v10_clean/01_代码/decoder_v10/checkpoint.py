"""V10 schema 6 严格 checkpoint；不接受任何旧身份或宽松加载。"""
from __future__ import annotations

from pathlib import Path
import random
from typing import Any
import numpy as np
import torch

from .contracts import CHECKPOINT_SCHEMA_VERSION, MODEL_IDENTITY, as_dict


def capture_random_state(loader_generator: torch.Generator | None = None) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader": loader_generator.get_state() if loader_generator is not None else None,
    }


def restore_random_state(state: dict[str, Any], loader_generator: torch.Generator | None = None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu().to(torch.uint8).contiguous())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all([item.cpu().to(torch.uint8).contiguous() for item in state["torch_cuda"]])
    if loader_generator is not None and state.get("loader") is not None:
        loader_generator.set_state(state["loader"].cpu().to(torch.uint8).contiguous())


def save_checkpoint(path, model, optimizer, scheduler, epoch: int, global_step: int,
                    best_rmse: float, loss_reference_sha256: str, loader_generator=None):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "contract": as_dict(),
        "model_identity": MODEL_IDENTITY,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "basis_anchor_sha256": model.basis_anchor_sha256,
        "basis_sampling_contract": model.basis_sampling_contract,
        "loss_reference_sha256": loss_reference_sha256,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_rmse": float(best_rmse),
        "random_state": capture_random_state(loader_generator),
    }
    torch.save(payload, destination)


def load_checkpoint(path, model, optimizer=None, scheduler=None, expected_loss_reference_sha256=None,
                    loader_generator=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("contract") != as_dict():
        raise RuntimeError("V10 checkpoint 中央合同不匹配，拒绝加载")
    if (payload.get("model_identity") != MODEL_IDENTITY
            or payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION):
        raise RuntimeError("拒绝旧模型身份或 schema 1-5")
    if payload.get("basis_anchor_sha256") != model.basis_anchor_sha256:
        raise RuntimeError("checkpoint 与当前训练锚点不一致")
    if payload.get("basis_sampling_contract") != model.basis_sampling_contract:
        raise RuntimeError("checkpoint 与当前锚点采样合同不一致")
    if expected_loss_reference_sha256 is not None and payload.get("loss_reference_sha256") != expected_loss_reference_sha256:
        raise RuntimeError("checkpoint 与当前冻结 loss reference 不一致")
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if loader_generator is not None:
        restore_random_state(payload["random_state"], loader_generator)
    return payload
