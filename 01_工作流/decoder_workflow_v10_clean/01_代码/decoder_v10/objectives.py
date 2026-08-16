"""V10 六项损失：先按冻结训练参考归一化，再按固定权重组合。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .contracts import LOSS_WEIGHTS, MODEL_IDENTITY, WAVELENGTHS
from .physics import SystemMetadata, forward_operator, physical_initial


def charbonnier(value: Tensor, epsilon: float = 1e-3) -> Tensor:
    # 减去 epsilon，让零误差的 loss 真正为零，而不是保留常数地板。
    return (torch.sqrt(value.square() + epsilon * epsilon) - epsilon).mean()


def valid_spatial_mask(raw_phi: Tensor) -> Tensor:
    return raw_phi.abs().sum(dim=1) > 0


def pixelwise_spectral_shape(prediction: Tensor, target: Tensor, raw_phi: Tensor) -> Tensor:
    cosine = F.cosine_similarity(prediction, target, dim=1, eps=1e-8).clamp(-1.0, 1.0)
    mask = valid_spatial_mask(raw_phi)
    if not bool(mask.any()):
        raise ValueError("没有有效光谱像素，无法计算 shape loss")
    return (1.0 - cosine[mask]).mean()


def basis_projection_loss(target: Tensor, basis_states: list[Tensor]) -> Tensor:
    losses = []
    for basis in basis_states:
        coefficients = torch.einsum("blk,blhw->bkhw", basis, target)
        reconstruction = torch.einsum("blk,bkhw->blhw", basis, coefficients)
        losses.append(charbonnier(target - reconstruction))
    return torch.stack(losses).mean()


def orthogonal_residual_loss(output, target: Tensor) -> Tensor:
    """逐阶段监督当前基正交补空间中的重建误差。"""
    losses = []
    for prediction, basis in zip(output.stage_outputs, output.basis_states, strict=True):
        error = prediction - target
        coefficients = torch.einsum("blk,blhw->bkhw", basis, error)
        basis_error = torch.einsum("blk,bkhw->blhw", basis, coefficients)
        losses.append(charbonnier(error - basis_error))
    if len(losses) != 5:
        raise RuntimeError("V10 v2 residual loss 必须覆盖五个阶段")
    return torch.stack(losses).mean()


def full_phase_loss(prediction: Tensor, target: Tensor, metadata: SystemMetadata) -> Tensor:
    residual = prediction - target
    batch, bands, _, _ = residual.shape
    phase_means = []
    for phase in range(16):
        mask = metadata.filter_index_map == phase
        values = []
        for sample in range(batch):
            values.append(residual[sample, :, mask[sample]].mean(dim=-1))
        phase_means.append(torch.stack(values, dim=0))
    phases = torch.stack(phase_means, dim=-1)  # [B,121,16]
    centered = phases - phases.mean(dim=-1, keepdim=True)
    if centered.shape != (batch, bands, 16):
        raise RuntimeError("4x4 phase loss 内部尺寸错误")
    return centered.abs().mean()


@dataclass(frozen=True)
class LossReferences:
    cube: float
    shape: float
    measurement: float
    residual: float
    basis: float
    phase: float
    sha256: str = ""

    @classmethod
    def load(cls, path) -> "LossReferences":
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        if payload.get("model_identity") != MODEL_IDENTITY:
            raise RuntimeError("拒绝旧模型身份的 loss reference；V10 v2 必须使用自己的六项参考")
        values = payload["loss_references"]
        for name in LOSS_WEIGHTS:
            if float(values[name]) <= 0:
                raise ValueError(f"loss reference 必须严格为正：{name}")
        return cls(**{name: float(values[name]) for name in LOSS_WEIGHTS},
                   sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def loss_components(output, target: Tensor, measurement: Tensor, raw_phi: Tensor,
                    metadata: SystemMetadata) -> dict[str, Tensor]:
    prediction = output.cube
    return {
        "cube": charbonnier(prediction - target),
        "shape": pixelwise_spectral_shape(prediction, target, raw_phi),
        "measurement": charbonnier(forward_operator(prediction, raw_phi, metadata) - measurement),
        "residual": orthogonal_residual_loss(output, target),
        "basis": basis_projection_loss(target, output.basis_states),
        "phase": full_phase_loss(prediction, target, metadata),
    }


def v10_loss(output, target: Tensor, measurement: Tensor, raw_phi: Tensor,
             metadata: SystemMetadata, references: LossReferences):
    raw = loss_components(output, target, measurement, raw_phi, metadata)
    normalized = {name: value / getattr(references, name) for name, value in raw.items()}
    total = sum(LOSS_WEIGHTS[name] * normalized[name] for name in LOSS_WEIGHTS)
    detached = {f"raw_{name}": value.detach() for name, value in raw.items()}
    detached.update({name: value.detach() for name, value in normalized.items()})
    return total, detached


def freeze_loss_references(scene_paths, release, anchor: Tensor, output_path) -> dict:
    """用 162 个训练场景中心 patch 的物理初值冻结六项参考单位。"""
    from .data import make_release_metadata

    values = {name: [] for name in LOSS_WEIGHTS}
    raw_phi = torch.from_numpy(np.asarray(release.response, dtype=np.float32).copy())[None]
    metadata = make_release_metadata(release, 1)
    basis = anchor[None].float()
    for scene_path in scene_paths:
        cube = np.load(scene_path, mmap_mode="r")
        top, left = (cube.shape[0] - 256) // 2, (cube.shape[1] - 256) // 2
        target = torch.from_numpy(
            np.asarray(cube[top:top + 256, left:left + 256], dtype=np.float32)
            .transpose(2, 0, 1).copy() / metadata.x_reference)[None]
        measurement = forward_operator(target, raw_phi, metadata)
        initial = physical_initial(measurement, raw_phi, metadata)
        coefficients = torch.einsum("blk,blhw->bkhw", basis, target)
        reconstruction = torch.einsum("blk,bkhw->blhw", basis, coefficients)
        initial_error = initial - target
        initial_error_coefficients = torch.einsum("blk,blhw->bkhw", basis, initial_error)
        initial_basis_error = torch.einsum("blk,bkhw->blhw", basis, initial_error_coefficients)
        components = {
            "cube": charbonnier(initial - target),
            "shape": pixelwise_spectral_shape(initial, target, raw_phi),
            # 物理初值严格满足无噪声测量，残差不能充当尺度；这里冻结测量信号本身的量级。
            "measurement": charbonnier(measurement),
            "residual": charbonnier(initial_error - initial_basis_error),
            "basis": charbonnier(target - reconstruction),
            "phase": full_phase_loss(initial, target, metadata),
        }
        for name, value in components.items():
            values[name].append(float(value))
    references = {name: max(sum(items) / len(items), 1e-8) for name, items in values.items()}
    report = {"model_identity": MODEL_IDENTITY, "source": "162_train_center_patches_physical_initial",
              "validation_or_test_used": False, "scene_count": len(scene_paths),
              "measurement_reference_kind": "training_measurement_signal_charbonnier_scale",
              "residual_reference_kind": "training_physical_initial_error_in_anchor_orthogonal_complement",
              "loss_references": references, "wavelengths": WAVELENGTHS}
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
