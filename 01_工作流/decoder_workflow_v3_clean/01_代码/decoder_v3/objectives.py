"""十二模型共用的七项训练损失、正式指标和冻结综合分数。

比较幅值、光谱形状、measurement 一致性、光谱/空间梯度、暗区和 K16 相位误差。
冻结参考值对所有模型相同，不能为某个模型单独重算。建议先阅读
``raw_components`` 理解训练目标，再阅读 ``rmse`` 和 ``ranking_score`` 理解评估。

prediction 与 target 均为 ``[B,121,H,W]``；measurement 为 ``[B,1,H,W]``。
指标不参与反向传播，训练损失的计算顺序不得随意调整。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .protocol import SystemMetadata, forward_operator


LOSS_NAMES = ("amplitude", "shape", "measurement", "spectral_gradient", "spatial_gradient", "dark", "phase")
LOSS_PROFILES = {
    "B": (0.40, 0.20, 0.15, 0.10, 0.05, 0.05, 0.05),
}


@dataclass(frozen=True)
class LossReferences:
    values: dict[str, float]
    bank_hash: str
    latent_reference: float = 1.0

    def __post_init__(self) -> None:
        if set(self.values) != set(LOSS_NAMES) or any(value <= 0 for value in self.values.values()):
            raise ValueError("损失参考值必须覆盖七个正值组件")
        if self.latent_reference <= 0:
            raise ValueError("LADE 的独立潜空间参考值必须为正")


def charbonnier(error: Tensor, epsilon: float = 1e-3) -> Tensor:
    return torch.sqrt(error.square() + epsilon * epsilon).mean()


def valid_spectral_mask(target: Tensor, threshold_normalized: float = 0.01) -> Tensor:
    return torch.sqrt(target.square().mean(dim=1)) >= threshold_normalized


def cosine_shape_loss(prediction: Tensor, target: Tensor, threshold_normalized: float = 0.01) -> Tensor:
    mask = valid_spectral_mask(target, threshold_normalized)
    dot = (prediction * target).sum(dim=1)
    norms = prediction.square().sum(dim=1).sqrt() * target.square().sum(dim=1).sqrt()
    loss = 1.0 - dot / norms.clamp_min(1e-8)
    return loss[mask].mean() if mask.any() else prediction.sum() * 0.0


def spectral_gradient_loss(prediction: Tensor, target: Tensor) -> Tensor:
    return charbonnier((prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1]))


def spatial_gradient_loss(prediction: Tensor, target: Tensor) -> Tensor:
    dx = (prediction[..., 1:] - prediction[..., :-1]) - (target[..., 1:] - target[..., :-1])
    dy = (prediction[..., 1:, :] - prediction[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])
    return 0.5 * (charbonnier(dx) + charbonnier(dy))


def dark_region_loss(prediction: Tensor, target: Tensor) -> Tensor:
    luminance = target.square().mean(dim=1).sqrt()
    threshold = torch.quantile(luminance.detach().flatten(1), 0.25, dim=1)
    mask = luminance <= threshold[:, None, None]
    expanded = mask[:, None].expand_as(target)
    return charbonnier((prediction - target)[expanded])


def per_band_phase_loss(prediction: Tensor, target: Tensor, period: int = 4) -> Tensor:
    """每波段先比较 16 相位，再取绝对值，禁止波段之间正负抵消。"""
    error = prediction - target
    phase_means = torch.stack([
        error[:, :, row::period, column::period].mean(dim=(-2, -1))
        for row in range(period) for column in range(period)
    ], dim=2)
    centered = phase_means - phase_means.mean(dim=2, keepdim=True)
    return centered.abs().mean()


def raw_components(
    prediction: Tensor, target: Tensor, measurement: Tensor, calibrated_response: Tensor,
    metadata: SystemMetadata,
) -> dict[str, Tensor]:
    return {
        "amplitude": charbonnier(prediction - target),
        "shape": cosine_shape_loss(prediction, target),
        "measurement": charbonnier(forward_operator(prediction, calibrated_response, metadata) - measurement),
        "spectral_gradient": spectral_gradient_loss(prediction, target),
        "spatial_gradient": spatial_gradient_loss(prediction, target),
        "dark": dark_region_loss(prediction, target),
        "phase": per_band_phase_loss(prediction, target, metadata.detector_period),
    }


def normalized_core_loss(
    prediction: Tensor, target: Tensor, measurement: Tensor, calibrated_response: Tensor,
    metadata: SystemMetadata, references: LossReferences, profile: str,
) -> tuple[Tensor, dict[str, Tensor]]:
    if profile != "B":
        raise ValueError("损失方案只能是 A、B 或 C")
    raw = raw_components(prediction, target, measurement, calibrated_response, metadata)
    normalized = {name: raw[name] / (references.values[name] + 1e-8) for name in LOSS_NAMES}
    total = sum(weight * normalized[name] for name, weight in zip(LOSS_NAMES, LOSS_PROFILES[profile]))
    return total, {**raw, **{f"normalized_{key}": value for key, value in normalized.items()}}


def freeze_loss_references(samples: list[dict[str, Tensor]], bank_hash: str) -> LossReferences:
    values: dict[str, float] = {}
    for name in LOSS_NAMES:
        stacked = torch.stack([row[name].detach().float() for row in samples])
        q50 = float(torch.quantile(stacked, 0.50))
        q90 = float(torch.quantile(stacked, 0.90))
        values[name] = max(q50, 0.1 * q90, 1e-8)
    return LossReferences(values, bank_hash)


def stabilized_mrae(prediction: Tensor, target: Tensor, epsilon: float = 1e-3) -> Tensor:
    """仅供诊断；normalized_core_loss 不调用本函数。"""
    return ((prediction - target).abs() / target.abs().clamp_min(epsilon)).mean()


# =============================================================================
# 3. 正式评估指标：这些函数不参与反向传播
# =============================================================================


def rmse(prediction: Tensor, target: Tensor) -> Tensor:
    return torch.sqrt((prediction - target).square().mean())


def sam_degrees(prediction: Tensor, target: Tensor) -> tuple[Tensor, float]:
    mask = valid_spectral_mask(target)
    dot = (prediction * target).sum(dim=1)
    denominator = prediction.square().sum(dim=1).sqrt() * target.square().sum(dim=1).sqrt()
    cosine = (dot / denominator.clamp_min(1e-8)).clamp(-1.0, 1.0)
    angle = torch.acos(cosine) * (180.0 / math.pi)
    value = angle[mask].mean() if mask.any() else torch.full((), float("nan"), device=target.device)
    return value, float(mask.float().mean())


def quartile_rmse(prediction: Tensor, target: Tensor, kind: str) -> Tensor:
    pixel_energy = target.square().mean(dim=1).sqrt()
    if kind == "dark":
        threshold = torch.quantile(pixel_energy.flatten(1), 0.25, dim=1)
        mask = pixel_energy <= threshold[:, None, None]
    elif kind == "highest_error":
        pixel_error = (prediction - target).square().mean(dim=1).sqrt()
        threshold = torch.quantile(pixel_error.flatten(1), 0.75, dim=1)
        mask = pixel_error >= threshold[:, None, None]
    else:
        raise ValueError("kind 只能是 dark 或 highest_error")
    return torch.sqrt((prediction - target).square()[mask[:, None].expand_as(target)].mean())


def gradient_rmse(prediction: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    spectral = ((prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1])).square().mean().sqrt()
    horizontal = ((prediction[..., 1:] - prediction[..., :-1]) - (target[..., 1:] - target[..., :-1])).square().mean()
    vertical = ((prediction[..., 1:, :] - prediction[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])).square().mean()
    return spectral, torch.sqrt(0.5 * (horizontal + vertical))


def _period_mask(height: int, width: int, period: int, device: torch.device) -> Tensor:
    vertical_frequency = torch.fft.fftfreq(height, device=device)[:, None]
    horizontal_frequency = torch.fft.fftfreq(width, device=device)[None, :]
    vertical_tolerance, horizontal_tolerance = 0.55 / height, 0.55 / width
    mask = torch.zeros((height, width), dtype=torch.bool, device=device)
    for row_order in range(period):
        for column_order in range(period):
            if row_order == 0 and column_order == 0:
                continue
            vertical_center = min(row_order / period, 1.0 - row_order / period)
            horizontal_center = min(column_order / period, 1.0 - column_order / period)
            mask |= (
                (vertical_frequency.abs() - vertical_center).abs() <= vertical_tolerance
            ) & (
                (horizontal_frequency.abs() - horizontal_center).abs() <= horizontal_tolerance
            )
    return mask


def period_energy(prediction: Tensor, target: Tensor, period: int = 4) -> tuple[Tensor, Tensor]:
    # 每个波段先转到频域并取能量，避免不同波段的正负误差在 FFT 前抵消。
    error = prediction - target
    energy = torch.fft.fft2(error, norm="ortho").abs().square()
    mask = _period_mask(energy.shape[-2], energy.shape[-1], period, energy.device)
    selected = energy[..., mask].sum(dim=-1)
    absolute = selected.mean()
    ratio = (selected / energy.flatten(2).sum(dim=2).clamp_min(1e-12)).mean()
    return absolute, ratio


RANKING_WEIGHTS = {"rmse": 0.50, "sam": 0.20, "rmse_dark": 0.15, "period_abs": 0.15}


def ranking_score(values: dict[str, float], physical_initial_references: dict[str, float]) -> float:
    if set(values) != set(RANKING_WEIGHTS) or set(physical_initial_references) != set(RANKING_WEIGHTS):
        raise ValueError("J 必须恰好包含四个预注册指标")
    return sum(
        RANKING_WEIGHTS[name] * values[name] / max(physical_initial_references[name], 1e-12)
        for name in RANKING_WEIGHTS
    )
