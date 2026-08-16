"""十二模型共用的七项训练损失、评估指标和综合分数。

比较幅值、光谱形状、measurement 一致性、光谱/空间梯度、暗区和 K16 相位误差。
参考值对同一次实验中的所有模型相同，不能为某个模型单独重算。建议先阅读
``raw_components`` 理解训练目标，再阅读 ``rmse`` 和 ``ranking_score`` 理解评估。

prediction 与 target 均为 ``[B,121,H,W]``；measurement 为 ``[B,1,H,W]``。
指标不参与反向传播，训练损失的计算顺序不得随意调整。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .models.common_blocks import SystemMetadata, forward_operator


LOSS_NAMES = ("amplitude", "shape", "measurement", "spectral_gradient", "spatial_gradient", "dark", "phase")
LOSS_PROFILES = {
    # 历史 Loss B：七项全部参与，保留用于旧实验对照。
    "B": {
        "amplitude": 0.40,
        "shape": 0.20,
        "measurement": 0.15,
        "spectral_gradient": 0.10,
        "spatial_gradient": 0.05,
        "dark": 0.05,
        "phase": 0.05,
    },
    # V9 推荐 Loss C：暗区仍由全局幅值项覆盖，不再重复单列 dark。
    "C": {
        "amplitude": 0.40,
        "shape": 0.20,
        "measurement": 0.20,
        "spectral_gradient": 0.10,
        "spatial_gradient": 0.05,
        "dark": 0.00,
        "phase": 0.05,
    },
}


@dataclass(frozen=True)
class LossReferences:
    """保存七项损失的正数归一化参考值，使不同量纲可按同一权重组合。"""
    values: dict[str, float]
    latent_reference: float = 1.0

    def __post_init__(self) -> None:
        if set(self.values) != set(LOSS_NAMES) or any(value <= 0 for value in self.values.values()):
            raise ValueError("损失参考值必须覆盖七个正值组件")
        if self.latent_reference <= 0:
            raise ValueError("LADE 的独立潜空间参考值必须为正")


def charbonnier(error: Tensor, epsilon: float = 1e-3) -> Tensor:
    """零基线平滑绝对误差；严格零误差必须返回零。"""
    return (torch.sqrt(error.square() + epsilon * epsilon) - epsilon).mean()


def valid_spectral_mask(target: Tensor, threshold_normalized: float = 0.01) -> Tensor:
    """从 ``[B,121,H,W]`` 真值找出有足够信号的像素，返回 ``[B,H,W]``。"""
    return torch.sqrt(target.square().mean(dim=1)) >= threshold_normalized


def cosine_shape_loss(prediction: Tensor, target: Tensor, threshold_normalized: float = 0.01) -> Tensor:
    """比较有效像素的光谱方向而非绝对亮度，输入均为 ``[B,121,H,W]``。"""
    mask = valid_spectral_mask(target, threshold_normalized)
    dot = (prediction * target).sum(dim=1)
    # 先钳制平方和再开方，避免严格零光谱向量在 sqrt(0) 处产生无穷梯度。
    # 这不改变“比较光谱方向”的语义，只修复单分支消融暴露出的零向量反向问题。
    prediction_norm = prediction.square().sum(dim=1).clamp_min(1e-8).sqrt()
    target_norm = target.square().sum(dim=1).clamp_min(1e-8).sqrt()
    norms = prediction_norm * target_norm
    loss = 1.0 - dot / norms.clamp_min(1e-8)
    return loss[mask].mean() if mask.any() else prediction.sum() * 0.0


def spectral_gradient_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """约束相邻波段差分，抑制重建光谱沿波长方向出现不真实跳变。"""
    return charbonnier((prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1]))


def spatial_gradient_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """比较水平和垂直空间梯度，输入输出约定不变，返回一个标量损失。"""
    dx = (prediction[..., 1:] - prediction[..., :-1]) - (target[..., 1:] - target[..., :-1])
    dy = (prediction[..., 1:, :] - prediction[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])
    return 0.5 * (charbonnier(dx) + charbonnier(dy))


def dark_region_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """只计算每幅真值能量最低四分位像素的重建误差，关注暗区质量。"""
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
    """一次计算七项未归一化损失。

    重建和真值为 ``[B,121,H,W]``，measurement 为 ``[B,1,H,W]``；返回七个
    标量张量。修改这里会改变所有模型共同使用的训练目标。
    """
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
    """按参考值归一化七项组件，并按所选 profile 加权返回总损失和明细。"""
    if profile not in LOSS_PROFILES:
        raise ValueError(f"未知损失方案：{profile}，可用方案为 {tuple(LOSS_PROFILES)}")
    raw = raw_components(prediction, target, measurement, calibrated_response, metadata)
    normalized = {name: raw[name] / (references.values[name] + 1e-8) for name in LOSS_NAMES}
    total = sum(LOSS_PROFILES[profile][name] * normalized[name] for name in LOSS_NAMES)
    return total, {**raw, **{f"normalized_{key}": value for key, value in normalized.items()}}


def stabilized_mrae(prediction: Tensor, target: Tensor, epsilon: float = 1e-3) -> Tensor:
    """仅供诊断；normalized_core_loss 不调用本函数。"""
    return ((prediction - target).abs() / target.abs().clamp_min(epsilon)).mean()


# =============================================================================
# 3. 正式评估指标：这些函数不参与反向传播
# =============================================================================


def rmse(prediction: Tensor, target: Tensor) -> Tensor:
    """返回整批、全波段和全像素的均方根误差标量。"""
    return torch.sqrt((prediction - target).square().mean())


def psnr_db(prediction: Tensor, target: Tensor, data_range: float = 1.0) -> Tensor:
    """返回归一化高光谱立方体的峰值信噪比，单位为 dB。

    输入均为 ``[B,121,H,W]``。本项目的光谱强度按 ``X_ref=1`` 归一化，
    因此正式评估固定使用 ``data_range=1``，不能为每个场景单独改成自己的最大值。
    完全相同的输入用 ``1e-12`` 限制分母，返回有限的 120 dB，便于写入 JSON。
    """
    if data_range <= 0:
        raise ValueError("PSNR 的 data_range 必须严格大于零")
    error = (prediction.float() - target.float()).square().mean().clamp_min(1e-12)
    peak = torch.as_tensor(float(data_range), device=error.device, dtype=error.dtype)
    return 10.0 * torch.log10(peak.square() / error)


def mean_band_ssim(
    prediction: Tensor,
    target: Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> Tensor:
    """计算 121 个波段的平均结构相似度 SSIM。

    输入均为 ``[B,121,H,W]``。每个波段独立使用 11×11、标准差 1.5 的
    高斯窗口计算局部 SSIM，再对 batch、波段和空间位置取平均。固定
    ``data_range=1``，反射填充用于避免图像边缘被零填充人为压低。
    """
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("SSIM 输入必须是形状相同的 [B,C,H,W] 张量")
    if data_range <= 0 or sigma <= 0:
        raise ValueError("SSIM 的 data_range 和 sigma 必须严格大于零")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("SSIM 的 window_size 必须是不小于 3 的奇数")
    if min(prediction.shape[-2:]) <= window_size // 2:
        raise ValueError("SSIM 输入空间尺寸太小，无法使用当前高斯窗口")

    prediction_float = prediction.float()
    target_float = target.float()
    coordinates = torch.arange(
        window_size, device=prediction.device, dtype=prediction_float.dtype,
    ) - window_size // 2
    gaussian_1d = torch.exp(-(coordinates.square()) / (2.0 * sigma * sigma))
    gaussian_1d = gaussian_1d / gaussian_1d.sum()
    kernel_2d = gaussian_1d[:, None] * gaussian_1d[None, :]
    channels = prediction.shape[1]
    kernel = kernel_2d.expand(channels, 1, window_size, window_size).contiguous()
    padding = window_size // 2

    def local_mean(value: Tensor) -> Tensor:
        padded = F.pad(value, (padding, padding, padding, padding), mode="reflect")
        return F.conv2d(padded, kernel, groups=channels)

    prediction_mean = local_mean(prediction_float)
    target_mean = local_mean(target_float)
    prediction_variance = (local_mean(prediction_float.square()) - prediction_mean.square()).clamp_min(0.0)
    target_variance = (local_mean(target_float.square()) - target_mean.square()).clamp_min(0.0)
    covariance = local_mean(prediction_float * target_float) - prediction_mean * target_mean
    c1 = (0.01 * float(data_range)) ** 2
    c2 = (0.03 * float(data_range)) ** 2
    numerator = (2.0 * prediction_mean * target_mean + c1) * (2.0 * covariance + c2)
    denominator = (
        prediction_mean.square() + target_mean.square() + c1
    ) * (prediction_variance + target_variance + c2)
    return (numerator / denominator.clamp_min(1e-12)).mean()


def sam_degrees(prediction: Tensor, target: Tensor) -> tuple[Tensor, float]:
    """返回有效像素的平均光谱角度（度）及有效像素覆盖率。"""
    mask = valid_spectral_mask(target)
    dot = (prediction * target).sum(dim=1)
    denominator = prediction.square().sum(dim=1).sqrt() * target.square().sum(dim=1).sqrt()
    cosine = (dot / denominator.clamp_min(1e-8)).clamp(-1.0, 1.0)
    angle = torch.acos(cosine) * (180.0 / math.pi)
    value = angle[mask].mean() if mask.any() else torch.full((), float("nan"), device=target.device)
    return value, float(mask.float().mean())


def quartile_rmse(prediction: Tensor, target: Tensor, kind: str) -> Tensor:
    """计算暗区或最差误差四分位 RMSE，用于发现平均值掩盖的局部失败。"""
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
    """返回光谱梯度 RMSE 与空间梯度 RMSE，二者都只用于评估。"""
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
    """测量误差在 K16 的 4x4 周期频率上的绝对能量和能量占比。"""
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
    """把四项指标相对物理初值归一化后组成综合分数 ``J``；数值越小越好。"""
    if set(values) != set(RANKING_WEIGHTS) or set(physical_initial_references) != set(RANKING_WEIGHTS):
        raise ValueError("J 必须恰好包含四个预注册指标")
    return sum(
        RANKING_WEIGHTS[name] * values[name] / max(physical_initial_references[name], 1e-12)
        for name in RANKING_WEIGHTS
    )

