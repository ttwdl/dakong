"""V6 Clean 独立使用的物理算子和基础网络块。

本文件只保留 V6 真正调用的组件。它不导入 V5、MAUN 或 MAUN-X，物理更新
公式与 V5 冻结实现保持一致：X = Z + A^T(Y-AZ)/(alpha+AA^T)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


BANDS = 121


@dataclass(frozen=True)
class ImagingConfig:
    """K16、4×4 周期、121 波段的固定物理设置。"""

    bands: int = BANDS
    wavelength_start_nm: float = 400.0
    wavelength_step_nm: float = 5.0
    filter_count: int = 16
    filter_period: int = 4
    filter_side_pixels: int = 1
    detector_period: int = 4
    response_reference: float = 1.0
    x_reference: float = 1.0
    y_reference: float = 1.0
    response_units: str = "transmittance"
    response_bounds: tuple[float, float] = (0.0, 1.0)
    read_noise_electrons: float = 5.0
    noise_levels: tuple[int | None, ...] = (None, 40_000, 10_000)

    def __post_init__(self) -> None:
        if (self.filter_count, self.filter_period, self.filter_side_pixels, self.detector_period) != (16, 4, 1, 4):
            raise ValueError("V6 只支持 K16、4×4 周期和一片对应一个探测器像素")
        if self.bands != BANDS or self.wavelength_step_nm != 5.0:
            raise ValueError("V6 固定使用 400–1000 nm、5 nm 间隔、121 波段")
        if min(self.response_reference, self.x_reference, self.y_reference) <= 0:
            raise ValueError("物理归一化参考值必须严格大于零")
        if self.read_noise_electrons < 0:
            raise ValueError("读出噪声不能为负")

    @property
    def wavelengths_nm(self) -> tuple[float, ...]:
        return tuple(self.wavelength_start_nm + i * self.wavelength_step_nm for i in range(self.bands))


def make_filter_index_map(
    batch_size: int,
    height: int,
    width: int,
    phase_origin_rc: Tensor | tuple[int, int] = (0, 0),
    device: torch.device | str | None = None,
) -> Tensor:
    """生成形状为 [B,H,W] 的4×4物理相位编号。"""

    if isinstance(phase_origin_rc, tuple):
        origin = torch.tensor(phase_origin_rc, device=device, dtype=torch.long).repeat(batch_size, 1)
    else:
        origin = phase_origin_rc.to(device=device, dtype=torch.long)
        if origin.shape != (batch_size, 2):
            raise ValueError("phase_origin_rc 必须为 [B,2]")
    rows = torch.arange(height, device=device)[None, :, None]
    columns = torch.arange(width, device=device)[None, None, :]
    return ((rows + origin[:, 0, None, None]) % 4) * 4 + ((columns + origin[:, 1, None, None]) % 4)


@dataclass(frozen=True)
class SystemMetadata:
    """随 batch 传递的成像元数据。"""

    wavelengths_nm: tuple[float, ...]
    filter_period: int
    filter_side_pixels: int
    detector_period: int
    filter_index_map: Tensor
    phase_origin_rc: Tensor
    calibration_uncertainty_map: Tensor | None
    uncertainty_source: str
    response_units: str
    response_bounds: tuple[float, float]
    response_source: str
    response_reference: float
    x_reference: float
    y_reference: float

    @classmethod
    def from_config(
        cls,
        config: ImagingConfig,
        response_source: str,
        uncertainty_map: Tensor | None = None,
        *,
        filter_index_map: Tensor | None = None,
        phase_origin_rc: Tensor | tuple[int, int] = (0, 0),
        spatial_shape: tuple[int, int] | None = None,
        batch_size: int | None = None,
        device: torch.device | str | None = None,
        uncertainty_source: str = "none",
    ) -> "SystemMetadata":
        if filter_index_map is None:
            if uncertainty_map is not None:
                inferred_batch, _, height, width = uncertainty_map.shape
                batch_size = inferred_batch
                spatial_shape = (height, width)
                device = uncertainty_map.device
            elif spatial_shape is None or batch_size is None:
                raise ValueError("必须提供 filter_index_map，或提供 batch_size 和 spatial_shape")
            assert spatial_shape is not None and batch_size is not None
            height, width = spatial_shape
            if isinstance(phase_origin_rc, tuple):
                origin = torch.tensor(phase_origin_rc, device=device, dtype=torch.long).repeat(batch_size, 1)
            else:
                origin = phase_origin_rc.to(device=device, dtype=torch.long)
            index_map = make_filter_index_map(batch_size, height, width, origin, device=device)
        else:
            if filter_index_map.ndim != 3:
                raise ValueError("filter_index_map 必须为 [B,H,W]")
            inferred_batch = filter_index_map.shape[0]
            if isinstance(phase_origin_rc, tuple):
                origin = torch.tensor(
                    phase_origin_rc, device=filter_index_map.device, dtype=torch.long
                ).repeat(inferred_batch, 1)
            else:
                origin = phase_origin_rc.to(device=filter_index_map.device, dtype=torch.long)
            index_map = filter_index_map.long()
        if uncertainty_map is None and uncertainty_source != "none":
            raise ValueError("没有不确定度张量时 uncertainty_source 必须为 none")
        if uncertainty_map is not None and uncertainty_source == "none":
            raise ValueError("提供不确定度张量时必须声明其来源")
        return cls(
            wavelengths_nm=config.wavelengths_nm,
            filter_period=4,
            filter_side_pixels=1,
            detector_period=4,
            filter_index_map=index_map,
            phase_origin_rc=origin,
            calibration_uncertainty_map=uncertainty_map,
            uncertainty_source=uncertainty_source,
            response_units=config.response_units,
            response_bounds=config.response_bounds,
            response_source=response_source,
            response_reference=config.response_reference,
            x_reference=config.x_reference,
            y_reference=config.y_reference,
        )


@dataclass
class ReconstructionOutput:
    """统一重建输出；cube 为最终重建，stage_outputs 保存各阶段结果。"""

    cube: Tensor
    stage_outputs: list[Tensor] = field(default_factory=list)
    corrected_response: Tensor | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _operator_scale(metadata: SystemMetadata) -> float:
    step = metadata.wavelengths_nm[1] - metadata.wavelengths_nm[0]
    return metadata.x_reference * metadata.response_reference * step / metadata.y_reference


def forward_operator(cube: Tensor, response: Tensor, metadata: SystemMetadata) -> Tensor:
    if cube.shape != response.shape or cube.shape[1] != BANDS:
        raise ValueError("cube 与 calibrated_response 必须同为 [B,121,H,W]")
    return torch.sum(cube * response, dim=1, keepdim=True) * _operator_scale(metadata)


def adjoint_operator(residual: Tensor, response: Tensor, metadata: SystemMetadata) -> Tensor:
    if residual.ndim != 4 or residual.shape[1] != 1:
        raise ValueError("测量残差必须为 [B,1,H,W]")
    return residual * response * _operator_scale(metadata)


def normal_diagonal(response: Tensor, metadata: SystemMetadata) -> Tensor:
    scale = _operator_scale(metadata)
    return response.square().sum(dim=1, keepdim=True) * (scale * scale)


def hqs_data_update(
    prior_cube: Tensor,
    measurement: Tensor,
    response: Tensor,
    metadata: SystemMetadata,
    alpha: Tensor | float,
) -> Tensor:
    """执行 Z + A^T(Y-AZ)/(alpha+AA^T)，不包含动量。"""

    alpha_tensor = torch.as_tensor(alpha, dtype=prior_cube.dtype, device=prior_cube.device)
    while alpha_tensor.ndim < 4:
        alpha_tensor = alpha_tensor.unsqueeze(-1)
    if bool((alpha_tensor <= 0).any()):
        raise ValueError("HQS 的 alpha 必须严格大于零")
    residual = measurement - forward_operator(prior_cube, response, metadata)
    denominator = alpha_tensor + normal_diagonal(response, metadata)
    return prior_cube + adjoint_operator(residual / denominator, response, metadata)


def physical_initial(measurement: Tensor, response: Tensor, metadata: SystemMetadata) -> Tensor:
    """逐像素最小范数物理初值。"""

    scale = _operator_scale(metadata)
    denominator = response.square().sum(dim=1, keepdim=True).clamp_min(1e-12) * scale
    return measurement * response / denominator


def add_measurement_noise(
    measurement: Tensor,
    n_reference: int | None,
    generator: torch.Generator | None = None,
    read_noise_electrons: float = 5.0,
) -> Tensor:
    """在单通道测量上加入 Poisson 与零均值读出噪声。"""

    if n_reference is None:
        return measurement.clone()
    if n_reference <= 0:
        raise ValueError("N_ref 必须为正整数或 None")
    expected = measurement.clamp_min(0) * float(n_reference)
    poisson = torch.poisson(expected, generator=generator)
    signal_noise = (poisson - expected) / float(n_reference)
    read_noise = torch.randn(
        measurement.shape,
        device=measurement.device,
        dtype=measurement.dtype,
        generator=generator,
    )
    return measurement + signal_noise + read_noise * (
        float(read_noise_electrons) / float(n_reference)
    )


def check_inputs(measurement: Tensor, response: Tensor, metadata: SystemMetadata) -> None:
    if measurement.ndim != 4 or measurement.shape[1] != 1:
        raise ValueError("measurement 必须为 [B,1,H,W]")
    if response.ndim != 4 or response.shape[1] != BANDS:
        raise ValueError("calibrated_response 必须为 [B,121,H,W]")
    if response.shape[0] != measurement.shape[0] or response.shape[-2:] != measurement.shape[-2:]:
        raise ValueError("measurement 与 calibrated_response 的 batch 和空间尺寸必须一致")
    if measurement.shape[-2] % 16 or measurement.shape[-1] % 16:
        raise ValueError("V6 输入高宽必须能被16整除")
    if (metadata.filter_period, metadata.filter_side_pixels, metadata.detector_period) != (4, 1, 4):
        raise ValueError("模型只支持 K16 1px 物理设置")
    if metadata.filter_index_map.shape != (measurement.shape[0], *measurement.shape[-2:]):
        raise ValueError("metadata.filter_index_map 必须与 batch 和空间尺寸一致")


def group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class HSTFeedForward(nn.Module):
    """深度卷积门控前馈块，用于补充注意力后的局部非线性。"""

    def __init__(self, channels: int, expansion: int = 4):
        super().__init__()
        hidden = channels * expansion
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, feature: Tensor) -> Tensor:
        return self.net(feature)


class HyPaNet(nn.Module):
    """由测量和标定均值预测各阶段严格为正的 HQS alpha。"""

    def __init__(self, stages: int, dim: int = 64):
        super().__init__()
        self.stages = int(stages)
        self.net = nn.Sequential(
            nn.Conv2d(2, dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, stages, 1),
            nn.Softplus(),
        )

    def forward(self, measurement: Tensor, response: Tensor) -> Tensor:
        summary = torch.cat((measurement, response.mean(dim=1, keepdim=True)), dim=1)
        return self.net(summary).flatten(1) + 1e-6


class PixelUnshuffleDownsample(nn.Module):
    """保留四个子像素槽位的两倍降采样。"""

    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        if output_channels % 4:
            raise ValueError("输出通道必须能被4整除")
        self.input_channels = int(input_channels)
        self.position_channels = output_channels // 4
        self.rearrange = nn.PixelUnshuffle(2)
        self.position_project = nn.Conv2d(input_channels, self.position_channels, 1, bias=False)
        self.norm = group_norm(output_channels)
        self.refine = nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False)

    def forward(self, feature: Tensor) -> Tensor:
        if feature.shape[-2] % 2 or feature.shape[-1] % 2:
            raise ValueError("PixelUnshuffle 要求高宽都能被2整除")
        batch, _, height, width = feature.shape
        feature = self.rearrange(feature)
        feature = feature.reshape(batch, self.input_channels, 4, height // 2, width // 2)
        feature = feature.permute(0, 2, 1, 3, 4).reshape(batch * 4, self.input_channels, height // 2, width // 2)
        feature = self.position_project(feature)
        feature = feature.reshape(batch, 4, self.position_channels, height // 2, width // 2)
        feature = feature.reshape(batch, -1, height // 2, width // 2)
        return self.refine(F.gelu(self.norm(feature)))


def icnr_initialize_(weight: Tensor, scale: int = 2) -> None:
    """ICNR 初始化让 PixelShuffle 初始上采样不产生周期棋盘格。"""

    repeat = scale * scale
    if weight.shape[0] % repeat:
        raise ValueError("ICNR 要求输出通道数能被 scale² 整除")
    subkernel = torch.empty(
        weight.shape[0] // repeat,
        weight.shape[1],
        weight.shape[2],
        weight.shape[3],
        device=weight.device,
        dtype=weight.dtype,
    )
    nn.init.kaiming_normal_(subkernel)
    with torch.no_grad():
        weight.copy_(subkernel.repeat_interleave(repeat, dim=0))


class PixelShuffleUpsample(nn.Module):
    """预测四组子像素特征后恢复两倍空间分辨率。"""

    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.expand = nn.Conv2d(input_channels, output_channels * 4, 3, padding=1, bias=False)
        icnr_initialize_(self.expand.weight, scale=2)
        self.rearrange = nn.PixelShuffle(2)
        self.norm = group_norm(output_channels)
        self.refine = nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False)

    def forward(self, feature: Tensor) -> Tensor:
        return self.refine(F.gelu(self.norm(self.rearrange(self.expand(feature)))))


class SkipFusion(nn.Module):
    """融合上采样结果与同尺度编码器跳跃特征。"""

    def __init__(self, channels: int):
        super().__init__()
        self.project = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.norm = group_norm(channels)
        self.refine = nn.Conv2d(channels, channels, 3, padding=1, bias=False)

    def forward(self, upsampled: Tensor, skip: Tensor) -> Tensor:
        if upsampled.shape != skip.shape:
            raise ValueError("上采样结果必须与跳跃特征同形")
        feature = self.project(torch.cat((upsampled, skip), dim=1))
        return self.refine(F.gelu(self.norm(feature)))
