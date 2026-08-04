"""K16 固定芯片的前向/伴随算子、初值、噪声和物理元数据。

核心合同是 ``X[B,121,H,W] -> A_Phi -> Y[B,1,H,W]``，B 只表示 batch size。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class ProtocolConfig:
    bands: int = 121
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
        active = (self.filter_count, self.filter_period, self.filter_side_pixels, self.detector_period)
        if active != (16, 4, 1, 4):
            raise ValueError("V3 活动协议只允许 K16、4x4 周期、一片对应一个探测器像素")
        if self.bands != 121 or self.wavelength_step_nm != 5.0:
            raise ValueError("V3 冻结为 400-1000 nm、5 nm 间隔、121 波段")
        if min(self.response_reference, self.x_reference, self.y_reference) <= 0:
            raise ValueError("response_reference、X_ref 和 Y_ref 必须严格大于零")
        lower, upper = self.response_bounds
        if not lower < upper:
            raise ValueError("response_bounds 必须是严格递增的物理范围")
        if self.read_noise_electrons < 0:
            raise ValueError("读出噪声不能为负")

    @property
    def wavelengths_nm(self) -> tuple[float, ...]:
        return tuple(self.wavelength_start_nm + i * self.wavelength_step_nm for i in range(self.bands))

    @property
    def operator_scale(self) -> float:
        # w_lambda=5 nm 已包含在算子尺度中。
        return self.x_reference * self.response_reference * self.wavelength_step_nm / self.y_reference

    def fingerprint(self, resources: dict[str, str] | None = None) -> str:
        payload = {"protocol": asdict(self), "resources": dict(sorted((resources or {}).items()))}
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def make_filter_index_map(
    batch_size: int,
    height: int,
    width: int,
    phase_origin_rc: Tensor | tuple[int, int] = (0, 0),
    device: torch.device | str | None = None,
) -> Tensor:
    """生成每个像素所属的 4x4 物理滤片节点编号，形状为 [B,H,W]。"""
    if isinstance(phase_origin_rc, tuple):
        origin = torch.tensor(phase_origin_rc, device=device, dtype=torch.long).repeat(batch_size, 1)
    else:
        origin = phase_origin_rc.to(device=device, dtype=torch.long)
        if origin.shape != (batch_size, 2):
            raise ValueError("phase_origin_rc 必须为 [B,2]")
    rows = torch.arange(height, device=device)[None, :, None]
    columns = torch.arange(width, device=device)[None, None, :]
    row_phase = (rows + origin[:, 0, None, None]) % 4
    column_phase = (columns + origin[:, 1, None, None]) % 4
    return row_phase * 4 + column_phase


@dataclass(frozen=True)
class SystemMetadata:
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
    protocol_hash: str
    release_hash: str

    @classmethod
    def from_config(
        cls,
        config: ProtocolConfig,
        response_source: str,
        uncertainty_map: Tensor | None = None,
        resources: dict[str, str] | None = None,
        *,
        filter_index_map: Tensor | None = None,
        phase_origin_rc: Tensor | tuple[int, int] = (0, 0),
        spatial_shape: tuple[int, int] | None = None,
        batch_size: int | None = None,
        uncertainty_source: str = "none",
        release_hash: str = "UNRELEASED_LOCAL_AUDIT",
        response_units: str | None = None,
        response_bounds: tuple[float, float] | None = None,
    ) -> "SystemMetadata":
        if filter_index_map is None:
            if uncertainty_map is not None:
                inferred_batch, _, height, width = uncertainty_map.shape
                batch_size = inferred_batch
                spatial_shape = (height, width)
                device = uncertainty_map.device
            elif spatial_shape is not None and batch_size is not None:
                device = None
            else:
                raise ValueError("构造 SystemMetadata 时必须提供 filter_index_map，或提供可推断它的空间形状")
            if isinstance(phase_origin_rc, tuple):
                origin = torch.tensor(phase_origin_rc, device=device, dtype=torch.long).repeat(int(batch_size), 1)
            else:
                origin = phase_origin_rc.to(device=device, dtype=torch.long)
            filter_index_map = make_filter_index_map(int(batch_size), *spatial_shape, origin, device=device)
        else:
            if filter_index_map.ndim != 3:
                raise ValueError("filter_index_map 必须为 [B,H,W]")
            inferred_batch = filter_index_map.shape[0]
            if isinstance(phase_origin_rc, tuple):
                origin = torch.tensor(phase_origin_rc, device=filter_index_map.device, dtype=torch.long).repeat(inferred_batch, 1)
            else:
                origin = phase_origin_rc.to(device=filter_index_map.device, dtype=torch.long)
                if origin.shape != (inferred_batch, 2):
                    raise ValueError("phase_origin_rc 必须为 [B,2]")
        if uncertainty_map is None and uncertainty_source != "none":
            raise ValueError("没有不确定度张量时 uncertainty_source 必须显式为 none")
        if uncertainty_map is not None and uncertainty_source == "none":
            raise ValueError("提供不确定度张量时必须声明非 none 的 uncertainty_source")
        return cls(
            wavelengths_nm=config.wavelengths_nm,
            filter_period=4,
            filter_side_pixels=1,
            detector_period=4,
            filter_index_map=filter_index_map.long(),
            phase_origin_rc=origin.long(),
            calibration_uncertainty_map=uncertainty_map,
            uncertainty_source=uncertainty_source,
            response_units=response_units or config.response_units,
            response_bounds=response_bounds or config.response_bounds,
            response_source=response_source,
            response_reference=config.response_reference,
            x_reference=config.x_reference,
            y_reference=config.y_reference,
            protocol_hash=config.fingerprint(resources),
            release_hash=release_hash,
        )


@dataclass
class ReconstructionOutput:
    cube: Tensor
    stage_outputs: list[Tensor] = field(default_factory=list)
    corrected_response: Tensor | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _operator_scale(metadata: SystemMetadata | ProtocolConfig | dict[str, Any]) -> float:
    if isinstance(metadata, ProtocolConfig):
        return metadata.operator_scale
    if isinstance(metadata, dict):
        step = float(metadata.get("wavelength_step_nm", 5.0))
        return float(metadata["x_reference"]) * float(metadata["response_reference"]) * step / float(metadata["y_reference"])
    step = metadata.wavelengths_nm[1] - metadata.wavelengths_nm[0]
    return metadata.x_reference * metadata.response_reference * step / metadata.y_reference


def forward_operator(cube_normalized: Tensor, response_stored: Tensor, metadata: SystemMetadata | ProtocolConfig | dict[str, Any]) -> Tensor:
    """离散宽带积分：输入 [B,121,H,W]，输出 [B,1,H,W]。"""
    if cube_normalized.shape != response_stored.shape or cube_normalized.shape[1] != 121:
        raise ValueError("光谱立方体与逐像素响应必须同为 [B,121,H,W]")
    return torch.sum(cube_normalized * response_stored, dim=1, keepdim=True) * _operator_scale(metadata)


def adjoint_operator(residual: Tensor, response_stored: Tensor, metadata: SystemMetadata | ProtocolConfig | dict[str, Any]) -> Tensor:
    """与 forward_operator 在欧氏内积下严格配对的伴随算子。"""
    if residual.ndim != 4 or residual.shape[1] != 1:
        raise ValueError("测量残差必须为 [B,1,H,W]")
    return residual * response_stored * _operator_scale(metadata)


def normal_diagonal(response_stored: Tensor, metadata: SystemMetadata | ProtocolConfig | dict[str, Any]) -> Tensor:
    """逐像素的 A A^T；本项目中每个探测器像素只有一个标量测量。"""
    scale = _operator_scale(metadata)
    return response_stored.square().sum(dim=1, keepdim=True) * (scale * scale)


def lipschitz_map(response_stored: Tensor, metadata: SystemMetadata | ProtocolConfig | dict[str, Any]) -> Tensor:
    return normal_diagonal(response_stored, metadata)


def bounded_step(logit: Tensor, response_stored: Tensor, metadata: SystemMetadata | ProtocolConfig | dict[str, Any], per_pixel: bool = False) -> Tensor:
    """仅供显式梯度下降型数据步使用；HQS/扩散专用更新不得套用。"""
    local = lipschitz_map(response_stored, metadata).clamp_min(1e-12)
    bound = 2.0 / local if per_pixel else 2.0 / local.amax().clamp_min(1e-12)
    return 0.99 * bound * torch.sigmoid(logit)


def hqs_data_update(
    prior_cube: Tensor,
    measurement: Tensor,
    response_stored: Tensor,
    metadata: SystemMetadata | ProtocolConfig | dict[str, Any],
    alpha: Tensor | float,
) -> Tensor:
    r"""执行 \(Z+A^T(Y-AZ)/(\alpha+AA^T)\)，其中 \(\alpha>0\)。"""
    alpha_tensor = torch.as_tensor(alpha, dtype=prior_cube.dtype, device=prior_cube.device)
    while alpha_tensor.ndim < 4:
        alpha_tensor = alpha_tensor.unsqueeze(-1)
    if bool((alpha_tensor <= 0).any()):
        raise ValueError("HQS 的 alpha 必须严格大于零")
    residual = measurement - forward_operator(prior_cube, response_stored, metadata)
    denominator = alpha_tensor + normal_diagonal(response_stored, metadata)
    return prior_cube + adjoint_operator(residual / denominator, response_stored, metadata)


def physical_initial(measurement: Tensor, response_stored: Tensor, metadata: SystemMetadata | ProtocolConfig | dict[str, Any]) -> Tensor:
    """逐像素最小范数初值，满足 A(A^T y / ||A||^2)=y。"""
    scale = _operator_scale(metadata)
    denominator = response_stored.square().sum(dim=1, keepdim=True).clamp_min(1e-12) * scale
    return measurement * response_stored / denominator


def freeze_scale_references(training_cubes: Tensor, nominal_responses: Tensor, response_reference: float = 1.0) -> tuple[float, float]:
    """仅从 SGD 训练场景冻结 99.9% 分位数；超过参考值的样本不裁剪。"""
    x_ref = float(torch.quantile(training_cubes.detach().float().flatten(), 0.999))
    if x_ref <= 0:
        raise ValueError("训练场景无法得到正的 X_ref")
    config = ProtocolConfig(response_reference=response_reference, x_reference=x_ref, y_reference=1.0)
    y_unscaled = forward_operator(training_cubes / x_ref, nominal_responses, config)
    y_ref = float(torch.quantile(y_unscaled.detach().float().flatten(), 0.999))
    if y_ref <= 0:
        raise ValueError("训练测量无法得到正的 Y_ref")
    return x_ref, y_ref


def add_measurement_noise(measurement: Tensor, n_reference: int | None, generator: torch.Generator | None = None, read_noise_electrons: float = 5.0) -> Tensor:
    """在波长积分后的单通道测量上加入 Poisson 与零均值读出噪声。"""
    if n_reference is None:
        return measurement.clone()
    if n_reference <= 0:
        raise ValueError("N_ref 必须为正整数或 None")
    expected = measurement.clamp_min(0) * float(n_reference)
    poisson = torch.poisson(expected, generator=generator)
    signal_noise = (poisson - expected) / float(n_reference)
    read_noise = torch.randn(measurement.shape, device=measurement.device, dtype=measurement.dtype, generator=generator)
    return measurement + signal_noise + read_noise * (float(read_noise_electrons) / float(n_reference))


def project_response(response: Tensor, bounds: tuple[float, float]) -> Tensor:
    return response.clamp(min=float(bounds[0]), max=float(bounds[1]))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
