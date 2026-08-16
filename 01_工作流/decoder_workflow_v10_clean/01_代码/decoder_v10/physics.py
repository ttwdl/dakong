"""V10 独立物理算子：完整 121 波段 raw Phi 始终留在物理闭环。"""
from dataclasses import dataclass
import torch
from torch import Tensor, nn
from .contracts import RESPONSE_REFERENCE, STAGE_COUNT, WAVELENGTHS, X_REFERENCE, Y_REFERENCE

@dataclass(frozen=True)
class SystemMetadata:
    wavelengths_nm: tuple[float, ...]
    filter_index_map: Tensor
    phase_origin_rc: Tensor
    calibration_uncertainty_map: Tensor | None
    uncertainty_source: str
    response_source: str
    response_units: str = "transmittance"
    response_bounds: tuple[float, float] = (0.0, 1.0)
    filter_side_pixels: int = 1
    response_reference: float = RESPONSE_REFERENCE
    x_reference: float = X_REFERENCE
    y_reference: float = Y_REFERENCE
    detector_period: int = 4

    def to(self, device) -> "SystemMetadata":
        uncertainty = self.calibration_uncertainty_map
        return SystemMetadata(
            self.wavelengths_nm, self.filter_index_map.to(device), self.phase_origin_rc.to(device),
            None if uncertainty is None else uncertainty.to(device), self.uncertainty_source,
            self.response_source, self.response_units, self.response_bounds, self.filter_side_pixels,
            self.response_reference, self.x_reference, self.y_reference, self.detector_period,
        )

def make_metadata(batch: int, height: int, width: int, uncertainty: Tensor | None = None) -> SystemMetadata:
    rows = torch.arange(height)[:, None]
    columns = torch.arange(width)[None, :]
    filter_map = ((rows % 4) * 4 + columns % 4).expand(batch, -1, -1).clone()
    return SystemMetadata(
        tuple(400.0 + 5.0 * index for index in range(WAVELENGTHS)), filter_map,
        torch.zeros(batch, 2, dtype=torch.long), uncertainty,
        "fixed_calibration_release" if uncertainty is not None else "none",
        "fixed_calibration_release", "transmittance", (0.0, 1.0), 1,
    )

def _operator_scale(metadata: SystemMetadata) -> float:
    step = metadata.wavelengths_nm[1] - metadata.wavelengths_nm[0]
    return metadata.x_reference * metadata.response_reference * step / metadata.y_reference

def check_inputs(measurement: Tensor, response: Tensor, metadata: SystemMetadata) -> None:
    if measurement.ndim != 4 or measurement.shape[1] != 1:
        raise ValueError("measurement 必须为 [B,1,H,W]")
    if response.ndim != 4 or response.shape[1] != WAVELENGTHS:
        raise ValueError("calibrated_response 必须为 [B,121,H,W]")
    if response.shape[0] != measurement.shape[0] or response.shape[-2:] != measurement.shape[-2:]:
        raise ValueError("measurement 与 response 尺寸不一致")
    if measurement.shape[-2] % 32 or measurement.shape[-1] % 32:
        raise ValueError("V10 输入高宽必须能被 32 整除")
    if metadata.filter_index_map.shape != (measurement.shape[0], *measurement.shape[-2:]):
        raise ValueError("filter_index_map 必须为 [B,H,W]")
    if metadata.detector_period != 4 or metadata.filter_side_pixels != 1:
        raise ValueError("V10 只支持 K16、4×4 周期和 1px 滤光单元")

def forward_operator(cube: Tensor, response: Tensor, metadata: SystemMetadata) -> Tensor:
    if cube.shape != response.shape:
        raise ValueError("cube 与 response 必须同为 [B,121,H,W]")
    return (cube * response).sum(dim=1, keepdim=True) * _operator_scale(metadata)

def adjoint_operator(residual: Tensor, response: Tensor, metadata: SystemMetadata) -> Tensor:
    return residual * response * _operator_scale(metadata)

def normal_diagonal(response: Tensor, metadata: SystemMetadata) -> Tensor:
    scale = _operator_scale(metadata)
    return response.square().sum(dim=1, keepdim=True) * scale * scale

def physical_initial(measurement: Tensor, response: Tensor, metadata: SystemMetadata) -> Tensor:
    scale = _operator_scale(metadata)
    denominator = response.square().sum(dim=1, keepdim=True).clamp_min(1e-12) * scale
    return measurement * response / denominator

def hqs_data_update(prior_cube: Tensor, measurement: Tensor, response: Tensor, metadata: SystemMetadata, alpha: Tensor) -> Tensor:
    while alpha.ndim < 4:
        alpha = alpha.unsqueeze(-1)
    if bool((alpha <= 0).any()):
        raise ValueError("HQS alpha 必须严格为正")
    residual = measurement - forward_operator(prior_cube, response, metadata)
    correction = adjoint_operator(residual / (alpha + normal_diagonal(response, metadata)), response, metadata)
    return prior_cube + correction

class HyPaNet(nn.Module):
    """由 measurement 和 raw Phi 均值生成五个正 HQS 参数。"""
    def __init__(self, stages: int = STAGE_COUNT, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, width, 1), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width, 1), nn.ReLU(inplace=True),
            nn.Conv2d(width, stages, 1), nn.Softplus(),
        )
    def forward(self, measurement: Tensor, response: Tensor) -> Tensor:
        return self.net(torch.cat((measurement, response.mean(dim=1, keepdim=True)), dim=1)).flatten(1) + 1e-6
