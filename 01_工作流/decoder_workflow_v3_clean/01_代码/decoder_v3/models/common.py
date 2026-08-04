"""十二个网络共同使用的输入检查和结构说明。"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from ..protocol import SystemMetadata


@dataclass(frozen=True)
class ArchitectureContract:
    stages: int
    core: str
    source_boundary: str = "按论文结构和公开接口独立重实现；不是原 CASSI 代码的逐行复制"


def _check_inputs(measurement: Tensor, response: Tensor, metadata: SystemMetadata) -> None:
    if measurement.ndim != 4 or measurement.shape[1] != 1:
        raise ValueError("measurement 必须为 [B,1,H,W]")
    if response.ndim != 4 or response.shape[1] != 121 or response.shape[0] != measurement.shape[0] or response.shape[-2:] != measurement.shape[-2:]:
        raise ValueError("calibrated_response 必须为 [B,121,H,W]")
    if (metadata.filter_period, metadata.filter_side_pixels, metadata.detector_period) != (4, 1, 4):
        raise ValueError("模型拒绝非 K16 1px 协议")
    if metadata.filter_index_map.shape != (measurement.shape[0], *measurement.shape[-2:]):
        raise ValueError("metadata.filter_index_map 必须与 batch 和空间尺寸一致")
    if metadata.phase_origin_rc.shape != (measurement.shape[0], 2):
        raise ValueError("metadata.phase_origin_rc 必须为 [B,2]")
    if metadata.calibration_uncertainty_map is not None and metadata.calibration_uncertainty_map.shape != response.shape:
        raise ValueError("calibration_uncertainty_map 必须与 calibrated_response 同形")
