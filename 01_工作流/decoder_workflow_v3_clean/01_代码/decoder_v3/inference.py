"""把完整 measurement 与同坐标响应分块重建并融合。

二维 Hann 权重融合重叠区域；每块同时裁剪不确定度并更新 4x4 相位原点。
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn

from .imaging_physics import SystemMetadata, make_filter_index_map


def sliding_starts(length: int, block_size: int, stride: int) -> list[int]:
    """计算一维滑窗起点，并强制最后一个窗口覆盖到图像末端。"""
    if not 0 < block_size <= length or not 0 < stride <= block_size:
        raise ValueError("block_size/stride 必须满足 0 < stride <= block_size <= length")
    starts = list(range(0, length - block_size + 1, stride))
    if starts[-1] != length - block_size:
        starts.append(length - block_size)
    return starts


def _blend_window(size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    axis = torch.hann_window(size + 2, periodic=False, device=device, dtype=dtype)[1:-1]
    return axis[:, None] * axis[None, :]


@torch.no_grad()
def reconstruct_full_image(
    model: nn.Module,
    measurement: Tensor,
    calibrated_response: Tensor,
    metadata: SystemMetadata,
    block_size: int = 128,
    stride: int = 64,
) -> Tensor:
    """把 ``[1,1,H,W]`` measurement 分块重建为 ``[1,121,H,W]``。

    每块同步裁同坐标固定响应并更新 4x4 相位原点，重叠区使用二维 Hann 权重
    融合。修改 block 或 stride 影响显存、速度和边缘融合，但不改变模型权重。
    """
    if measurement.ndim != 4 or measurement.shape[:2] != (1, 1):
        raise ValueError("整片推理当前要求 measurement 为 [1,1,H,W]")
    if calibrated_response.shape != (1, 121, *measurement.shape[-2:]):
        raise ValueError("calibrated_response 必须为 [1,121,H,W]")
    height, width = measurement.shape[-2:]
    rows = sliding_starts(height, block_size, stride)
    columns = sliding_starts(width, block_size, stride)
    output = calibrated_response.new_zeros((1, 121, height, width))
    weight_sum = calibrated_response.new_zeros((1, 1, height, width))
    weight = _blend_window(block_size, calibrated_response.device, calibrated_response.dtype)[None, None]

    for top in rows:
        for left in columns:
            block_measurement = measurement[:, :, top:top + block_size, left:left + block_size]
            block_response = calibrated_response[:, :, top:top + block_size, left:left + block_size]
            origin = torch.tensor([[top % 4, left % 4]], device=measurement.device, dtype=torch.long)
            uncertainty = metadata.calibration_uncertainty_map
            block_metadata = replace(
                metadata,
                filter_index_map=make_filter_index_map(1, block_size, block_size, origin),
                phase_origin_rc=origin,
                calibration_uncertainty_map=(
                    None
                    if uncertainty is None
                    else uncertainty[:, :, top:top + block_size, left:left + block_size]
                ),
            )
            block = model(block_measurement, block_response, block_metadata).cube
            output[:, :, top:top + block_size, left:left + block_size] += block * weight
            weight_sum[:, :, top:top + block_size, left:left + block_size] += weight
    if torch.any(weight_sum <= 0):
        raise RuntimeError("滑动窗口没有覆盖完整像面")
    return output / weight_sum
