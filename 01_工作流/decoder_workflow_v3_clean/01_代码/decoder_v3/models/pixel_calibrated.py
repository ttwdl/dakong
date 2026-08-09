"""Pixel-Calibrated-Full：在完整 Residual U-Net 的九个位置加入逐像素 FiLM。

主干尺寸与 Residual U-Net 相同，但每个尺度都从固定 121 通道响应生成缩放和偏置，
让同一网络适应芯片不同位置的真实响应。FiLM 只调制特征，不会修改输入标定矩阵。

阅读顺序：FiLM 生成器 -> 四级编码 -> 瓶颈 -> 四级解码 -> forward。
本文件自带完整主干是为了让 state_dict 参数键独立稳定；不要改成继承式重用。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import ReconstructionOutput, SystemMetadata, physical_initial
from .common import _check_inputs

MODEL_NAME = "pixel_calibrated_full"
BANDS = 121
WIDTHS = (64, 128, 256, 512)
BOTTLENECK_CHANNELS = 1024
FILM_CHANNELS = (*WIDTHS, BOTTLENECK_CHANNELS, 512, 256, 128, 64)


def group_norm(channels: int) -> nn.GroupNorm:
    """为指定通道数建立适合 micro batch 的 GroupNorm。"""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)

class ResidualBottleneck(nn.Module):
    """保持空间尺寸的卷积残差块。"""
    def __init__(self, channels: int):
        super().__init__()
        inner = max(16, channels // 4)
        self.body = nn.Sequential(
            group_norm(channels), nn.GELU(), nn.Conv2d(channels, inner, 1, bias=False),
            nn.Conv2d(inner, inner, 3, padding=1, bias=False), nn.GELU(),
            nn.Conv2d(inner, channels, 1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)

class Down(nn.Module):
    """下采样并提取更高通道特征的编码块。"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1), ResidualBottleneck(out_channels), ResidualBottleneck(out_channels))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

class Up(nn.Module):
    """上采样、拼接跳连并融合响应条件的解码块。"""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 1)
        self.fuse = nn.Sequential(nn.Conv2d(out_channels + skip_channels, out_channels, 3, padding=1), ResidualBottleneck(out_channels), ResidualBottleneck(out_channels))

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(self.project(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((x, skip), dim=1))


class FullPixelCalibrated(nn.Module):
    """显式拼接逐像素标定响应的编码器-解码器重建网络。

    它把物理初值、固定响应和单通道测量拼接后直接恢复 ``[B,121,H,W]``，不执行
    多阶段展开。修改编码层宽度或拼接顺序会改变参数形状和 checkpoint。
    """
    def __init__(self):
        super().__init__()
        self.film = True
        widths = WIDTHS
        self.input = nn.Conv2d(243, 64, 3, padding=1)
        self.encoders = nn.ModuleList([nn.Sequential(ResidualBottleneck(c), ResidualBottleneck(c)) for c in widths])
        self.downs = nn.ModuleList([Down(widths[i], widths[i + 1]) for i in range(3)])
        self.bottleneck_down = Down(widths[-1], BOTTLENECK_CHANNELS)
        self.bottleneck = nn.Sequential(ResidualBottleneck(BOTTLENECK_CHANNELS), ResidualBottleneck(BOTTLENECK_CHANNELS))
        self.ups = nn.ModuleList([Up(1024, 512, 512), Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64)])
        film_channels = FILM_CHANNELS
        self.response_pyramid = nn.ModuleList([nn.Conv2d(121, 2 * c, 1) for c in film_channels]) if self.film else nn.ModuleList()
        self.output = nn.Conv2d(64, 121, 3, padding=1)
    def _film(self, x: Tensor, response: Tensor, index: int) -> Tensor:
        if not self.film: return x
        response = F.interpolate(response, size=x.shape[-2:], mode="bilinear", align_corners=False)
        scale, bias = self.response_pyramid[index](response).chunk(2, dim=1)
        return x * (1.0 + torch.tanh(scale)) + bias
    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """编码物理初值与标定信息，经跳连解码得到一次性 121 波段重建。"""
        _check_inputs(measurement, calibrated_response, metadata)
        initial = physical_initial(measurement, calibrated_response, metadata)
        x = self.input(torch.cat((initial, calibrated_response, measurement), dim=1))
        skips = []
        for index, encoder in enumerate(self.encoders):
            x = encoder(self._film(x, calibrated_response, index))
            skips.append(x)
            if index < 3: x = self.downs[index](x)
        x = self.bottleneck(self._film(self.bottleneck_down(x), calibrated_response, 4))
        for decoder_index, (up, skip) in enumerate(zip(self.ups, reversed(skips))):
            x = up(x, skip)
            x = self._film(x, calibrated_response, 5 + decoder_index)
        cube = initial + self.output(x)
        return ReconstructionOutput(cube, diagnostics={"channels": (64, 128, 256, 512, 1024), "film_levels": 9 if self.film else 0})


def build_model() -> FullPixelCalibrated:
    """建立默认 Pixel-Calibrated 模型。"""
    return FullPixelCalibrated()
