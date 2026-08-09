"""Residual-U-Net-Cal-Full：用于公平比较的完整卷积基线。

输入把 121 通道物理初值、121 通道固定响应和 1 通道 measurement 拼成 243
通道，经过 64/128/256/512 编码器、1024 通道瓶颈和对称解码器。网络只预测
修正量，再与物理初值相加得到 ``X_hat[B,121,H,W]``。

阅读顺序：DoubleResidualBlock -> 编码器 -> 瓶颈 -> 解码器 -> forward。
它是工程基线，不应写成某篇 CASSI 论文的逐行复现。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import ReconstructionOutput, SystemMetadata, physical_initial
from .common import _check_inputs

MODEL_NAME = "residual_unet_cal_full"
BANDS = 121
WIDTHS = (64, 128, 256, 512)
BOTTLENECK_CHANNELS = 1024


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
    """下采样并增加通道数的 U-Net 编码块。"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1), ResidualBottleneck(out_channels), ResidualBottleneck(out_channels))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

class Up(nn.Module):
    """上采样后与编码器跳连拼接的 U-Net 解码块。"""
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 1)
        self.fuse = nn.Sequential(nn.Conv2d(out_channels + skip_channels, out_channels, 3, padding=1), ResidualBottleneck(out_channels), ResidualBottleneck(out_channels))

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(self.project(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((x, skip), dim=1))


class FullResidualUNet(nn.Module):
    """不带注意力、图、扩散或 FiLM 的纯卷积基线。"""

    def __init__(self):
        super().__init__()
        widths = WIDTHS
        self.input = nn.Conv2d(243, 64, 3, padding=1)
        self.encoders = nn.ModuleList([nn.Sequential(ResidualBottleneck(c), ResidualBottleneck(c)) for c in widths])
        self.downs = nn.ModuleList([Down(widths[i], widths[i + 1]) for i in range(3)])
        self.bottleneck_down = Down(widths[-1], BOTTLENECK_CHANNELS)
        self.bottleneck = nn.Sequential(ResidualBottleneck(BOTTLENECK_CHANNELS), ResidualBottleneck(BOTTLENECK_CHANNELS))
        self.ups = nn.ModuleList([Up(1024, 512, 512), Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64)])
        self.output = nn.Conv2d(64, 121, 3, padding=1)

    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """拼接物理初值、响应和测量，经 U-Net 预测残差并加回物理初值。"""
        # 第 1 步：把测量按物理公式回投影，得到 121 通道初值 X0。
        _check_inputs(measurement, calibrated_response, metadata)
        initial = physical_initial(measurement, calibrated_response, metadata)
        # 第 2 步：X0、标定响应和测量沿通道拼接，121+121+1=243。
        x = self.input(torch.cat((initial, calibrated_response, measurement), dim=1))
        skips = []
        for index, encoder in enumerate(self.encoders):
            # 编码器保留当前尺度细节；skip 稍后直接交给同尺度解码器。
            x = encoder(x)
            skips.append(x)
            if index < 3: x = self.downs[index](x)
        x = self.bottleneck(self.bottleneck_down(x))
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        # 第 3 步：网络只预测修正量，再与物理初值相加。
        cube = initial + self.output(x)
        return ReconstructionOutput(cube, diagnostics={"channels": (*WIDTHS, BOTTLENECK_CHANNELS), "film_levels": 0})


def build_model() -> FullResidualUNet:
    """建立默认 Residual U-Net；它是一次性恢复模型，不做多阶段展开。"""
    return FullResidualUNet()
