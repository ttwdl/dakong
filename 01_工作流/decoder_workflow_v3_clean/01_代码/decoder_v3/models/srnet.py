"""SRNet-Cal-Full：双输入、多尺度光谱注意力 U 形网络。

measurement 与 121 通道响应先分别嵌入，再在三个尺度融合；网络预测的是物理
最小范数初值的修正量，最终输出保持 ``[B,121,H,W]``。若 H、W 不能被下采样
倍率整除，forward 会临时反射填充并在末尾裁回原尺寸。

阅读顺序：SpectralAttention -> 编码器 -> 瓶颈 -> 解码器 -> FullSRNet.forward。
不要把响应提前压成 16 通道；当前输入约定要求完整逐像素 121 波段标定响应。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import ReconstructionOutput, SystemMetadata, physical_initial
from .common import _check_inputs

MODEL_NAME = "srnet_cal_full"
BANDS = 121
BASE_CHANNELS = 32
PAD_MULTIPLE = 16  # 学习分支需补齐到 16 的倍数；物理初值仍保持原尺寸。


class SpectralAttention(nn.Module):
    """根据全局特征为各光谱通道生成自适应权重。"""
    def __init__(self, channels: int):
        super().__init__()
        self.q = nn.Conv2d(channels, channels, 1, bias=False)
        self.k = nn.Conv2d(channels, channels, 1, bias=False)
        self.v = nn.Conv2d(channels, channels, 1, bias=False)
        self.scale = nn.Parameter(torch.tensor(1.0))
    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.q(x).flatten(2), self.k(x).flatten(2), self.v(x).flatten(2)
        attention = torch.softmax((F.normalize(q, dim=2) @ F.normalize(k, dim=2).transpose(1, 2)) * self.scale, dim=-1)
        return x + (attention @ v).reshape_as(x)


class SRNetChannelLayerNorm(nn.Module):
    """HyperspecI SRNet 的逐像素通道 LayerNorm。"""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, feature: Tensor) -> Tensor:
        return self.norm(feature.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SRNetSpectralAttention(nn.Module):
    """来源结构适配：1x1 Q/K/V、逐通道 3x3、分头光谱注意力和可学习温度。"""

    def __init__(self, channels: int, heads: int):
        super().__init__()
        if channels % heads:
            raise ValueError("SRNet 光谱注意力通道数必须能被 head 数整除")
        self.heads = heads
        self.q = nn.Conv2d(channels, channels, 1, bias=False)
        self.k = nn.Conv2d(channels, channels, 1, bias=False)
        self.v = nn.Conv2d(channels, channels, 1, bias=False)
        self.q_depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.k_depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.v_depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, feature: Tensor) -> Tensor:
        batch, channels, height, width = feature.shape

        def split_heads(value: Tensor) -> Tensor:
            return value.reshape(batch, self.heads, channels // self.heads, height * width)

        query = F.normalize(split_heads(self.q_depthwise(self.q(feature))), dim=-1)
        key = F.normalize(split_heads(self.k_depthwise(self.k(feature))), dim=-1)
        value = split_heads(self.v_depthwise(self.v(feature)))
        attention = torch.softmax((query.float() @ key.float().transpose(-2, -1)) * self.temperature.float(), dim=-1).to(feature.dtype)
        result = (attention @ value).reshape(batch, channels, height, width)
        return self.output(result)


class SRNetFeedForward(nn.Module):
    """官方 PreNorm 中的两条卷积支路，经拼接后投影回原通道。"""

    def __init__(self, channels: int):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 1, bias=False),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            )
            for _ in range(2)
        ])
        self.output = nn.Conv2d(2 * channels, channels, 1, bias=False)

    def forward(self, feature: Tensor) -> Tensor:
        return self.output(F.gelu(torch.cat(tuple(branch(feature) for branch in self.branches), dim=1)))


class SRNetSAMBlock(nn.Module):
    """SRNet 解码阶段的监督注意力与残差输出块。"""
    def __init__(self, channels: int, heads: int):
        super().__init__()
        self.norm_attention = SRNetChannelLayerNorm(channels)
        self.spectral_attention = SRNetSpectralAttention(channels, heads)
        self.norm_ffn = SRNetChannelLayerNorm(channels)
        self.ffn = SRNetFeedForward(channels)

    def forward(self, feature: Tensor) -> Tensor:
        feature = feature + self.spectral_attention(self.norm_attention(feature))
        return feature + self.ffn(self.norm_ffn(feature))


class FullSRNet(nn.Module):
    """HyperspecI SRNet 的双输入、初始下采样、三层编码/解码和最终融合。"""
    def __init__(self):
        super().__init__()
        self.deep_stage = 3
        widths = (32, 64, 128)
        self.measurement_embedding = nn.Conv2d(1, 32, 3, padding=1, bias=False)
        self.response_embedding = nn.Conv2d(121, 32, 3, padding=1, bias=False)
        self.input_fusion = nn.Conv2d(64, 32, 3, padding=1, bias=False)
        self.initial_downsample = nn.Conv2d(32, 32, 4, 2, 1, bias=False)
        self.encoders = nn.ModuleList([
            SRNetSAMBlock(width, heads) for width, heads in zip(widths, (1, 2, 4))
        ])
        self.encoder_downsamples = nn.ModuleList([
            nn.Conv2d(32, 64, 4, 2, 1, bias=False),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
        ])
        self.bottleneck = SRNetSAMBlock(256, 8)
        self.decoder_upsamples = nn.ModuleList([
            nn.ConvTranspose2d(256, 128, 2, 2),
            nn.ConvTranspose2d(128, 64, 2, 2),
            nn.ConvTranspose2d(64, 32, 2, 2),
        ])
        self.decoder_fusions = nn.ModuleList([
            nn.Conv2d(256, 128, 1, bias=False),
            nn.Conv2d(128, 64, 1, bias=False),
            nn.Conv2d(64, 32, 1, bias=False),
        ])
        self.decoders = nn.ModuleList([
            SRNetSAMBlock(128, 4),
            SRNetSAMBlock(64, 2),
            SRNetSAMBlock(32, 1),
        ])
        self.final_upsample = nn.ConvTranspose2d(32, 32, 2, 2)
        self.output = nn.Conv2d(32, 121, 3, padding=1)
    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """必要时先反射填充，再由物理初值一次性预测 121 波段残差并裁回原尺寸。"""
        _check_inputs(measurement, calibrated_response, metadata)
        height, width = measurement.shape[-2:]
        pad_h, pad_w = (-height) % PAD_MULTIPLE, (-width) % PAD_MULTIPLE
        if pad_h or pad_w:
            measurement_work = F.pad(measurement, (0, pad_w, 0, pad_h), mode="reflect")
            response_work = F.pad(calibrated_response, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            measurement_work, response_work = measurement, calibrated_response
        initial = physical_initial(measurement, calibrated_response, metadata)
        feature = self.input_fusion(torch.cat((self.measurement_embedding(measurement_work), self.response_embedding(response_work)), dim=1))
        full_resolution_residual = feature
        feature = self.initial_downsample(feature)
        skips = []
        for encoder, downsample in zip(self.encoders, self.encoder_downsamples):
            feature = encoder(feature)
            skips.append(feature)
            feature = downsample(feature)
        feature = self.bottleneck(feature)
        for upsample, fusion, decoder, skip in zip(self.decoder_upsamples, self.decoder_fusions, self.decoders, reversed(skips)):
            feature = upsample(feature)
            feature = decoder(fusion(torch.cat((feature, skip), dim=1)))
        feature = self.final_upsample(feature) + full_resolution_residual
        residual_cube = self.output(feature)[..., :height, :width]
        cube = initial + residual_cube
        return ReconstructionOutput(cube, diagnostics={"dual_input": True, "initial_downsample": True, "encoder_stages": 3, "decoder_stages": 3, "final_upsample": True, "residual_fusion": True})


def build_model() -> FullSRNet:
    """建立默认 SRNet；它直接恢复整块，不执行迭代展开。"""
    return FullSRNet()
