"""SPECAT-Cal-Full：窗口空间注意力、光谱注意力和响应条件的 2-1-2 层级网络。

网络先由物理初值得到 121 通道立方体，再用完整响应生成条件 mask。2-1-2 表示
三个尺度中累计注意力块的数量，不是五个独立重建阶段。输出仍需通过统一测量
一致性损失约束。

阅读顺序：窗口注意力 -> 光谱注意力 -> SSM-AB/CAB -> FullSPECAT.forward。
窗口拆分、累计特征和 mask 通道彼此配套，不能只改其中一个尺寸。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import ReconstructionOutput, SystemMetadata, forward_operator, physical_initial
from .common import _check_inputs

MODEL_NAME = "specat_cal_full"
BANDS = 121
BASE_CHANNELS = 64
WINDOW_SIZE = 8
CAB_CONFIGURATION = (2, 1, 2)


def group_norm(channels: int) -> nn.GroupNorm:
    """为指定通道数建立适合 micro batch 的 GroupNorm。"""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)

class ResidualBottleneck(nn.Module):
    """保持特征尺寸的局部卷积残差块。"""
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

class WindowSpatialAttention(nn.Module):
    """可扩展的局部多头自注意力，避免在 240x240 上构造全局像素矩阵。"""

    def __init__(self, channels: int, heads: int = 4, window_size: int = 8):
        super().__init__()
        heads = min(heads, channels)
        while channels % heads:
            heads -= 1
        self.heads = heads
        self.window_size = window_size
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        self.norm = group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.depthwise = nn.Conv2d(3 * channels, 3 * channels, 3, padding=1, groups=3 * channels, bias=False)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        window = self.window_size
        pad_h, pad_w = (-height) % window, (-width) % window
        normalized = self.norm(x)
        if pad_h or pad_w:
            mode = "reflect" if pad_h < height and pad_w < width else "replicate"
            value = F.pad(normalized, (0, pad_w, 0, pad_h), mode=mode)
        else:
            value = normalized
        padded_h, padded_w = value.shape[-2:]
        q, k, v = self.depthwise(self.qkv(value)).chunk(3, dim=1)

        def partition(tensor: Tensor) -> Tensor:
            tensor = tensor.reshape(batch, self.heads, self.head_dim, padded_h // window, window, padded_w // window, window)
            return tensor.permute(0, 3, 5, 1, 4, 6, 2).reshape(-1, self.heads, window * window, self.head_dim)

        q, k, v = partition(q), partition(k), partition(v)
        attention = torch.softmax((q.float() @ k.float().transpose(-2, -1)) * self.scale, dim=-1).to(x.dtype)
        attended = attention @ v
        attended = attended.reshape(batch, padded_h // window, padded_w // window, self.heads, window, window, self.head_dim)
        attended = attended.permute(0, 3, 6, 1, 4, 2, 5).reshape(batch, channels, padded_h, padded_w)
        return self.output(attended[..., :height, :width])


class SPECATHierarchicalSpatialAttention(nn.Module):
    """来源 HSA：常规窗口和半窗口错位窗口各执行一次空间注意力。"""

    def __init__(self, channels: int):
        super().__init__()
        self.window_attention = WindowSpatialAttention(channels, heads=4, window_size=WINDOW_SIZE)
        self.shifted_window_attention = WindowSpatialAttention(channels, heads=4, window_size=WINDOW_SIZE)
        self.ffn = ResidualBottleneck(channels)

    def forward(self, feature: Tensor) -> Tensor:
        feature = feature + self.window_attention(feature)
        # 反射扩边后错开半个窗口，避免循环 roll 把图像两端错误相连。
        pad_mode = "reflect" if min(feature.shape[-2:]) > 4 else "replicate"
        padded = F.pad(feature, (4, 4, 4, 4), mode=pad_mode)
        shifted = self.shifted_window_attention(padded)[..., 4:-4, 4:-4]
        return self.ffn(feature + shifted)


class SPECATMaskAttention(nn.Module):
    """来源 MA：用逐通道 5x5 卷积产生响应掩膜注意力。"""

    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)

    def forward(self, mask: Tensor) -> Tensor:
        return mask + mask * torch.sigmoid(self.depthwise(mask))


class SPECATSpectralAttention(nn.Module):
    """SSM-AB 的光谱分支；响应 mask 只调制 value，不替代 Q/K。"""

    def __init__(self, channels: int):
        super().__init__()
        self.query = nn.Conv2d(channels, channels, 1, bias=False)
        self.key = nn.Conv2d(channels, channels, 1, bias=False)
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        self.mask_attention = SPECATMaskAttention(channels)
        self.temperature = nn.Parameter(torch.ones(1, 1, 1))
        self.output = nn.Conv2d(channels, channels, 1)
        self.position = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
        )

    def forward(self, feature: Tensor, mask: Tensor) -> Tensor:
        query = F.normalize(self.query(feature).flatten(2), dim=-1)
        key = F.normalize(self.key(feature).flatten(2), dim=-1)
        value_map = self.value(feature)
        value = (value_map * self.mask_attention(mask)).flatten(2)
        attention = torch.softmax(
            (key.float() @ query.float().transpose(-2, -1)) * self.temperature.float(), dim=-1
        ).to(feature.dtype)
        spectral = (attention @ value).reshape_as(feature)
        return self.output(spectral) + self.position(value_map)


class CumulativeSpectralSpatialMaskBlock(nn.Module):
    """累计融合空间注意力、光谱注意力和响应条件掩膜。"""
    def __init__(self, channels: int):
        super().__init__()
        self.spatial = SPECATHierarchicalSpatialAttention(channels)
        self.spatial_mask = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.spectral = SPECATSpectralAttention(channels)
        self.ffn = ResidualBottleneck(channels)

    def forward(self, feature: Tensor, mask: Tensor, cumulative: tuple[Tensor, Tensor] | None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        previous_spatial, previous_spectral = (None, None) if cumulative is None else cumulative
        spatial_input = feature if previous_spatial is None else feature + previous_spatial
        spectral_input = feature if previous_spectral is None else feature + previous_spectral
        spatial = self.spatial(spatial_input) * (mask + self.spatial_mask(mask))
        spectral = self.spectral(spectral_input, mask)
        cumulative_spatial = spatial if previous_spatial is None else previous_spatial + spatial
        cumulative_spectral = spectral if previous_spectral is None else previous_spectral + spectral
        mixed = feature + cumulative_spatial + cumulative_spectral
        return self.ffn(mixed), (cumulative_spatial, cumulative_spectral)


class FullCAB(nn.Module):
    """串联多个条件注意力块，在潜特征中累积由响应产生的掩膜信息。"""
    def __init__(self, channels: int, blocks: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [CumulativeSpectralSpatialMaskBlock(channels) for _ in range(blocks)]
        )
        self.last_cumulative_steps = 0
    def forward(self, feature: Tensor, mask: Tensor) -> Tensor:
        """输入同分辨率潜特征与掩膜，输出形状不变的增强特征。"""
        cumulative = None
        self.last_cumulative_steps = 0
        for block in self.blocks:
            feature, cumulative = block(feature, mask, cumulative)
            self.last_cumulative_steps += 1
        return feature


class FullSPECAT(nn.Module):
    """公开默认 stage=1、num_blocks=[2,1] 的完整层级适配。"""
    def __init__(self):
        super().__init__()
        self.stage = 1
        self.num_blocks = CAB_CONFIGURATION[:2]
        self.ssm_ab_count = sum(CAB_CONFIGURATION)
        self.input = nn.Conv2d(BANDS, BASE_CHANNELS, 3, padding=1)
        self.mask_input = nn.Conv2d(BANDS, BASE_CHANNELS, 3, padding=1)
        self.encoder = FullCAB(BASE_CHANNELS, CAB_CONFIGURATION[0])
        self.down = nn.Conv2d(BASE_CHANNELS, BASE_CHANNELS * 2, 4, 2, 1)
        self.mask_down = nn.Conv2d(BASE_CHANNELS, BASE_CHANNELS * 2, 4, 2, 1)
        self.bottleneck = FullCAB(BASE_CHANNELS * 2, CAB_CONFIGURATION[1])
        self.up = nn.ConvTranspose2d(BASE_CHANNELS * 2, BASE_CHANNELS, 2, 2)
        self.fuse = nn.Conv2d(BASE_CHANNELS * 2, BASE_CHANNELS, 1)
        self.decoder = FullCAB(BASE_CHANNELS, CAB_CONFIGURATION[2])
        self.output = nn.Conv2d(BASE_CHANNELS, BANDS, 3, padding=1)
    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """由物理初值和响应掩膜驱动编码、注意力处理与解码，输出 121 波段。"""
        _check_inputs(measurement, calibrated_response, metadata)
        initial = physical_initial(measurement, calibrated_response, metadata)
        mask0 = self.mask_input(calibrated_response)
        encoded = self.encoder(self.input(initial), mask0)
        mask1 = self.mask_down(mask0)
        bottleneck = self.bottleneck(self.down(encoded), mask1)
        decoded = self.decoder(self.fuse(torch.cat((self.up(bottleneck), encoded), dim=1)), mask0)
        cube = initial + self.output(decoded)
        projected_measurement = forward_operator(cube, calibrated_response, metadata)
        return ReconstructionOutput(cube, diagnostics={
            "cab_configuration": CAB_CONFIGURATION,
            "ssm_ab_count": sum(CAB_CONFIGURATION),
            "cumulative_attention": True,
            "attention_branches": ("hierarchical_spatial", "spectral", "response_mask"),
            "physical_projection_loss_external": True,
            "projection_operator": "current_k16_forward_operator",
            "projected_measurement": projected_measurement,
        })


def build_model() -> FullSPECAT:
    """建立默认 SPECAT，供统一模型工厂调用。"""
    return FullSPECAT()
