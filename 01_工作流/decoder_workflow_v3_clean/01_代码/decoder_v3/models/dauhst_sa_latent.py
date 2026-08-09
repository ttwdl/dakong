"""DAUHST-SA-Latent-Full：九阶段 DAUHST 加 121->64->121 潜通道注意力。

每个阶段仍先做相同 HQS 数据更新和 HST 先验，然后把 121 波段压到 64 个潜通道
计算注意力，再映射回 121 波段。它是本项目新增候选，不是已有论文模型名。

输入输出约定与 DAUHST 完全相同。阅读顺序：完整 HST -> LatentAttentionPrior ->
HyPaNet -> FullDAUHSTSALatent.forward。不要与显式 121x121 版本混淆。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import ReconstructionOutput, SystemMetadata, hqs_data_update, physical_initial
from .common import _check_inputs

MODEL_NAME = "dauhst_sa_latent_full"
BANDS = 121
STAGES = 9
BASE_CHANNELS = 48
WINDOW_SIZE = 8
LATENT_CHANNELS = 64  # 学习特征基数量，不代表 64 个真实波长。


def group_norm(channels: int) -> nn.GroupNorm:
    """为指定通道数建立适合 micro batch 的 GroupNorm。"""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)

class HSTHybridAttention(nn.Module):
    """HST 的 HS-MSA：局部头在窗口内注意，非局部头跨窗口同位置注意。"""

    def __init__(self, channels: int, base_head_dim: int = BASE_CHANNELS, window_size: int = WINDOW_SIZE):
        super().__init__()
        if channels % base_head_dim:
            raise ValueError("HST 通道数必须是基础 head 维数的整数倍")
        self.heads = channels // base_head_dim
        self.head_dim = base_head_dim
        self.window_size = window_size
        self.local_heads = self.heads if self.heads == 1 else self.heads // 2
        self.nonlocal_heads = self.heads - self.local_heads
        self.scale = base_head_dim ** -0.5
        self.query = nn.Conv2d(channels, channels, 1, bias=False)
        self.key_value = nn.Conv2d(channels, 2 * channels, 1, bias=False)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def _local(self, value: Tensor) -> Tensor:
        batch, heads, head_dim, height, width = value.shape
        window = self.window_size
        windows = value.reshape(batch, heads, head_dim, height // window, window, width // window, window)
        return windows.permute(0, 3, 5, 1, 4, 6, 2).reshape(-1, heads, window * window, head_dim)

    def _restore_local(self, value: Tensor, batch: int, height: int, width: int) -> Tensor:
        window = self.window_size
        value = value.reshape(batch, height // window, width // window, self.local_heads, window, window, self.head_dim)
        return value.permute(0, 3, 6, 1, 4, 2, 5).reshape(batch, self.local_heads, self.head_dim, height, width)

    def _nonlocal(self, value: Tensor) -> Tensor:
        batch, heads, head_dim, height, width = value.shape
        window = self.window_size
        windows = value.reshape(batch, heads, head_dim, height // window, window, width // window, window)
        # 每个窗口内偏移位置独立成组，在全部窗口之间计算注意力。
        return windows.permute(0, 4, 6, 1, 3, 5, 2).reshape(batch * window * window, heads, -1, head_dim)

    def _restore_nonlocal(self, value: Tensor, batch: int, height: int, width: int) -> Tensor:
        window = self.window_size
        value = value.reshape(batch, window, window, self.nonlocal_heads, height // window, width // window, self.head_dim)
        return value.permute(0, 3, 6, 4, 1, 5, 2).reshape(batch, self.nonlocal_heads, self.head_dim, height, width)

    def forward(self, feature: Tensor) -> Tensor:
        batch, channels, height, width = feature.shape
        window = self.window_size
        pad_h, pad_w = (-height) % window, (-width) % window
        padded = F.pad(feature, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else feature
        padded_h, padded_w = padded.shape[-2:]
        query = self.query(padded).reshape(batch, self.heads, self.head_dim, padded_h, padded_w)
        key, value = self.key_value(padded).reshape(batch, 2, self.heads, self.head_dim, padded_h, padded_w).unbind(1)

        local_query = self._local(query[:, :self.local_heads])
        local_key = self._local(key[:, :self.local_heads])
        local_value = self._local(value[:, :self.local_heads])
        local_attention = torch.softmax((local_query.float() @ local_key.float().transpose(-2, -1)) * self.scale, dim=-1).to(feature.dtype)
        local_output = self._restore_local(local_attention @ local_value, batch, padded_h, padded_w)

        outputs = [local_output]
        if self.nonlocal_heads:
            nonlocal_query = self._nonlocal(query[:, self.local_heads:])
            nonlocal_key = self._nonlocal(key[:, self.local_heads:])
            nonlocal_value = self._nonlocal(value[:, self.local_heads:])
            nonlocal_attention = torch.softmax((nonlocal_query.float() @ nonlocal_key.float().transpose(-2, -1)) * self.scale, dim=-1).to(feature.dtype)
            outputs.append(self._restore_nonlocal(nonlocal_attention @ nonlocal_value, batch, padded_h, padded_w))
        merged = torch.cat(outputs, dim=1).reshape(batch, channels, padded_h, padded_w)
        return self.output(merged)[..., :height, :width]

class HSTFeedForward(nn.Module):
    """HST 注意力后的局部卷积门控前馈模块。"""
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

class HalfShuffleTransformerBlock(nn.Module):
    """DAUHST 的来源式 HS-MSA 块；类名保持与当前模型结构一致。"""

    def __init__(self, channels: int):
        super().__init__()
        self.norm_attention = group_norm(channels)
        self.attention = HSTHybridAttention(channels)
        self.norm_ffn = group_norm(channels)
        self.ffn = HSTFeedForward(channels)
        self.has_local_msa = self.attention.local_heads > 0
        self.has_nonlocal_msa = self.attention.nonlocal_heads > 0

    def forward(self, feature: Tensor) -> Tensor:
        feature = feature + self.attention(self.norm_attention(feature))
        return feature + self.ffn(self.norm_ffn(feature))

class HSTPrior(nn.Module):
    """三尺度 HST：两级编码、瓶颈和两级解码，对应公开 `[1,1,1]` 配置。"""
    def __init__(self, bands: int = 121, dim: int = 48, depth: int = 1):
        super().__init__()
        self.scales = 3
        self.num_blocks = (depth, depth, depth)
        self.input = nn.Conv2d(bands + 1, dim, 3, padding=1)
        self.encoder0 = nn.Sequential(*[HalfShuffleTransformerBlock(dim) for _ in range(depth)])
        self.down0 = nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1)
        self.encoder1 = nn.Sequential(*[HalfShuffleTransformerBlock(dim * 2) for _ in range(depth)])
        self.down1 = nn.Conv2d(dim * 2, dim * 4, 4, stride=2, padding=1)
        self.bottleneck = nn.Sequential(*[HalfShuffleTransformerBlock(dim * 4) for _ in range(depth)])
        self.up1 = nn.ConvTranspose2d(dim * 4, dim * 2, 2, stride=2)
        self.fuse1 = nn.Conv2d(dim * 4, dim * 2, 1)
        self.decoder1 = nn.Sequential(*[HalfShuffleTransformerBlock(dim * 2) for _ in range(depth)])
        self.up0 = nn.ConvTranspose2d(dim * 2, dim, 2, stride=2)
        self.fuse0 = nn.Conv2d(dim * 2, dim, 1)
        self.decoder0 = nn.Sequential(*[HalfShuffleTransformerBlock(dim) for _ in range(depth)])
        self.output = nn.Conv2d(dim, bands, 3, padding=1)

    def forward(self, cube: Tensor, conditioning: Tensor | None = None) -> Tensor:
        height, width = cube.shape[-2:]
        pad_h, pad_w = (-height) % 4, (-width) % 4
        padded = F.pad(cube, (0, pad_w, 0, pad_h), mode="reflect") if pad_h or pad_w else cube
        if conditioning is None:
            conditioning = torch.zeros((cube.shape[0], 1, height, width), device=cube.device, dtype=cube.dtype)
        conditioning = F.pad(conditioning, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else conditioning
        e0 = self.encoder0(self.input(torch.cat((padded, conditioning), dim=1)))
        e1 = self.encoder1(self.down0(e0))
        feature = self.bottleneck(self.down1(e1))
        feature = self.decoder1(self.fuse1(torch.cat((self.up1(feature), e1), dim=1)))
        feature = self.decoder0(self.fuse0(torch.cat((self.up0(feature), e0), dim=1)))
        return (padded + self.output(feature))[..., :height, :width]


class ResidualBottleneck(nn.Module):
    """在不改变特征形状的前提下学习局部残差。"""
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

class SpectralAttention(nn.Module):
    """在压缩后的潜通道上计算光谱关系注意力。"""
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


class HyPaNet(nn.Module):
    """从测量与标定响应估计每阶段正的 HQS alpha 和近端条件 beta。"""
    def __init__(self, stages: int, dim: int):
        super().__init__()
        self.stages = stages
        self.net = nn.Sequential(
            nn.Conv2d(2, dim, 1), nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1), nn.ReLU(inplace=True),
            nn.Conv2d(dim, stages * 2, 1), nn.Softplus(),
        )

    def forward(self, measurement: Tensor, response: Tensor) -> tuple[Tensor, Tensor]:
        summary = torch.cat((measurement, response.mean(dim=1, keepdim=True)), dim=1)
        parameters = self.net(summary).flatten(1) + 1e-6
        return parameters[:, :self.stages], parameters[:, self.stages:]


class FullDAUHST(nn.Module):
    """为低分辨率潜空间注意力候选保留的 DAUHST 基础展开主干。"""
    def __init__(self, prior_factory=None):
        super().__init__()
        self.stages = STAGES
        self.hypanet = HyPaNet(STAGES, 64)
        factory = prior_factory or (lambda: HSTPrior(BANDS, BASE_CHANNELS, 1))
        self.priors = nn.ModuleList([factory() for _ in range(STAGES)])

    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """由 ``[B,1,H,W]`` 测量逐阶段恢复 ``[B,121,H,W]`` 光谱立方体。"""
        _check_inputs(measurement, calibrated_response, metadata)
        cube = physical_initial(measurement, calibrated_response, metadata)
        alphas, betas = self.hypanet(measurement, calibrated_response)
        outputs = []
        for stage, prior in enumerate(self.priors):
            updated = hqs_data_update(cube, measurement, calibrated_response, metadata, alphas[:, stage])
            condition = betas[:, stage:stage + 1, None, None].expand(-1, 1, *updated.shape[-2:])
            cube = prior(updated, condition)
            outputs.append(cube)
        return ReconstructionOutput(cube, outputs, diagnostics={"stage_count": STAGES, "data_update": "native_hqs", "hypanet_outputs": ("alpha", "beta")})

class HSTWithAttention(nn.Module):
    """完整 HST 之后追加候选注意力，不替换 DAUHST 母体。"""
    def __init__(self, attention_factory):
        super().__init__()
        self.hst = HSTPrior(BANDS, BASE_CHANNELS, 1)
        self.attention = attention_factory()
    def forward(self, cube: Tensor, conditioning: Tensor | None = None) -> Tensor:
        return self.attention(self.hst(cube, conditioning))


class LatentAttentionPrior(nn.Module):
    """把 121 波段投影到潜空间后注意，再投影回原波段。"""
    def __init__(self):
        super().__init__()
        self.input = nn.Conv2d(BANDS, LATENT_CHANNELS, 1)
        self.attention = SpectralAttention(LATENT_CHANNELS)
        self.blocks = nn.Sequential(ResidualBottleneck(LATENT_CHANNELS), ResidualBottleneck(LATENT_CHANNELS))
        self.output = nn.Conv2d(LATENT_CHANNELS, BANDS, 1)
    def forward(self, cube: Tensor) -> Tensor:
        return cube + self.output(self.blocks(self.attention(self.input(cube))))

class FullDAUHSTSALatent(FullDAUHST):
    """完整 DAUHST 母体加本文件定义的注意力模块。"""

    def __init__(self):
        super().__init__(lambda: HSTWithAttention(LatentAttentionPrior))


def build_model() -> FullDAUHSTSALatent:
    """建立在低分辨率潜特征上加入注意力的 DAUHST 候选。"""
    return FullDAUHSTSALatent()
