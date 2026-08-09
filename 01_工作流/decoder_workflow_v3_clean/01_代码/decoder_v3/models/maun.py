"""MAUN-Cal-Full：十九阶段 HQS/FISTA 展开，并用 CSFormer 作为学习先验。

输入和输出分别是 ``Y[B,1,H,W]``、``Phi[B,121,H,W]`` 与
``X_hat[B,121,H,W]``。每个阶段先做带动量的物理数据更新，再由 CSFormer 修正
光谱空间结构；HyPaNet 从当前 measurement 和响应预测阶段参数。

小白阅读顺序：CSFormer -> 动量更新 -> HyPaNet -> FullMAUN.forward。
十九阶段和所有模块属性决定 checkpoint 参数键，不能为了缩短代码而减少或改名。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import ReconstructionOutput, SystemMetadata, hqs_data_update, physical_initial
from .common import _check_inputs

MODEL_NAME = "maun_cal_full"
BANDS = 121
STAGES = 19
BASE_CHANNELS = 40   # 三个空间尺度都保持 40 个内部特征通道。
WINDOW_SIZE = 8


def group_norm(channels: int) -> nn.GroupNorm:
    """为指定通道数建立适合 micro batch 的 GroupNorm。"""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)

class HSTFeedForward(nn.Module):
    """使用深度卷积补充局部信息的门控前馈块。"""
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

class CrossStageWindowAttention(nn.Module):
    """MAUN CS-MSA：同一查询分别读取当前特征和上一阶段相位特征。"""

    def __init__(self, channels: int, window_size: int = WINDOW_SIZE):
        super().__init__()
        self.window_size = window_size
        self.scale = channels ** -0.5
        self.query = nn.Conv2d(channels, channels, 1, bias=False)
        self.current_key_value = nn.Conv2d(channels, 2 * channels, 1, bias=False)
        self.memory_key_value = nn.Conv2d(channels, 2 * channels, 1, bias=False)
        self.value_fusion = nn.Conv2d(2 * channels, channels, 1, bias=False)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def _windows(self, value: Tensor) -> Tensor:
        batch, channels, height, width = value.shape
        window = self.window_size
        return value.reshape(batch, channels, height // window, window, width // window, window).permute(0, 2, 4, 3, 5, 1).reshape(-1, window * window, channels)

    def _restore(self, value: Tensor, batch: int, height: int, width: int) -> Tensor:
        window = self.window_size
        return value.reshape(batch, height // window, width // window, window, window, -1).permute(0, 5, 1, 3, 2, 4).reshape(batch, -1, height, width)

    def forward(self, feature: Tensor, memory: Tensor) -> Tensor:
        batch, _, height, width = feature.shape
        window = self.window_size
        pad_h, pad_w = (-height) % window, (-width) % window
        feature = F.pad(feature, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else feature
        memory = F.pad(memory, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else memory
        padded_h, padded_w = feature.shape[-2:]
        query = self._windows(self.query(feature))
        current_key, current_value = (self._windows(item) for item in self.current_key_value(feature).chunk(2, dim=1))
        memory_key, memory_value = (self._windows(item) for item in self.memory_key_value(memory).chunk(2, dim=1))
        current_attention = torch.softmax((query.float() @ current_key.float().transpose(-2, -1)) * self.scale, dim=-1).to(feature.dtype)
        memory_attention = torch.softmax((query.float() @ memory_key.float().transpose(-2, -1)) * self.scale, dim=-1).to(feature.dtype)
        current_output = self._restore(current_attention @ current_value, batch, padded_h, padded_w)
        memory_output = self._restore(memory_attention @ memory_value, batch, padded_h, padded_w)
        fused = self.value_fusion(torch.cat((current_output, memory_output), dim=1))
        return self.output(fused)[..., :height, :width]

class CSFormerBlock(nn.Module):
    """联合当前特征与跨阶段记忆的 CSFormer 基本块。"""
    def __init__(self, channels: int):
        super().__init__()
        self.norm_current = group_norm(channels)
        self.norm_memory = group_norm(channels)
        self.cross_stage_attention = CrossStageWindowAttention(channels)
        self.norm_ffn = group_norm(channels)
        self.ffn = HSTFeedForward(channels)

    def forward(self, feature: Tensor, memory: Tensor | None) -> tuple[Tensor, Tensor]:
        memory = feature if memory is None else memory
        feature = feature + self.cross_stage_attention(self.norm_current(feature), self.norm_memory(memory))
        feature = feature + self.ffn(self.norm_ffn(feature))
        return feature, feature

class CSFormerPrior(nn.Module):
    """三尺度跨阶段 CSFormer，对当前相位与上一相位同时编码。"""
    def __init__(self, bands: int = 121, dim: int = 40):
        super().__init__()
        self.scales = 3
        self.input = nn.Conv2d(bands, dim, 3, padding=1)
        self.cross_input = nn.Conv2d(bands, dim, 3, padding=1)
        self.down_current0 = nn.Conv2d(dim, dim, 4, stride=2, padding=1)
        self.down_current1 = nn.Conv2d(dim, dim, 4, stride=2, padding=1)
        self.down_cross0 = nn.Conv2d(dim, dim, 4, stride=2, padding=1)
        self.down_cross1 = nn.Conv2d(dim, dim, 4, stride=2, padding=1)
        self.coarse = CSFormerBlock(dim)
        self.up1 = nn.ConvTranspose2d(dim, dim, 2, stride=2)
        self.fuse1 = nn.Conv2d(dim * 2, dim, 1)
        self.middle = CSFormerBlock(dim)
        self.up0 = nn.ConvTranspose2d(dim, dim, 2, stride=2)
        self.fuse0 = nn.Conv2d(dim * 2, dim, 1)
        self.fine = CSFormerBlock(dim)
        self.output = nn.Conv2d(dim, bands, 3, padding=1)

    def forward(self, current: Tensor, cross_phase: Tensor) -> Tensor:
        c0, p0 = self.input(current), self.cross_input(cross_phase)
        c1, p1 = self.down_current0(c0), self.down_cross0(p0)
        c2, p2 = self.down_current1(c1), self.down_cross1(p1)
        coarse, _ = self.coarse(c2, p2)
        middle, _ = self.middle(self.fuse1(torch.cat((self.up1(coarse), c1), dim=1)), p1)
        fine, _ = self.fine(self.fuse0(torch.cat((self.up0(middle), c0), dim=1)), p0)
        return current + self.output(fine)

class ChannelAttentionMomentum(nn.Module):
    """根据阶段特征学习 FISTA 风格的通道动量融合。"""
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(8, channels // 4)
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, channels, 1), nn.Sigmoid())
        self.refine = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1))
    def forward(self, difference: Tensor) -> Tensor:
        refined = self.refine(difference)
        return refined * self.attention(refined)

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


class FullMAUN(nn.Module):
    """包含 19 个物理展开阶段的基础 MAUN。

    网络从固定响应计算物理初值，再利用跨阶段特征恢复 ``[B,121,H,W]``。阶段数、
    通道数或模块属性名的变化都会影响算法和 checkpoint，不应作为注释整理改动。
    """
    def __init__(self):
        super().__init__()
        self.stages = STAGES
        self.hypanet = HyPaNet(STAGES, 64)
        self.csformer = nn.ModuleList([CSFormerPrior(BANDS, BASE_CHANNELS) for _ in range(STAGES)])
        self.momentum = nn.ModuleList([ChannelAttentionMomentum(BANDS) for _ in range(STAGES - 1)])

    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """对单通道测量执行 19 次数据一致性与多尺度先验更新。"""
        _check_inputs(measurement, calibrated_response, metadata)
        cube = physical_initial(measurement, calibrated_response, metadata)
        start, previous_output, cross_phase, outputs = cube, cube, cube, []
        # 当前 MAUN 只使用 alpha；HyPaNet 的第二组输出不参与本模型计算。
        alphas, _ = self.hypanet(measurement, calibrated_response)
        for stage in range(STAGES):
            updated = hqs_data_update(start, measurement, calibrated_response, metadata, alphas[:, stage])
            next_cross_phase = updated
            cube = self.csformer[stage](updated, cross_phase)
            outputs.append(cube)
            if stage < STAGES - 1:
                start = cube + self.momentum[stage](cube - previous_output)
                previous_output, cross_phase = cube, next_cross_phase
        return ReconstructionOutput(cube, outputs, diagnostics={"stage_count": STAGES, "data_update": "native_hqs", "fista": True, "csformer_scales": 3})


def build_model() -> FullMAUN:
    """建立基础 MAUN，供统一模型工厂使用。"""
    return FullMAUN()
