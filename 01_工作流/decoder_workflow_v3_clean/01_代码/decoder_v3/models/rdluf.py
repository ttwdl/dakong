"""RDLUF-Cal-Full：九阶段可学习数据步与 MixS2 先验，并保留跨阶段历史信息。

输入为 ``Y[B,1,H,W]`` 与固定响应 ``Phi[B,121,H,W]``，输出为
``X_hat[B,121,H,W]``。RDLGD 负责让结果重新解释 measurement，MixS2 负责学习
空间与光谱结构，历史交互把上一阶段特征传给下一阶段。

阅读顺序：MixS2 小块 -> RDLGD -> 历史交互 -> FullRDLUF.forward 九阶段循环。
不要改 ``data_steps``、``priors`` 或历史模块的注册名称和顺序；这些名称直接进入
checkpoint。当前文件只增加解释，没有改变计算。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import (
    ReconstructionOutput,
    SystemMetadata,
    adjoint_operator,
    bounded_step,
    forward_operator,
    physical_initial,
    project_response,
)
from .common import _check_inputs

MODEL_NAME = "rdluf_cal_full"
BANDS = 121
STAGES = 9
BASE_CHANNELS = 48   # 内部特征数，不是 48 个真实波长。
RESPONSE_LIMIT = 0.05  # 响应相对修正限制为正负 5%。


def group_norm(channels: int) -> nn.GroupNorm:
    """为指定通道数建立适合 micro batch 的 GroupNorm。"""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)

class HSTFeedForward(nn.Module):
    """使用深度卷积混合局部信息的门控前馈块。"""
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

class MixS2SpatialInception(nn.Module):
    """以多种空间卷积感受野提取局部结构特征。"""
    def __init__(self, channels: int, expansion: int = 2):
        super().__init__()
        output = channels * expansion
        quarter = output // 4
        sixth = max(1, output // 6)
        self.norm = group_norm(channels)
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, quarter, 1, bias=False),
            nn.Sequential(
                nn.Conv2d(channels, sixth, 1, bias=False), nn.GELU(),
                nn.Conv2d(sixth, sixth, 3, padding=1, groups=sixth, bias=False), nn.GELU(),
                nn.Conv2d(sixth, quarter, 1, bias=False),
            ),
            nn.Sequential(
                nn.Conv2d(channels, sixth, 1, bias=False), nn.GELU(),
                nn.Conv2d(sixth, sixth, 3, padding=1, groups=sixth, bias=False), nn.GELU(),
                nn.Conv2d(sixth, quarter, 1, bias=False), nn.GELU(),
                nn.Conv2d(quarter, quarter, 3, padding=1, groups=quarter, bias=False), nn.GELU(),
                nn.Conv2d(quarter, quarter, 1, bias=False),
            ),
            nn.Sequential(nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False), nn.Conv2d(channels, quarter, 1, bias=False)),
        ])

    def forward(self, feature: Tensor) -> Tensor:
        normalized = self.norm(feature)
        return torch.cat(tuple(branch(normalized) for branch in self.branches), dim=1)

class MixS2SpectralBranch(nn.Module):
    """在通道维混合光谱相关信息的 MixS2 分支。"""
    def __init__(self, channels: int, heads: int):
        super().__init__()
        while channels % heads:
            heads -= 1
        self.heads = heads
        self.norm = group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.depthwise = nn.Conv2d(3 * channels, 3 * channels, 3, padding=1, groups=3 * channels, bias=False)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, feature: Tensor, spatial_interaction: Tensor) -> Tensor:
        batch, channels, height, width = feature.shape
        query, key, value = self.depthwise(self.qkv(self.norm(feature))).chunk(3, dim=1)
        query, key, value = (item * spatial_interaction for item in (query, key, value))

        def split(item: Tensor) -> Tensor:
            return item.reshape(batch, self.heads, channels // self.heads, height * width)

        query, key, value = split(query), split(key), split(value)
        query, key = F.normalize(query, dim=-1), F.normalize(key, dim=-1)
        attention = torch.softmax((query.float() @ key.float().transpose(-2, -1)) * self.temperature.float(), dim=-1).to(feature.dtype)
        return self.output((attention @ value).reshape(batch, channels, height, width))

class MixS2Block(nn.Module):
    """来源式 MixS2：空间 Inception、光谱注意力及双向交互。"""

    def __init__(self, channels: int):
        super().__init__()
        expanded = channels * 2
        self.spatial_branch = MixS2SpatialInception(channels)
        self.spatial_to_spectral = nn.Conv2d(expanded, 1, 1, bias=False)
        self.spectral_branch = MixS2SpectralBranch(channels, heads=max(1, channels // 48))
        hidden = max(1, channels // 8)
        self.spectral_to_spatial = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, expanded, 1, bias=False),
        )
        self.spatial_output = nn.Conv2d(expanded, channels, 1, bias=False)
        self.ffn = HSTFeedForward(channels)
        self.norm_ffn = group_norm(channels)

    def forward(self, feature: Tensor) -> Tensor:
        spatial = self.spatial_branch(feature)
        spatial_interaction = self.spatial_to_spectral(spatial)
        spectral = self.spectral_branch(feature, spatial_interaction)
        spectral_interaction = torch.sigmoid(self.spectral_to_spatial(F.adaptive_avg_pool2d(spectral, 1)))
        spatial = self.spatial_output(F.gelu(spatial) * spectral_interaction)
        mixed = feature + spatial + feature + spectral
        return mixed + self.ffn(self.norm_ffn(mixed))

class MixS2StageInteraction(nn.Module):
    """融合当前阶段和历史阶段的多尺度特征。"""
    def __init__(self, channels: int):
        super().__init__()
        self.previous_encoder = nn.Conv2d(channels, channels, 1, bias=False)
        self.previous_decoder = nn.Conv2d(channels, channels, 1, bias=False)
        self.phi = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.gamma = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)

    def forward(self, feature: Tensor, previous_encoder: Tensor, previous_decoder: Tensor) -> Tensor:
        state = F.leaky_relu(self.previous_encoder(previous_encoder) + self.previous_decoder(previous_decoder), 0.1)
        return torch.sigmoid(self.phi(state)) * feature + self.gamma(state)

class MixS2UNetPrior(nn.Module):
    """完整五位置 MixS2 U 形近端：编码2、瓶颈1、解码2。"""
    def __init__(self, bands: int = 121, dim: int = 48):
        super().__init__()
        self.mixs2_positions = 5
        self.input = nn.Conv2d(bands, dim, 1)
        self.encoder0 = MixS2Block(dim)
        self.down0 = nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1)
        self.encoder1 = MixS2Block(dim * 2)
        self.down1 = nn.Conv2d(dim * 2, dim * 4, 4, stride=2, padding=1)
        self.bottleneck = MixS2Block(dim * 4)
        self.stage_interactions = nn.ModuleList([
            MixS2StageInteraction(dim),
            MixS2StageInteraction(dim * 2),
            MixS2StageInteraction(dim * 4),
            MixS2StageInteraction(dim * 2),
            MixS2StageInteraction(dim),
        ])
        self.interaction0 = nn.Sequential(nn.Conv2d(dim * 7, dim, 1), nn.GELU(), nn.Conv2d(dim, dim, 3, padding=1))
        self.interaction1 = nn.Sequential(nn.Conv2d(dim * 7, dim * 2, 1), nn.GELU(), nn.Conv2d(dim * 2, dim * 2, 3, padding=1))
        self.up1 = nn.ConvTranspose2d(dim * 4, dim * 2, 2, stride=2)
        self.fuse1 = nn.Conv2d(dim * 4, dim * 2, 1)
        self.decoder1 = MixS2Block(dim * 2)
        self.up0 = nn.ConvTranspose2d(dim * 2, dim, 2, stride=2)
        self.fuse0 = nn.Conv2d(dim * 2, dim, 1)
        self.decoder0 = MixS2Block(dim)
        self.output = nn.Conv2d(dim, bands, 1)

    def forward(self, cube: Tensor, history: tuple[Tensor, ...] | None = None) -> tuple[Tensor, tuple[Tensor, ...]]:
        e0 = self.encoder0(self.input(cube))
        if history is not None:
            e0 = self.stage_interactions[0](e0, history[0], history[4])
        e1 = self.encoder1(self.down0(e0))
        if history is not None:
            e1 = self.stage_interactions[1](e1, history[1], history[3])
        bottleneck = self.bottleneck(self.down1(e1))
        if history is not None:
            bottleneck = self.stage_interactions[2](bottleneck, history[2], history[2])

        e0_down = F.interpolate(e0, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        e1_up = F.interpolate(e1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        bottleneck_up1 = F.interpolate(bottleneck, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        bottleneck_up0 = F.interpolate(bottleneck, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        e0_cross = self.interaction0(torch.cat((e0, e1_up, bottleneck_up0), dim=1))
        e1_cross = self.interaction1(torch.cat((e0_down, e1, bottleneck_up1), dim=1))

        d1 = self.decoder1(self.fuse1(torch.cat((self.up1(bottleneck), e1_cross), dim=1)))
        if history is not None:
            d1 = self.stage_interactions[3](d1, history[1], history[3])
        d0 = self.decoder0(self.fuse0(torch.cat((self.up0(d1), e0_cross), dim=1)))
        if history is not None:
            d0 = self.stage_interactions[4](d0, history[0], history[4])
        return cube + self.output(d0), (e0, e1, bottleneck, d1, d0)


class RDLGD(nn.Module):
    """RDLUF 的退化矩阵残差学习与显式数据梯度步。"""

    def __init__(self):
        super().__init__()
        self.degradation_residual = nn.Sequential(
            nn.Conv2d(122, 121, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(121, 121, 3, padding=1, groups=121, bias=False),
            nn.Conv2d(121, 121, 1),
        )
        self.step_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        measurement: Tensor,
        cube: Tensor,
        response: Tensor,
        metadata: SystemMetadata,
    ) -> tuple[Tensor, Tensor]:
        relative = RESPONSE_LIMIT * torch.tanh(self.degradation_residual(torch.cat((measurement, response), dim=1)))
        learned_response = project_response(response + response.abs() * relative, metadata.response_bounds)
        step = bounded_step(self.step_logit, learned_response, metadata)
        residual = forward_operator(cube, learned_response, metadata) - measurement
        return cube - step * adjoint_operator(residual, learned_response, metadata), learned_response


class FullRDLUF(nn.Module):
    """使用历史特征传播的完整 RDLUF 物理展开网络。

    输入为单通道 measurement 与逐像素 121 波段响应，输出最终重建和所有阶段
    结果。第一阶段没有历史输入属于算法设计，不是缺失数据。
    """
    def __init__(self):
        super().__init__()
        self.stages = STAGES
        self.data_steps = nn.ModuleList([RDLGD() for _ in range(STAGES)])
        self.priors = nn.ModuleList([MixS2UNetPrior(BANDS, BASE_CHANNELS) for _ in range(STAGES)])
        for parameter in self.priors[0].stage_interactions.parameters():
            parameter.requires_grad_(False)

    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """从物理初值开始，逐阶段执行数据更新和历史特征引导的先验恢复。"""
        # 第 1 步：检查输入并生成 121 通道物理初值。
        _check_inputs(measurement, calibrated_response, metadata)
        cube = physical_initial(measurement, calibrated_response, metadata)
        history = None
        outputs = []
        for stage in range(STAGES):
            # 第 2 步：小幅修正响应，再执行一次显式测量梯度更新。
            cube, learned_response = self.data_steps[stage](measurement, cube, calibrated_response, metadata)
            # 第 3 步：MixS2 清理空间/光谱误差并传递五尺度历史。
            cube, history = self.priors[stage](cube, history)
            outputs.append(cube)
        return ReconstructionOutput(cube, outputs, diagnostics={"stage_count": STAGES, "rdlgd": True, "mixs2": True, "history_feedback": True, "last_learned_operator": learned_response})


def build_model() -> FullRDLUF:
    """建立默认 RDLUF，供统一模型工厂调用。"""
    return FullRDLUF()
