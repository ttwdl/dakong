"""HerosNet-Cal-Full：八阶段动态梯度下降与高频引导恢复网络。

measurement 是 ``[B,1,H,W]``，固定标定响应和输出都是 121 通道。DGDM 预测
有界数据步，伴随算子把单通道测量残差送回 121 波段；恢复子网、HFIM 与 SAM
再学习纹理和光谱先验。

阅读顺序：DGDM -> RecoverySubnet/HFIM -> SAM -> FullHerosNet.forward。
八个阶段输出还被训练损失使用，因此不要删减 ``stage_outputs`` 或改变阶段顺序。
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
)
from .common import _check_inputs

MODEL_NAME = "herosnet_cal_full"
BANDS = 121
STAGES = 8
BASE_CHANNELS = 32
BOTTLENECK_BLOCKS = 16


class DGDM(nn.Module):
    """HerosNet 动态梯度下降：阶段静态项加当前重建的通道注意力项。"""

    def __init__(self, stages: int):
        super().__init__()
        self.stages = stages
        self.static_step_logits = nn.Parameter(torch.full((stages, 1, 1, 1), -2.0))
        hidden = 121 // 4
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(121, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 121, 1, bias=False),
            nn.Sigmoid(),
        )
        self.dynamic_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, cube: Tensor, stage: int) -> Tensor:
        if not 0 <= stage < self.stages:
            raise IndexError("DGDM stage 超出范围")
        dynamic = self.dynamic_scale * (2.0 * self.channel_attention(cube) - 1.0)
        return self.static_step_logits[stage][None] + dynamic


class HerosResidualBlock(nn.Module):
    """来源 Recovery Subnet 的两组双卷积残差，共四个 3x3 卷积。"""

    def __init__(self, channels: int):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, feature: Tensor) -> Tensor:
        feature = feature + self.block1(feature)
        return feature + self.block2(feature)


class HerosEncoding(nn.Module):
    """把当前重建编码为多尺度特征，供恢复子网使用。"""
    def __init__(self):
        super().__init__()
        widths = (32, 64, 64, 128, 128)
        self.levels = nn.ModuleList()
        previous = 32
        for width in widths:
            self.levels.append(nn.Sequential(
                nn.Conv2d(previous, width, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            ))
            previous = width
        self.bottleneck_residuals = nn.Sequential(*(HerosResidualBlock(128) for _ in range(BOTTLENECK_BLOCKS)))
    def forward(self, feature: Tensor) -> list[Tensor]:
        outputs = []
        for index, level in enumerate(self.levels):
            feature = level(feature if index == 0 else F.avg_pool2d(feature, 2))
            outputs.append(feature)
        outputs[-1] = self.bottleneck_residuals(outputs[-1])
        return outputs


class HerosDecoding(nn.Module):
    """融合编码特征和历史状态并逐级恢复空间分辨率。"""
    def __init__(self):
        super().__init__()
        self.fusions = nn.ModuleList([
            nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(192, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 32, 3, padding=1)),
        ])
    def forward(self, encoded: list[Tensor]) -> Tensor:
        feature = encoded[-1]
        for fusion, skip in zip(self.fusions, reversed(encoded[:-1])):
            feature = fusion(torch.cat((F.interpolate(feature, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), dim=1))
        return feature


class SupervisedAttentionModule(nn.Module):
    """生成阶段重建并用其注意力调制传给下一阶段的特征。"""
    def __init__(self):
        super().__init__()
        self.feature = nn.Conv2d(32, 32, 3, padding=1)
        self.image = nn.Conv2d(32, 121, 3, padding=1)
        self.gate = nn.Conv2d(121, 32, 3, padding=1)
    def forward(self, feature: Tensor, image: Tensor) -> tuple[Tensor, Tensor]:
        reconstructed = image + self.image(feature)
        hidden = self.feature(feature) * torch.sigmoid(self.gate(reconstructed)) + feature
        return hidden, reconstructed


class RecoverySubnet(nn.Module):
    """HerosNet 各阶段共享的编码、解码与监督注意力恢复子网。"""
    def __init__(self):
        super().__init__()
        self.encoding = HerosEncoding()
        self.decoding = HerosDecoding()

    def forward(self, feature: Tensor) -> Tensor:
        return self.decoding(self.encoding(feature))


class FullHerosNet(nn.Module):
    """使用跨阶段隐藏状态的完整 HerosNet 物理展开模型。

    输入形状遵循统一物理接口，输出 ``[B,121,H,W]`` 及阶段结果；后两个阶段还
    受训练入口的辅助幅值监督。修改隐藏状态连接会改变模型行为和 checkpoint。
    """
    def __init__(self):
        super().__init__()
        self.stages = STAGES
        self.dgdm = DGDM(STAGES)
        self.feature_input = nn.Conv2d(121, 32, 3, padding=1)
        self.hfim = nn.ModuleList([
            nn.Identity() if stage == 0 else nn.Conv2d(32 * (stage + 1), 32, 1)
            for stage in range(STAGES)
        ])
        self.recovery_subnet = RecoverySubnet()
        self.supervised_attention = nn.ModuleList([SupervisedAttentionModule() for _ in range(STAGES)])
        # 来源结构最后一阶段只消费 SAM 的重建图，hidden 不再进入后续阶段。
        for terminal in (self.supervised_attention[-1].feature, self.supervised_attention[-1].gate):
            for parameter in terminal.parameters():
                parameter.requires_grad_(False)

    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """从物理初值出发，在数据一致性更新间传递并融合隐藏特征。"""
        _check_inputs(measurement, calibrated_response, metadata)
        cube = physical_initial(measurement, calibrated_response, metadata)
        x0 = cube
        hidden_history, outputs = [], []
        for stage in range(STAGES):
            step = bounded_step(self.dgdm(cube, stage), calibrated_response, metadata, per_pixel=True)
            updated = cube - step * adjoint_operator(forward_operator(cube, calibrated_response, metadata) - measurement, calibrated_response, metadata)
            current_feature = self.feature_input(updated)
            fused = self.hfim[stage](current_feature if stage == 0 else torch.cat((*hidden_history, current_feature), dim=1))
            enhanced = self.recovery_subnet(fused)
            hidden, cube = self.supervised_attention[stage](enhanced, x0)
            hidden_history.append(hidden)
            outputs.append(cube)
        return ReconstructionOutput(cube, outputs, diagnostics={
            "stage_count": STAGES,
            "dgdm_channel_dependent": True,
            "dgdm_dynamic_source": "current_cube_channel_attention",
            "hfim_receives_x0": "through_stage_supervised_attention",
            "shared_recovery_subnet": True,
            "recovery_bottleneck_residual_blocks": BOTTLENECK_BLOCKS,
            "terminal_unused_hidden_branch_not_trainable": True,
            "per_pixel_lipschitz": True,
            "intermediate_supervision_indices": (5, 6),
        })


def build_model() -> FullHerosNet:
    """建立默认 HerosNet，供统一模型工厂调用。"""
    return FullHerosNet()
