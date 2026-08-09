"""MAUN-X 去噪特征记忆：当前物理结果读取上一阶段三尺度去噪特征。

这两个模型与 exp005 的 5/7 阶段论文结构对照保持相同的物理更新、48 个内部
通道、FISTA 动量、阶段数和最终监督边界。唯一需要研究的结构变化是：

* exp005：第 t 阶段重新编码上一阶段物理更新结果 X_{t-1}；
* 本文件：第 t 阶段直接读取上一阶段去噪器隐藏特征 H_{t-1}。

固定符号：X_t 是物理更新结果，Z_t 是去噪结果，H_t 是去噪器三尺度隐藏特征。
输入 measurement 为 ``[B,1,H,W]``，响应和所有 X/Z 均为
``[B,121,H,W]``。隐藏特征通道数为 48，空间尺寸依次为 H、H/2、H/4。
"""

from __future__ import annotations

from typing import TypeAlias

import torch
from torch import Tensor, nn

from ..imaging_physics import (
    ReconstructionOutput,
    SystemMetadata,
    hqs_data_update,
    physical_initial,
)
from .common import _check_inputs
from .maun import CSFormerBlock, ChannelAttentionMomentum, HyPaNet
from .maun_x import BASE_CHANNELS, BANDS


FIVE_STAGE_MODEL_NAME = "maun_x_5stage_denoiser_feature_memory"
SEVEN_STAGE_MODEL_NAME = "maun_x_7stage_denoiser_feature_memory"

# 顺序固定为“细、中、粗”，避免调用处依赖不直观的数字下标。
DenoiserFeaturePyramid: TypeAlias = tuple[Tensor, Tensor, Tensor]


class DenoiserFeatureMemoryPrior(nn.Module):
    """用上一阶段同尺度去噪特征作为 Memory K/V 的三尺度先验。

    当前阶段物理结果 ``X_t`` 先编码为 ``current_fine/middle/coarse``。
    从第二阶段开始，三个 CSFormerBlock 分别读取上一阶段返回的
    ``previous_fine/middle/coarse``。CSFormerBlock 已含 GroupNorm 和独立的
    ``memory_key_value`` 1x1 投影，因此不直接把两个阶段的通道硬相加。

    第一阶段还不存在上一阶段去噪特征，传入 ``None``；CSFormerBlock 会退化为
    当前特征自注意力。这样不额外虚构一个“第零阶段去噪隐藏特征”。
    """

    def __init__(self, bands: int = BANDS, channels: int = BASE_CHANNELS):
        super().__init__()
        self.input = nn.Conv2d(bands, channels, 3, padding=1)
        self.down_current0 = nn.Conv2d(channels, channels, 4, stride=2, padding=1)
        self.down_current1 = nn.Conv2d(channels, channels, 4, stride=2, padding=1)
        self.coarse = CSFormerBlock(channels)
        self.up1 = nn.ConvTranspose2d(channels, channels, 2, stride=2)
        self.fuse1 = nn.Conv2d(channels * 2, channels, 1)
        self.middle = CSFormerBlock(channels)
        self.up0 = nn.ConvTranspose2d(channels, channels, 2, stride=2)
        self.fuse0 = nn.Conv2d(channels * 2, channels, 1)
        self.fine = CSFormerBlock(channels)
        self.output = nn.Conv2d(channels, bands, 3, padding=1)

    def forward(
        self,
        physical_cube: Tensor,
        previous_features: DenoiserFeaturePyramid | None,
    ) -> tuple[Tensor, DenoiserFeaturePyramid]:
        """由当前 ``X_t`` 和上一阶段 ``H_{t-1}`` 得到 ``Z_t``、``H_t``。"""

        previous_fine: Tensor | None
        previous_middle: Tensor | None
        previous_coarse: Tensor | None
        if previous_features is None:
            previous_fine = previous_middle = previous_coarse = None
        else:
            previous_fine, previous_middle, previous_coarse = previous_features

        # 当前物理结果只编码一次；不再重复编码上一阶段的 121 波段物理结果。
        current_fine = self.input(physical_cube)
        current_middle = self.down_current0(current_fine)
        current_coarse = self.down_current1(current_middle)

        # 三个尺度一一对应：粗对粗、中对中、细对细，不进行跨尺寸硬拼接。
        denoised_coarse, _ = self.coarse(current_coarse, previous_coarse)
        middle_input = self.fuse1(
            torch.cat((self.up1(denoised_coarse), current_middle), dim=1)
        )
        denoised_middle, _ = self.middle(middle_input, previous_middle)
        fine_input = self.fuse0(
            torch.cat((self.up0(denoised_middle), current_fine), dim=1)
        )
        denoised_fine, _ = self.fine(fine_input, previous_fine)

        # 去噪器只预测修正量，Z_t = X_t + R_t，保留物理更新主干。
        denoised_cube = physical_cube + self.output(denoised_fine)
        current_features = (denoised_fine, denoised_middle, denoised_coarse)
        return denoised_cube, current_features


class FullMAUNXDenoiserFeatureMemory(nn.Module):
    """可配置阶段数的“当前 X_t + 上一阶段 H_{t-1}”展开网络。"""

    def __init__(self, stages: int):
        super().__init__()
        if stages < 2:
            raise ValueError("去噪特征记忆 MAUN-X 至少需要2个阶段")
        self.use_late_stage_auxiliary = False
        self.stages = int(stages)
        self.hypanet = HyPaNet(self.stages, 64)
        self.csformer = nn.ModuleList(
            [DenoiserFeatureMemoryPrior(BANDS, BASE_CHANNELS) for _ in range(self.stages)]
        )
        self.momentum = nn.ModuleList(
            [ChannelAttentionMomentum(BANDS) for _ in range(self.stages - 1)]
        )

    def forward(
        self,
        measurement: Tensor,
        calibrated_response: Tensor,
        metadata: SystemMetadata,
    ) -> ReconstructionOutput:
        """依次执行物理更新、同尺度隐藏记忆去噪和 FISTA 动量。"""

        _check_inputs(measurement, calibrated_response, metadata)
        initial = physical_initial(measurement, calibrated_response, metadata)
        start = initial
        previous_output = initial
        previous_features: DenoiserFeaturePyramid | None = None
        outputs: list[Tensor] = []
        alphas, _ = self.hypanet(measurement, calibrated_response)

        for stage in range(self.stages):
            # X_t：本阶段由 Y、Phi 和上一阶段 Z 约束得到的物理更新结果。
            physical_cube = hqs_data_update(
                start,
                measurement,
                calibrated_response,
                metadata,
                alphas[:, stage],
            )

            # Z_t、H_t：当前 X_t 读取上一阶段 H_{t-1} 后得到的去噪结果和记忆。
            denoised_cube, current_features = self.csformer[stage](
                physical_cube,
                previous_features,
            )
            outputs.append(denoised_cube)

            if stage < self.stages - 1:
                # 下一阶段的物理输入仍由去噪结果和 FISTA 动量产生，没有绕开物理更新。
                start = denoised_cube + self.momentum[stage](
                    denoised_cube - previous_output
                )
                previous_output = denoised_cube
                previous_features = current_features

        return ReconstructionOutput(
            denoised_cube,
            outputs,
            diagnostics={
                "stage_count": self.stages,
                "data_update": "native_hqs",
                "fista": True,
                "csformer_scales": 3,
                "latent_attention": False,
                "late_stage_auxiliary": False,
                "cross_stage_memory": "previous_denoiser_features",
                "memory_scales": ("fine", "middle", "coarse"),
            },
        )


class FullMAUNX5StageDenoiserFeatureMemory(FullMAUNXDenoiserFeatureMemory):
    """5阶段新模型，对应 exp005 的5阶段论文结构对照。"""

    def __init__(self):
        super().__init__(5)


class FullMAUNX7StageDenoiserFeatureMemory(FullMAUNXDenoiserFeatureMemory):
    """7阶段新模型，对应 exp005 的7阶段论文结构对照。"""

    def __init__(self):
        super().__init__(7)


def build_five_stage_denoiser_feature_memory() -> FullMAUNX5StageDenoiserFeatureMemory:
    """建立5阶段“当前物理结果 + 上一阶段去噪隐藏特征”模型。"""

    return FullMAUNX5StageDenoiserFeatureMemory()


def build_seven_stage_denoiser_feature_memory() -> FullMAUNX7StageDenoiserFeatureMemory:
    """建立7阶段“当前物理结果 + 上一阶段去噪隐藏特征”模型。"""

    return FullMAUNX7StageDenoiserFeatureMemory()
