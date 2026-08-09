"""MAUN-X-Phi：无动量、三尺度 U-Net 去噪记忆与标定条件注意力。

固定符号：``X_t`` 是第 t 阶段 HQS 物理更新结果，``Z_t`` 是 U-Net 去噪结果，
``H_t`` 是去噪器 fine/middle/coarse 三尺度隐藏特征。严格递推为：

``X_t = HQS(Z_{t-1}, Y, Phi_cal, alpha_t)``
``Z_t, H_t = D_t(X_t, H_{t-1}, Phi_cal)``

图像编码器仅使用普通卷积和下采样。Phi 条件空间注意力位于 coarse 瓶颈以及
middle/fine 解码块；coarse 处另用 Phi 条件潜通道注意力。模型不包含动量模块，
也不把 48 个潜通道解释成 121 个真实波长。
"""

from __future__ import annotations

from typing import TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import (
    ReconstructionOutput,
    SystemMetadata,
    hqs_data_update,
    physical_initial,
)
from .common import _check_inputs
from .maun import HSTFeedForward, HyPaNet, group_norm
from .maun_x import BASE_CHANNELS, BANDS


FIVE_STAGE_MODEL_NAME = "maun_x_5stage_phi_unet_memory_no_momentum"
SEVEN_STAGE_MODEL_NAME = "maun_x_7stage_phi_unet_memory_no_momentum"
WINDOW_SIZE = 8

# 顺序固定为“细、中、粗”。这些张量都是当前阶段完成对应去噪块后的隐藏特征。
DenoiserFeaturePyramid: TypeAlias = tuple[Tensor, Tensor, Tensor]
CalibrationConditionPyramid: TypeAlias = tuple[Tensor, Tensor, Tensor]


class CalibrationConditionEncoder(nn.Module):
    """把每像素 121 点标定曲线编码成 fine/middle/coarse 三尺度条件。"""

    def __init__(self, bands: int = BANDS, channels: int = BASE_CHANNELS):
        super().__init__()
        # 1x1 卷积只处理同一像素内部的 121 点曲线，不混合相邻像素。
        self.fine = nn.Sequential(
            nn.Conv2d(bands, channels, 1, bias=False),
            group_norm(channels),
            nn.GELU(),
        )
        # 条件金字塔与图像 U-Net 的两个低分辨率尺度严格对齐。
        self.middle = nn.Sequential(
            nn.Conv2d(channels, channels, 4, stride=2, padding=1, bias=False),
            group_norm(channels),
            nn.GELU(),
        )
        self.coarse = nn.Sequential(
            nn.Conv2d(channels, channels, 4, stride=2, padding=1, bias=False),
            group_norm(channels),
            nn.GELU(),
        )

    def forward(self, calibrated_response: Tensor) -> CalibrationConditionPyramid:
        condition_fine = self.fine(calibrated_response)
        condition_middle = self.middle(condition_fine)
        condition_coarse = self.coarse(condition_middle)
        return condition_fine, condition_middle, condition_coarse


class PhiConditionedCrossStageWindowAttention(nn.Module):
    """当前空间自注意力与上一阶段隐藏 Memory 注意力，共同由 Phi 修正 Q/K。

    每个 8x8 窗口包含 64 个空间 token，注意力矩阵是 64x64。Phi 只改变
    “关注谁”的 Q/K；第一版的 V 仍完全来自当前或上一阶段图像隐藏特征。
    """

    def __init__(self, channels: int, window_size: int = WINDOW_SIZE):
        super().__init__()
        self.window_size = int(window_size)
        self.scale = channels ** -0.5

        self.query = nn.Conv2d(channels, channels, 1, bias=False)
        self.current_key_value = nn.Conv2d(channels, 2 * channels, 1, bias=False)
        self.memory_key_value = nn.Conv2d(channels, 2 * channels, 1, bias=False)

        # 同一份物理条件先归一化，再以不同投影服务 Q、当前 K 和历史 Memory K。
        self.condition_norm = group_norm(channels)
        self.condition_query = nn.Conv2d(channels, channels, 1, bias=False)
        self.condition_self_key = nn.Conv2d(channels, channels, 1, bias=False)
        self.condition_memory_key = nn.Conv2d(channels, channels, 1, bias=False)

        # 零门保证初始化时 Q/K 与未加入 Phi 条件的注意力相同。
        self.query_condition_gate = nn.Parameter(torch.zeros(1))
        self.self_key_condition_gate = nn.Parameter(torch.zeros(1))
        self.memory_key_condition_gate = nn.Parameter(torch.zeros(1))

        self.value_fusion = nn.Conv2d(2 * channels, channels, 1, bias=False)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def _windows(self, value: Tensor) -> Tensor:
        batch, channels, height, width = value.shape
        window = self.window_size
        return (
            value.reshape(
                batch,
                channels,
                height // window,
                window,
                width // window,
                window,
            )
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(-1, window * window, channels)
        )

    def _restore(self, value: Tensor, batch: int, height: int, width: int) -> Tensor:
        window = self.window_size
        return (
            value.reshape(
                batch,
                height // window,
                width // window,
                window,
                window,
                -1,
            )
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(batch, -1, height, width)
        )

    @staticmethod
    def _pad_to_match(value: Tensor, pad_h: int, pad_w: int) -> Tensor:
        if not pad_h and not pad_w:
            return value
        return F.pad(value, (0, pad_w, 0, pad_h), mode="replicate")

    def forward(
        self,
        feature: Tensor,
        memory: Tensor | None,
        condition: Tensor,
    ) -> Tensor:
        batch, _, height, width = feature.shape
        if condition.shape[-2:] != (height, width):
            raise ValueError("Phi 条件与当前尺度特征的空间尺寸必须一致")
        if memory is not None and memory.shape != feature.shape:
            raise ValueError("上一阶段隐藏 Memory 必须与当前同尺度特征形状一致")

        # 第一阶段没有 H_{t-1}；沿参考版本退化为当前特征读取，不虚构历史张量。
        memory_feature = feature if memory is None else memory
        window = self.window_size
        pad_h, pad_w = (-height) % window, (-width) % window
        feature = self._pad_to_match(feature, pad_h, pad_w)
        memory_feature = self._pad_to_match(memory_feature, pad_h, pad_w)
        condition = self._pad_to_match(condition, pad_h, pad_w)
        padded_h, padded_w = feature.shape[-2:]

        normalized_condition = self.condition_norm(condition)
        query_map = self.query(feature) + self.query_condition_gate * self.condition_query(
            normalized_condition
        )
        current_key, current_value = self.current_key_value(feature).chunk(2, dim=1)
        memory_key, memory_value = self.memory_key_value(memory_feature).chunk(2, dim=1)
        current_key = current_key + self.self_key_condition_gate * self.condition_self_key(
            normalized_condition
        )
        memory_key = memory_key + self.memory_key_condition_gate * self.condition_memory_key(
            normalized_condition
        )

        query = self._windows(query_map)
        current_key = self._windows(current_key)
        current_value = self._windows(current_value)
        memory_key = self._windows(memory_key)
        memory_value = self._windows(memory_value)

        current_attention = torch.softmax(
            (query.float() @ current_key.float().transpose(-2, -1)) * self.scale,
            dim=-1,
        ).to(feature.dtype)
        memory_attention = torch.softmax(
            (query.float() @ memory_key.float().transpose(-2, -1)) * self.scale,
            dim=-1,
        ).to(feature.dtype)

        current_output = self._restore(
            current_attention @ current_value,
            batch,
            padded_h,
            padded_w,
        )
        memory_output = self._restore(
            memory_attention @ memory_value,
            batch,
            padded_h,
            padded_w,
        )
        fused = self.value_fusion(torch.cat((current_output, memory_output), dim=1))
        return self.output(fused)[..., :height, :width]


class PhiConditionedCrossStageBlock(nn.Module):
    """U-Net 单尺度去噪块：Phi 条件空间注意力、残差和局部 FFN。"""

    def __init__(self, channels: int):
        super().__init__()
        self.norm_current = group_norm(channels)
        self.norm_memory = group_norm(channels)
        self.attention = PhiConditionedCrossStageWindowAttention(channels)
        self.norm_ffn = group_norm(channels)
        self.ffn = HSTFeedForward(channels)

    def forward(
        self,
        feature: Tensor,
        memory: Tensor | None,
        condition: Tensor,
    ) -> Tensor:
        normalized_feature = self.norm_current(feature)
        # 第一阶段没有历史 H_{t-1} 时，沿 MAUN 的稳定退化规则让 Memory 分支读取
        # 当前特征，但仍经过独立 norm_memory。这样第一阶段不会虚构历史张量，
        # 同时也不会留下永远没有梯度的归一化参数。
        normalized_memory = self.norm_memory(feature if memory is None else memory)
        feature = feature + self.attention(
            normalized_feature,
            normalized_memory,
            condition,
        )
        return feature + self.ffn(self.norm_ffn(feature))


class PhiConditionedLatentChannelAttention(nn.Module):
    """coarse 处的 CxC 潜通道注意力；C 是潜通道数，不是真实波长数。"""

    def __init__(self, channels: int):
        super().__init__()
        self.feature_norm = group_norm(channels)
        self.condition_norm = group_norm(channels)
        self.query = nn.Conv2d(channels, channels, 1, bias=False)
        self.key = nn.Conv2d(channels, channels, 1, bias=False)
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        self.condition_query = nn.Conv2d(channels, channels, 1, bias=False)
        self.condition_key = nn.Conv2d(channels, channels, 1, bias=False)
        self.query_condition_gate = nn.Parameter(torch.zeros(1))
        self.key_condition_gate = nn.Parameter(torch.zeros(1))
        self.output_gate = nn.Parameter(torch.zeros(1))
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, feature: Tensor, condition: Tensor) -> Tensor:
        if feature.shape != condition.shape:
            raise ValueError("Phi 潜通道注意力要求特征与 coarse 条件形状一致")
        normalized_feature = self.feature_norm(feature)
        normalized_condition = self.condition_norm(condition)
        query = self.query(normalized_feature) + self.query_condition_gate * self.condition_query(
            normalized_condition
        )
        key = self.key(normalized_feature) + self.key_condition_gate * self.condition_key(
            normalized_condition
        )
        value = self.value(normalized_feature).flatten(2)
        query = F.normalize(query.flatten(2), dim=2)
        key = F.normalize(key.flatten(2), dim=2)
        attention = torch.softmax(
            (query.float() @ key.float().transpose(1, 2)) * self.scale,
            dim=-1,
        ).to(feature.dtype)
        attended = (attention @ value).reshape_as(feature)
        return feature + self.output_gate * attended


class PhiUNetDenoiserFeatureMemoryPrior(nn.Module):
    """一个完整阶段的三尺度 U-Net 去噪器，返回 Z_t 与 H_t。"""

    def __init__(self, bands: int = BANDS, channels: int = BASE_CHANNELS):
        super().__init__()
        # 编码器：不插入条件注意力，只产生当前 X_t 的三尺度特征和两个 skip。
        self.input = nn.Conv2d(bands, channels, 3, padding=1)
        self.down_current0 = nn.Conv2d(channels, channels, 4, stride=2, padding=1)
        self.down_current1 = nn.Conv2d(channels, channels, 4, stride=2, padding=1)

        # 瓶颈：空间 self/Memory 与 Phi 条件潜通道注意力并行读取同一份 coarse 特征。
        self.coarse = PhiConditionedCrossStageBlock(channels)
        self.latent_channel_attention = PhiConditionedLatentChannelAttention(channels)
        # 只融合两条分支各自预测的修正量，再加回公共输入；避免把 coarse 输入重复两次。
        self.coarse_parallel_fusion = nn.Conv2d(
            channels * 2,
            channels,
            1,
            bias=False,
        )

        # 解码器：两次上采样分别与当前阶段 encoder skip 融合，再做条件注意力。
        self.up1 = nn.ConvTranspose2d(channels, channels, 2, stride=2)
        self.fuse1 = nn.Conv2d(channels * 2, channels, 1)
        self.middle = PhiConditionedCrossStageBlock(channels)
        self.up0 = nn.ConvTranspose2d(channels, channels, 2, stride=2)
        self.fuse0 = nn.Conv2d(channels * 2, channels, 1)
        self.fine = PhiConditionedCrossStageBlock(channels)
        self.output = nn.Conv2d(channels, bands, 3, padding=1)

    def forward(
        self,
        physical_cube: Tensor,
        previous_features: DenoiserFeaturePyramid | None,
        conditions: CalibrationConditionPyramid,
    ) -> tuple[Tensor, DenoiserFeaturePyramid]:
        """由当前 X_t、上一阶段 H_{t-1} 和三尺度 Phi 条件得到 Z_t、H_t。"""

        if previous_features is None:
            previous_fine = previous_middle = previous_coarse = None
        else:
            previous_fine, previous_middle, previous_coarse = previous_features
        condition_fine, condition_middle, condition_coarse = conditions

        current_fine = self.input(physical_cube)
        current_middle = self.down_current0(current_fine)
        current_coarse = self.down_current1(current_middle)

        spatial_coarse = self.coarse(
            current_coarse,
            previous_coarse,
            condition_coarse,
        )
        channel_coarse = self.latent_channel_attention(
            current_coarse,
            condition_coarse,
        )
        spatial_delta = spatial_coarse - current_coarse
        channel_delta = channel_coarse - current_coarse
        denoised_coarse = current_coarse + self.coarse_parallel_fusion(
            torch.cat((spatial_delta, channel_delta), dim=1)
        )

        middle_input = self.fuse1(
            torch.cat((self.up1(denoised_coarse), current_middle), dim=1)
        )
        denoised_middle = self.middle(
            middle_input,
            previous_middle,
            condition_middle,
        )

        fine_input = self.fuse0(
            torch.cat((self.up0(denoised_middle), current_fine), dim=1)
        )
        denoised_fine = self.fine(
            fine_input,
            previous_fine,
            condition_fine,
        )

        # 去噪器只预测修正量：Z_t = X_t + R_t。
        denoised_cube = physical_cube + self.output(denoised_fine)
        current_features = (denoised_fine, denoised_middle, denoised_coarse)
        return denoised_cube, current_features


class FullMAUNXPhiUNetMemoryNoMomentum(nn.Module):
    """无动量展开主干：Z_{t-1}->HQS->X_t->Phi条件U-Net->Z_t、H_t。"""

    def __init__(self, stages: int):
        super().__init__()
        if stages < 2:
            raise ValueError("无动量 Phi 条件 U-Net 至少需要2个阶段")
        self.use_late_stage_auxiliary = False
        self.stages = int(stages)
        self.hypanet = HyPaNet(self.stages, 64)
        # 同一份 Phi 在各阶段不变，因此条件金字塔只编码一次并跨阶段共享。
        self.condition_encoder = CalibrationConditionEncoder(BANDS, BASE_CHANNELS)
        self.denoisers = nn.ModuleList(
            [
                PhiUNetDenoiserFeatureMemoryPrior(BANDS, BASE_CHANNELS)
                for _ in range(self.stages)
            ]
        )

    def forward(
        self,
        measurement: Tensor,
        calibrated_response: Tensor,
        metadata: SystemMetadata,
    ) -> ReconstructionOutput:
        """执行无动量物理更新与上一阶段三尺度去噪隐藏特征记忆。"""

        _check_inputs(measurement, calibrated_response, metadata)
        initial = physical_initial(measurement, calibrated_response, metadata)
        previous_denoised = initial
        previous_features: DenoiserFeaturePyramid | None = None
        outputs: list[Tensor] = []
        alphas, _ = self.hypanet(measurement, calibrated_response)
        conditions = self.condition_encoder(calibrated_response)

        for stage in range(self.stages):
            # X_t = HQS(Z_{t-1}, Y, Phi_cal, alpha_t)，没有任何动量外推。
            physical_cube = hqs_data_update(
                previous_denoised,
                measurement,
                calibrated_response,
                metadata,
                alphas[:, stage],
            )

            # Z_t、H_t = D_t(X_t, H_{t-1}, Phi_cal)。
            denoised_cube, current_features = self.denoisers[stage](
                physical_cube,
                previous_features,
                conditions,
            )
            outputs.append(denoised_cube)

            if stage < self.stages - 1:
                previous_denoised = denoised_cube
                previous_features = current_features

        return ReconstructionOutput(
            denoised_cube,
            outputs,
            diagnostics={
                "stage_count": self.stages,
                "data_update": "native_hqs",
                "fista": False,
                "momentum": False,
                "unet_scales": 3,
                "encoder_attention": False,
                "phi_conditioned_spatial_attention": ("coarse", "middle", "fine"),
                "phi_conditioned_latent_channel_attention": True,
                "coarse_attention_fusion": "parallel_concat_1x1_residual",
                "conditioned_qk_only": True,
                "late_stage_auxiliary": False,
                "cross_stage_memory": "previous_denoiser_features",
                "memory_scales": ("fine", "middle", "coarse"),
            },
        )


class FullMAUNX5StagePhiUNetMemoryNoMomentum(FullMAUNXPhiUNetMemoryNoMomentum):
    """5阶段无动量 Phi 条件 U-Net 去噪隐藏特征记忆模型。"""

    def __init__(self):
        super().__init__(5)


class FullMAUNX7StagePhiUNetMemoryNoMomentum(FullMAUNXPhiUNetMemoryNoMomentum):
    """7阶段无动量 Phi 条件 U-Net 去噪隐藏特征记忆模型。"""

    def __init__(self):
        super().__init__(7)


def build_five_stage_phi_unet_memory_no_momentum(
) -> FullMAUNX5StagePhiUNetMemoryNoMomentum:
    """建立5阶段新网络；构建函数本身不启动训练。"""

    return FullMAUNX5StagePhiUNetMemoryNoMomentum()


def build_seven_stage_phi_unet_memory_no_momentum(
) -> FullMAUNX7StagePhiUNetMemoryNoMomentum:
    """建立7阶段新网络；构建函数本身不启动训练。"""

    return FullMAUNX7StagePhiUNetMemoryNoMomentum()
