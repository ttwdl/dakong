"""第10项：严格感知对齐空间金字塔。

本文件只负责 SASP 的空间金字塔结构。HQS、HyPaNet 和 WPSP 保持基线实现。
图像与 Phi 使用同一种槽位算法，但分别学习参数；所有跨像素关系都推迟到
Phi-conditioned SASP attention，只有 attention 后的 FFN 保留 depthwise 3x3。
"""

from __future__ import annotations

from typing import TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .calibrated_spatial_spectral_lite import (
    BANDS,
    COARSE_CHANNELS,
    COARSE_WINDOW,
    FINE_CHANNELS,
    FINE_WINDOW,
    PixelChannelLayerNorm,
    SpectralSoftmaxAttention,
    MIDDLE_CHANNELS,
    MIDDLE_SHUFFLE_SLOT,
    SpatialAttention,
)
from .common_blocks import HSTFeedForward, icnr_initialize_


SpatialHiddenState: TypeAlias = tuple[Tensor, Tensor, Tensor]
SpectralHiddenState: TypeAlias = Tensor
ConditionPyramid: TypeAlias = tuple[Tensor | None, Tensor | None, Tensor | None]


class SlotwiseLinearDownsample(nn.Module):
    """每个已有槽位独立产生4个子槽位，再共享同一个1×1光谱投影。"""

    def __init__(
        self,
        input_slots: int,
        input_slot_channels: int,
        output_slot_channels: int,
    ):
        super().__init__()
        self.input_slots = int(input_slots)
        self.input_slot_channels = int(input_slot_channels)
        self.output_slots = self.input_slots * 4
        self.output_slot_channels = int(output_slot_channels)
        self.slot_projection = nn.Conv2d(
            self.input_slot_channels,
            self.output_slot_channels,
            1,
            bias=False,
        )

    def forward(self, carrier: Tensor) -> Tensor:
        batch, channels, height, width = carrier.shape
        expected = self.input_slots * self.input_slot_channels
        if channels != expected:
            raise ValueError(f"槽位载体应有{expected}通道，实际{channels}")
        if height % 2 or width % 2:
            raise ValueError("严格槽位降采样要求高宽能被2整除")

        # [B,S,C,H,W]：先把每个已有槽位当作独立样本执行 PixelUnshuffle。
        slots = carrier.reshape(
            batch,
            self.input_slots,
            self.input_slot_channels,
            height,
            width,
        ).reshape(
            batch * self.input_slots,
            self.input_slot_channels,
            height,
            width,
        )
        children = F.pixel_unshuffle(slots, 2)

        # PyTorch 原顺序是 channel-major；显式改成 child-slot-major。
        children = children.reshape(
            batch * self.input_slots,
            self.input_slot_channels,
            4,
            height // 2,
            width // 2,
        ).permute(0, 2, 1, 3, 4).reshape(
            batch * self.output_slots,
            self.input_slot_channels,
            height // 2,
            width // 2,
        )
        children = self.slot_projection(children)
        return children.reshape(
            batch,
            self.output_slots * self.output_slot_channels,
            height // 2,
            width // 2,
        )


class StrictCarrierPyramid(nn.Module):
    """图像或 Phi 的同构逐像素槽位金字塔；实例之间不共享权重。"""

    def __init__(self):
        super().__init__()
        self.fine_projection = nn.Conv2d(BANDS, FINE_CHANNELS, 1, bias=False)
        self.to_middle = SlotwiseLinearDownsample(1, 24, 12)
        self.to_coarse = SlotwiseLinearDownsample(4, 12, 6)

    def carriers(self, spectrum: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if spectrum.ndim != 4 or spectrum.shape[1] != BANDS:
            raise ValueError("严格金字塔输入必须为[B,121,H,W]")
        if spectrum.shape[-2] % 32 or spectrum.shape[-1] % 32:
            raise ValueError("严格金字塔及三尺度窗口要求原始高宽能被32整除")
        # 两级均使用相同的 slot-major 规则：Coarse 通道顺序固定为
        # [middle_slot, child_slot, channel]。图像和 Phi 因此逐槽位对齐。
        fine = self.fine_projection(spectrum)
        middle = self.to_middle(fine)
        coarse = self.to_coarse(middle)
        return fine, middle, coarse

    def forward(self, spectrum: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return tuple(F.gelu(value) for value in self.carriers(spectrum))


class StrictPixelShuffleUpsample(nn.Module):
    """只做逐位置相位预测与确定性重排，不在上采样中跨像素卷积。"""

    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.expand = nn.Conv2d(input_channels, output_channels * 4, 1, bias=False)
        icnr_initialize_(self.expand.weight, scale=2)
        self.rearrange = nn.PixelShuffle(2)

    def forward(self, feature: Tensor) -> Tensor:
        return F.gelu(self.rearrange(self.expand(feature)))


class StrictSkipFusion(nn.Module):
    """同一位置上拼接并线性融合 decoder 与 skip。"""

    def __init__(self, channels: int):
        super().__init__()
        self.project = nn.Conv2d(channels * 2, channels, 1, bias=False)

    def forward(self, upsampled: Tensor, skip: Tensor) -> Tensor:
        if upsampled.shape != skip.shape:
            raise ValueError("严格跳连要求上采样结果与skip同形")
        return F.gelu(self.project(torch.cat((upsampled, skip), dim=1)))


class StrictSpatialBlock(nn.Module):
    """直接构造逐像素归一化、Phi-conditioned attention 和 depthwise FFN。"""

    def __init__(
        self,
        channels: int,
        *,
        use_memory: bool,
        window_size: int,
        shuffle_slots: bool = False,
    ):
        super().__init__()
        self.use_memory = bool(use_memory)
        self.norm_current = PixelChannelLayerNorm(channels)
        self.norm_memory = PixelChannelLayerNorm(channels) if use_memory else None
        self.attention = SpatialAttention(
            channels,
            use_memory=use_memory,
            window_size=window_size,
            shuffle_slots=shuffle_slots,
        )
        self.norm_ffn = PixelChannelLayerNorm(channels)
        self.ffn = HSTFeedForward(channels)

    def forward(self, feature: Tensor, memory: Tensor | None, condition: Tensor | None) -> Tensor:
        normalized_memory = (
            self.norm_memory(memory)
            if self.use_memory and self.norm_memory is not None and memory is not None
            else None
        )
        feature = feature + self.attention(
            self.norm_current(feature), normalized_memory, condition
        )
        return feature + self.ffn(self.norm_ffn(feature))


class StrictSpatialSpectralStage(nn.Module):
    """直接构造一个严格 V9 stage，不创建、删除或覆盖旧式模块。"""

    def __init__(self, *, use_memory: bool):
        super().__init__()
        self.use_memory = bool(use_memory)
        self.spectral_enabled = True
        self.image_pyramid = StrictCarrierPyramid()
        self.coarse = StrictSpatialBlock(
            COARSE_CHANNELS,
            use_memory=use_memory,
            window_size=COARSE_WINDOW,
        )
        self.up_to_middle = StrictPixelShuffleUpsample(
            COARSE_CHANNELS, MIDDLE_CHANNELS
        )
        self.fuse_middle = StrictSkipFusion(MIDDLE_CHANNELS)
        self.middle = StrictSpatialBlock(
            MIDDLE_CHANNELS,
            use_memory=use_memory,
            window_size=MIDDLE_SHUFFLE_SLOT,
            shuffle_slots=True,
        )
        self.up_to_fine = StrictPixelShuffleUpsample(
            MIDDLE_CHANNELS, FINE_CHANNELS
        )
        self.fuse_fine = StrictSkipFusion(FINE_CHANNELS)
        self.fine = StrictSpatialBlock(
            FINE_CHANNELS,
            use_memory=use_memory,
            window_size=FINE_WINDOW,
        )
        # 空间关系已经由 attention 和 FFN 建立；此处只做同像素通道投影。
        self.spatial_output = nn.Conv2d(FINE_CHANNELS, BANDS, 1, bias=False)
        self.spectral = SpectralSoftmaxAttention(use_memory=use_memory)
        self.domain_fusion = nn.Conv2d(BANDS * 2, BANDS, 1, bias=False)

    def forward(
        self,
        physical_cube: Tensor,
        previous_spatial: SpatialHiddenState | None,
        previous_spectral: SpectralHiddenState | None,
        conditions: ConditionPyramid,
        relation_response: Tensor,
    ) -> tuple[Tensor, SpatialHiddenState, SpectralHiddenState]:
        if self.use_memory:
            if previous_spatial is None:
                raise ValueError("第二阶段以后必须传入空间隐藏状态")
            if self.spectral_enabled and previous_spectral is None:
                raise ValueError("启用光谱分支时第二阶段以后必须传入光谱隐藏状态")
            previous_fine, previous_middle, previous_coarse = previous_spatial
        else:
            if previous_spatial is not None or previous_spectral is not None:
                raise ValueError("第一阶段不得传入虚构的空间或光谱记忆")
            previous_fine = previous_middle = previous_coarse = None

        condition_fine, condition_middle, condition_coarse = conditions
        current_fine, current_middle, current_coarse = self.image_pyramid(physical_cube)

        hidden_coarse = self.coarse(
            current_coarse, previous_coarse, condition_coarse
        )
        hidden_middle = self.middle(
            self.fuse_middle(self.up_to_middle(hidden_coarse), current_middle),
            previous_middle,
            condition_middle,
        )
        hidden_fine = self.fine(
            self.fuse_fine(self.up_to_fine(hidden_middle), current_fine),
            previous_fine,
            condition_fine,
        )

        spatial_residual = self.spatial_output(hidden_fine)
        if self.spectral_enabled:
            spectral_residual, spectral_hidden = self.spectral(
                physical_cube, previous_spectral, relation_response
            )
            residual = self.domain_fusion(
                torch.cat((spatial_residual, spectral_residual), dim=1)
            )
        else:
            spectral_hidden = None
            residual = self.domain_fusion(spatial_residual)
        denoised = physical_cube + residual
        return denoised, (hidden_fine, hidden_middle, hidden_coarse), spectral_hidden


