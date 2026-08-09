"""MAUN-X：MAUN 主干加 48 通道潜空间注意力。

这是 V3 Clean 的高精度候选，不修改原始 FullMAUN；它使用独立模型名和结果目录。
注意力只在三尺度先验的最低分辨率潜特征上计算，不代表真实波长注意力。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..imaging_physics import ReconstructionOutput, SystemMetadata, hqs_data_update, physical_initial
from .common import _check_inputs
from .dauhst_sa_latent import SpectralAttention
from .maun import (
    BANDS,
    STAGES,
    ChannelAttentionMomentum,
    CSFormerPrior,
    HyPaNet,
)


BASE_CHANNELS = 48
MODEL_NAME = "maun_x_full"


class GatedLatentAttention(nn.Module):
    """对最低分辨率潜特征做通道关系建模，零门控保证初始近似母体。"""

    def __init__(self, channels: int):
        super().__init__()
        self.attention = SpectralAttention(channels)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, feature: Tensor) -> Tensor:
        attended = self.attention(feature)
        return feature + self.gate * (attended - feature)


class MAUNXPrior(CSFormerPrior):
    """MAUN 三尺度先验，在 coarse 特征处插入潜空间注意力。"""

    def __init__(self, bands: int = BANDS, dim: int = BASE_CHANNELS):
        super().__init__(bands, dim)
        self.latent_attention = GatedLatentAttention(dim)

    def forward(self, current: Tensor, cross_phase: Tensor) -> Tensor:
        c0, p0 = self.input(current), self.cross_input(cross_phase)
        c1, p1 = self.down_current0(c0), self.down_cross0(p0)
        c2, p2 = self.down_current1(c1), self.down_cross1(p1)
        coarse, _ = self.coarse(c2, p2)
        coarse = self.latent_attention(coarse)
        middle, _ = self.middle(self.fuse1(torch.cat((self.up1(coarse), c1), dim=1)), p1)
        fine, _ = self.fine(self.fuse0(torch.cat((self.up0(middle), c0), dim=1)), p0)
        return current + self.output(fine)


class FullMAUNX(nn.Module):
    """19阶段 MAUN-X，保留物理更新并返回全部阶段输出供辅助监督使用。"""

    def __init__(self):
        super().__init__()
        # 训练器通过这个直白开关判断是否加入第 15-19 阶段辅助监督。
        # 它不是网络参数，不会进入 state_dict，也不改变已有 checkpoint 的参数键。
        self.use_late_stage_auxiliary = True
        self.stages = STAGES
        self.hypanet = HyPaNet(STAGES, 64)
        self.csformer = nn.ModuleList([MAUNXPrior(BANDS, BASE_CHANNELS) for _ in range(STAGES)])
        self.momentum = nn.ModuleList([ChannelAttentionMomentum(BANDS) for _ in range(STAGES - 1)])

    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """运行 19 阶段 MAUN-X，并保留阶段输出供最后五阶段辅助监督使用。"""
        _check_inputs(measurement, calibrated_response, metadata)
        cube = physical_initial(measurement, calibrated_response, metadata)
        start, previous_output, cross_phase, outputs = cube, cube, cube, []
        alphas, _ = self.hypanet(measurement, calibrated_response)
        for stage in range(STAGES):
            updated = hqs_data_update(start, measurement, calibrated_response, metadata, alphas[:, stage])
            next_cross_phase = updated
            cube = self.csformer[stage](updated, cross_phase)
            outputs.append(cube)
            if stage < STAGES - 1:
                start = cube + self.momentum[stage](cube - previous_output)
                previous_output, cross_phase = cube, next_cross_phase
        return ReconstructionOutput(
            cube,
            outputs,
            diagnostics={"stage_count": STAGES, "data_update": "native_hqs", "fista": True, "csformer_scales": 3, "latent_attention": True},
        )


def build_model() -> FullMAUNX:
    """建立当前高精度候选 MAUN-X，供模型工厂和检查脚本调用。"""
    return FullMAUNX()
