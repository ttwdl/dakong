"""MAUN-X 去噪特征记忆无动量版：物理更新与历史去噪记忆各司其职。

固定符号：``X_t`` 是第 t 阶段物理更新结果，``Z_t`` 是去噪结果，``H_t`` 是
去噪器 fine/middle/coarse 三尺度隐藏特征。阶段递推严格写成：

``X_t = HQS(Z_{t-1}, Y, Phi, alpha_t)``
``Z_t, H_t = D_t(X_t, H_{t-1})``

本文件不创建 ``ChannelAttentionMomentum``，也不计算 ``Z_t-Z_{t-1}``。它与
exp006 的唯一区别是删除学习型 FISTA 动量路径，供5阶段和7阶段公平比较。
"""

from __future__ import annotations

from torch import Tensor, nn

from ..imaging_physics import (
    ReconstructionOutput,
    SystemMetadata,
    hqs_data_update,
    physical_initial,
)
from .common import _check_inputs
from .maun import HyPaNet
from .maun_x import BASE_CHANNELS, BANDS
from .maun_x_denoiser_memory import (
    DenoiserFeatureMemoryPrior,
    DenoiserFeaturePyramid,
)


FIVE_STAGE_MODEL_NAME = "maun_x_5stage_denoiser_feature_memory_no_momentum"
SEVEN_STAGE_MODEL_NAME = "maun_x_7stage_denoiser_feature_memory_no_momentum"


class FullMAUNXDenoiserFeatureMemoryNoMomentum(nn.Module):
    """当前物理结果 ``X_t`` 读取上一阶段 ``H_{t-1}``，不做阶段外推。"""

    def __init__(self, stages: int):
        super().__init__()
        if stages < 2:
            raise ValueError("无动量去噪特征记忆 MAUN-X 至少需要2个阶段")
        self.use_late_stage_auxiliary = False
        self.stages = int(stages)
        self.hypanet = HyPaNet(self.stages, 64)
        self.csformer = nn.ModuleList(
            [DenoiserFeatureMemoryPrior(BANDS, BASE_CHANNELS) for _ in range(self.stages)]
        )

    def forward(
        self,
        measurement: Tensor,
        calibrated_response: Tensor,
        metadata: SystemMetadata,
    ) -> ReconstructionOutput:
        """交替执行 HQS 物理更新和去噪隐藏特征记忆，不使用 FISTA 动量。"""

        _check_inputs(measurement, calibrated_response, metadata)
        initial = physical_initial(measurement, calibrated_response, metadata)
        start = initial
        previous_features: DenoiserFeaturePyramid | None = None
        outputs: list[Tensor] = []
        alphas, _ = self.hypanet(measurement, calibrated_response)

        for stage in range(self.stages):
            # X_t = HQS(Z_{t-1}, Y, Phi, alpha_t)：物理模块只做数据一致性更新。
            physical_cube = hqs_data_update(
                start,
                measurement,
                calibrated_response,
                metadata,
                alphas[:, stage],
            )

            # Z_t、H_t = D_t(X_t, H_{t-1})：历史信息只走三尺度去噪记忆路径。
            denoised_cube, current_features = self.csformer[stage](
                physical_cube,
                previous_features,
            )
            outputs.append(denoised_cube)

            if stage < self.stages - 1:
                # 无动量：下一阶段直接从 Z_t 开始，不计算 Z_t-Z_{t-1}。
                start = denoised_cube
                previous_features = current_features

        return ReconstructionOutput(
            denoised_cube,
            outputs,
            diagnostics={
                "stage_count": self.stages,
                "data_update": "native_hqs",
                "fista": False,
                "momentum": False,
                "csformer_scales": 3,
                "latent_attention": False,
                "late_stage_auxiliary": False,
                "cross_stage_memory": "previous_denoiser_features",
                "memory_scales": ("fine", "middle", "coarse"),
            },
        )


class FullMAUNX5StageDenoiserFeatureMemoryNoMomentum(
    FullMAUNXDenoiserFeatureMemoryNoMomentum
):
    """5阶段“去噪隐藏特征记忆 + 无动量”模型。"""

    def __init__(self):
        super().__init__(5)


class FullMAUNX7StageDenoiserFeatureMemoryNoMomentum(
    FullMAUNXDenoiserFeatureMemoryNoMomentum
):
    """7阶段“去噪隐藏特征记忆 + 无动量”模型。"""

    def __init__(self):
        super().__init__(7)


def build_five_stage_denoiser_feature_memory_no_momentum(
) -> FullMAUNX5StageDenoiserFeatureMemoryNoMomentum:
    """建立5阶段无动量候选。"""

    return FullMAUNX5StageDenoiserFeatureMemoryNoMomentum()


def build_seven_stage_denoiser_feature_memory_no_momentum(
) -> FullMAUNX7StageDenoiserFeatureMemoryNoMomentum:
    """建立7阶段无动量候选。"""

    return FullMAUNX7StageDenoiserFeatureMemoryNoMomentum()
