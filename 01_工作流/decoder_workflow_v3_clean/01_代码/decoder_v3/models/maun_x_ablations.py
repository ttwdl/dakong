"""MAUN-X 的消融模型。

单变量和双重关闭版本用于区分各增强项的贡献；5阶段和7阶段版本进一步检查
纯物理主干能否用更少展开阶段完成重建。所有版本都保留48个潜特征通道。
"""

from __future__ import annotations

from torch import Tensor, nn

from ..imaging_physics import ReconstructionOutput, SystemMetadata, hqs_data_update, physical_initial
from .common import _check_inputs
from .maun import BANDS, ChannelAttentionMomentum, HyPaNet
from .maun_x import FullMAUNX
from .maun_x import BASE_CHANNELS, MAUNXPrior


NO_ATTENTION_MODEL_NAME = "maun_x_no_latent_attention"
NO_SUPERVISION_MODEL_NAME = "maun_x_no_late_supervision"
NO_BOTH_MODEL_NAME = "maun_x_no_attention_no_late_supervision"
FIVE_STAGE_MODEL_NAME = "maun_x_5stage_no_attention_no_late_supervision"
SEVEN_STAGE_MODEL_NAME = "maun_x_7stage_no_attention_no_late_supervision"


class FullMAUNXNoLatentAttention(FullMAUNX):
    """移除新增潜空间光谱注意力，保留第 15-19 阶段辅助监督。

    输入和输出与 ``FullMAUNX`` 完全相同：measurement 为 ``[B,1,H,W]``，
    标定响应和输出均为 ``[B,121,H,W]``。先按原模型顺序完成初始化，再把
    每阶段最低分辨率注意力替换为恒等映射，这样相同种子下其余共享模块的
    初始随机数顺序与完整 MAUN-X 一致。
    """

    def __init__(self):
        super().__init__()
        for prior in self.csformer:
            prior.latent_attention = nn.Identity()

    def forward(self, measurement, calibrated_response, metadata):
        """运行不含新增潜空间注意力的 19 阶段重建。"""
        output = super().forward(measurement, calibrated_response, metadata)
        output.diagnostics["latent_attention"] = False
        return output


class FullMAUNXNoLateSupervision(FullMAUNX):
    """保留完整 MAUN-X 网络，只关闭第 15-19 阶段辅助监督。

    该类没有新增或删除任何可学习层，因此 ``state_dict`` 参数键和前向结果
    与完整 ``FullMAUNX`` 相同。差异只发生在训练器组合总损失时。
    """

    def __init__(self):
        super().__init__()
        self.use_late_stage_auxiliary = False


class FullMAUNXNoAttentionNoLateSupervision(FullMAUNX):
    """同时关闭潜空间注意力和后阶段辅助监督的消融模型。

    该模型保留 MAUN-X 的物理展开主干、19 个阶段和 48 个潜特征通道，
    只移除本轮新增的两项增强，用来测量“纯物理主干”在相同训练设置下的表现。
    """

    def __init__(self):
        super().__init__()
        for prior in self.csformer:
            prior.latent_attention = nn.Identity()
        self.use_late_stage_auxiliary = False

    def forward(self, measurement, calibrated_response, metadata):
        """运行同时不含潜空间注意力和后阶段辅助监督的重建模型。"""
        output = super().forward(measurement, calibrated_response, metadata)
        output.diagnostics["latent_attention"] = False
        return output


class FullMAUNXReducedNoAttentionNoLateSupervision(FullMAUNX):
    """关闭两项增强，并把物理展开总数缩短为指定阶段数。

    输入 measurement 为 ``[B,1,H,W]``，标定响应和输出为
    ``[B,121,H,W]``。这里会真正减少 HyPaNet 输出、CSFormer 先验和动量模块，
    因而参数量和计算量都会下降，不是简单在19阶段模型上提前退出。
    """

    def __init__(self, stages: int):
        # 不调用 FullMAUNX.__init__()，避免先创建19阶段再丢弃。
        nn.Module.__init__(self)
        if stages < 2:
            raise ValueError("缩短后的 MAUN-X 至少需要2个阶段")
        self.use_late_stage_auxiliary = False
        self.stages = int(stages)
        self.hypanet = HyPaNet(self.stages, 64)
        self.csformer = nn.ModuleList(
            [MAUNXPrior(BANDS, BASE_CHANNELS) for _ in range(self.stages)]
        )
        # 与19阶段双消融相同：保留先验主体，只把新增潜空间注意力替换为恒等映射。
        for prior in self.csformer:
            prior.latent_attention = nn.Identity()
        self.momentum = nn.ModuleList(
            [ChannelAttentionMomentum(BANDS) for _ in range(self.stages - 1)]
        )

    def forward(
        self,
        measurement: Tensor,
        calibrated_response: Tensor,
        metadata: SystemMetadata,
    ) -> ReconstructionOutput:
        """运行缩短后的物理更新与去噪循环，并返回每个阶段的重建。"""
        _check_inputs(measurement, calibrated_response, metadata)
        cube = physical_initial(measurement, calibrated_response, metadata)
        start, previous_output, cross_phase, outputs = cube, cube, cube, []
        alphas, _ = self.hypanet(measurement, calibrated_response)
        for stage in range(self.stages):
            updated = hqs_data_update(
                start,
                measurement,
                calibrated_response,
                metadata,
                alphas[:, stage],
            )
            next_cross_phase = updated
            cube = self.csformer[stage](updated, cross_phase)
            outputs.append(cube)
            if stage < self.stages - 1:
                start = cube + self.momentum[stage](cube - previous_output)
                previous_output, cross_phase = cube, next_cross_phase
        return ReconstructionOutput(
            cube,
            outputs,
            diagnostics={
                "stage_count": self.stages,
                "data_update": "native_hqs",
                "fista": True,
                "csformer_scales": 3,
                "latent_attention": False,
            },
        )


class FullMAUNX5StageNoAttentionNoLateSupervision(
    FullMAUNXReducedNoAttentionNoLateSupervision
):
    """5阶段双消融：用于检验大幅减少展开次数是否仍能恢复光谱。"""

    def __init__(self):
        super().__init__(5)


class FullMAUNX7StageNoAttentionNoLateSupervision(
    FullMAUNXReducedNoAttentionNoLateSupervision
):
    """7阶段双消融：作为5阶段与19阶段之间的容量对照。"""

    def __init__(self):
        super().__init__(7)


def build_no_latent_attention() -> FullMAUNXNoLatentAttention:
    """建立“无新增潜空间光谱注意力”的消融模型。"""
    return FullMAUNXNoLatentAttention()


def build_no_late_supervision() -> FullMAUNXNoLateSupervision:
    """建立“无第 15-19 阶段辅助监督”的消融模型。"""
    return FullMAUNXNoLateSupervision()


def build_no_attention_no_late_supervision() -> FullMAUNXNoAttentionNoLateSupervision:
    """建立同时关闭两项 MAUN-X 增强的消融模型。"""
    return FullMAUNXNoAttentionNoLateSupervision()


def build_five_stage_no_attention_no_late_supervision() -> FullMAUNX5StageNoAttentionNoLateSupervision:
    """建立5阶段、无潜空间注意力、无后阶段辅助监督的模型。"""
    return FullMAUNX5StageNoAttentionNoLateSupervision()


def build_seven_stage_no_attention_no_late_supervision() -> FullMAUNX7StageNoAttentionNoLateSupervision:
    """建立7阶段、无潜空间注意力、无后阶段辅助监督的模型。"""
    return FullMAUNX7StageNoAttentionNoLateSupervision()
