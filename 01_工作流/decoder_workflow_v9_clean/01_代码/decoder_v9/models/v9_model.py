"""V9 单一模型入口。

所有模块在同一个随机数作用域内创建，避免旧版“先建基线、再替换第10项”
造成的初始化漂移。旧 checkpoint 不属于本模型合同。
"""

from __future__ import annotations

import torch
from torch import nn

from ..contracts import (
    EXPERIMENT_VERSION,
    MODEL_IDENTITY,
    PROJECT_VERSION,
    RELATION_PHI_REFERENCE,
)
from .common_blocks import HyPaNet
from .strict_sensing_aligned import StrictCarrierPyramid, StrictSpatialSpectralStage


class V9CleanModel(nn.Module):
    """五阶段严格感知对齐模型，只有一个公开实验身份。"""

    def __init__(self) -> None:
        super().__init__()
        self.hypanet = HyPaNet(5, 64)
        self.condition_encoder = StrictCarrierPyramid()
        self.stage_modules = nn.ModuleList(
            StrictSpatialSpectralStage(use_memory=index > 0) for index in range(5)
        )
        self.stages = 5
        self.project_version = PROJECT_VERSION
        self.experiment_version = EXPERIMENT_VERSION
        self.model_identity = MODEL_IDENTITY

    def forward(self, *args, **kwargs):
        return self._forward_impl(*args, **kwargs)

    def _forward_impl(self, measurement, calibrated_response, metadata, *, collect_diagnostics=False):
        from ..models.common_blocks import (
            ReconstructionOutput,
            check_inputs,
            hqs_data_update,
            physical_initial,
        )

        check_inputs(measurement, calibrated_response, metadata)
        previous = physical_initial(measurement, calibrated_response, metadata)
        previous_spatial = previous_spectral = None
        outputs = []
        physical_outputs = []
        diagnostics = []
        alphas = self.hypanet(measurement, calibrated_response)
        # 固定参考只改变关系路径的单位；HQS 始终继续读取原始 calibrated_response。
        relation_response = calibrated_response / RELATION_PHI_REFERENCE
        conditions = self.condition_encoder(relation_response)
        for index, stage in enumerate(self.stage_modules):
            physical = hqs_data_update(
                previous, measurement, calibrated_response, metadata, alphas[:, index]
            )
            if collect_diagnostics:
                physical_outputs.append(physical)
            current, current_spatial, current_spectral = stage(
                physical,
                previous_spatial,
                previous_spectral,
                conditions,
                relation_response,
            )
            outputs.append(current)
            if collect_diagnostics:
                diagnostics.append({
                    "stage": index + 1,
                    "spectral_shapes": dict(stage.spectral.last_debug_shapes),
                })
            previous = current
            previous_spatial = current_spatial
            previous_spectral = current_spectral
        return ReconstructionOutput(
            cube=outputs[-1],
            stage_outputs=outputs,
            diagnostics={
                "project_version": PROJECT_VERSION,
                "experiment_version": EXPERIMENT_VERSION,
                "model_identity": MODEL_IDENTITY,
                "training_purpose": "simulation_research_only",
                "phi_in_qk": True,
                "phi_in_value": False,
                "spectral_qk_fusion": "concat_then_linear",
                "spectral_wavelength_embedding": False,
                "spectral_attention": "scaled_dot_product_softmax",
                "spectral_qk_normalization": "whole_window_rms",
                "spectral_value_normalization": "whole_window_rms",
                "spectral_ffn": "per_pixel_121_484_121",
                "spectral_memory": "post_attention_post_ffn_hidden",
                "relation_phi_scaling": "fixed_valid_pixel_global_rms",
                "relation_phi_reference": RELATION_PHI_REFERENCE,
                "phi_in_hqs_form": "raw",
                "phi_in_qk_form": "fixed_reference_scaled",
                "spectral_branch_scale_control": "none",
                "spectral_qk_width": 16,
                "spectral_relation_shape": "full_121x121",
                "spectral_window": 4,
                "physical_stage_outputs": physical_outputs,
                "stage_diagnostics": diagnostics,
            },
        )


def build_model(seed: int = 20260729) -> V9CleanModel:
    """构造 V9；同 seed 得到逐 tensor bitwise 相同的初始化。"""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return V9CleanModel()


