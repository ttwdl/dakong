"""V9 单一模型入口。

所有模块在同一个随机数作用域内创建，避免旧版“先建基线、再替换第10项”
造成的初始化漂移。旧 checkpoint 不属于本模型合同。
"""

from __future__ import annotations

import torch
from torch import nn

from ..contracts import (
    EXPERIMENT_VERSION,
    FULL_REFERENCE_IDENTITY,
    PROJECT_VERSION,
    RELATION_PHI_REFERENCE,
)
from .common_blocks import HyPaNet
from .strict_sensing_aligned import StrictCarrierPyramid, StrictSpatialSpectralStage


class V9CleanModel(nn.Module):
    """五阶段严格感知对齐模型，只有一个公开实验身份。"""

    def __init__(
        self,
        *,
        model_identity: str = FULL_REFERENCE_IDENTITY,
        variant: str = "full_reference",
    ) -> None:
        super().__init__()
        self.hypanet = HyPaNet(5, 64)
        self.condition_encoder = StrictCarrierPyramid()
        self.spatial_phi_enabled = True
        self.stage_modules = nn.ModuleList(
            StrictSpatialSpectralStage(use_memory=index > 0) for index in range(5)
        )
        self.stages = 5
        self.project_version = PROJECT_VERSION
        self.experiment_version = EXPERIMENT_VERSION
        self.model_identity = model_identity
        self.variant = variant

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
        conditions = (
            self.condition_encoder(relation_response)
            if self.condition_encoder is not None
            else (None, None, None)
        )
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
                stage_diagnostic = {
                    "stage": index + 1,
                    "spectral_shapes": (
                        dict(stage.spectral.last_debug_shapes)
                        if stage.spectral_enabled
                        else None
                    ),
                }
                if stage.spectral_enabled:
                    for name, value in stage.spectral.last_debug_scales.items():
                        stage_diagnostic[f"spectral_{name}"] = value
                diagnostics.append(stage_diagnostic)
            previous = current
            previous_spatial = current_spatial
            previous_spectral = current_spectral
        spectral_enabled = any(stage.spectral_enabled for stage in self.stage_modules)
        spectral_phi_enabled = any(
            stage.spectral_enabled and getattr(stage.spectral, "use_phi", True)
            for stage in self.stage_modules
        )
        if self.spatial_phi_enabled and spectral_phi_enabled:
            phi_in_qk_form = "fixed_reference_scaled"
        elif self.spatial_phi_enabled:
            phi_in_qk_form = "spatial_only_fixed_reference_scaled"
        elif spectral_phi_enabled:
            phi_in_qk_form = "spectral_only_fixed_reference_scaled"
        else:
            phi_in_qk_form = "absent_from_attention_qk"
        return ReconstructionOutput(
            cube=outputs[-1],
            stage_outputs=outputs,
            diagnostics={
                "project_version": PROJECT_VERSION,
                "experiment_version": EXPERIMENT_VERSION,
                "model_identity": self.model_identity,
                "variant": self.variant,
                "training_purpose": "simulation_research_only",
                "phi_in_qk": self.spatial_phi_enabled or spectral_phi_enabled,
                "phi_in_spatial_qk": self.spatial_phi_enabled,
                "phi_in_spectral_qk": spectral_phi_enabled,
                "phi_in_value": False,
                "spatial_qk_fusion": (
                    "concat_then_conv1x1" if self.spatial_phi_enabled else "image_only_conv1x1"
                ),
                "spectral_qk_fusion": (
                    "absent" if not spectral_enabled else
                    "concat_then_linear" if spectral_phi_enabled else "image_only_linear"
                ),
                "spectral_wavelength_embedding": False,
                "spectral_attention": "scaled_dot_product_softmax" if spectral_enabled else "absent",
                "spectral_qk_normalization": "whole_window_rms",
                "spectral_value_normalization": "whole_window_rms",
                "spectral_ffn": "per_pixel_121_484_121" if spectral_enabled else "absent",
                "spectral_memory": "post_attention_post_ffn_hidden" if spectral_enabled else "absent",
                "relation_phi_scaling": "fixed_valid_pixel_global_rms",
                "relation_phi_reference": RELATION_PHI_REFERENCE,
                "phi_in_hqs_form": "raw",
                "phi_in_qk_form": phi_in_qk_form,
                "spectral_branch_scale_control": "none",
                "spectral_qk_width": 16,
                "spectral_relation_shape": "full_121x121",
                "spectral_window": 4,
                "physical_stage_outputs": physical_outputs,
                "stage_diagnostics": diagnostics,
            },
        )


def build_full_reference(seed: int = 20260729) -> V9CleanModel:
    """构造与正式 V9 基线等价的完整参考模型。"""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return V9CleanModel()


