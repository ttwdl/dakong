"""V10 单阶段：先更新光谱基，再分别修复基内系数和显式基外残差。"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .basis_refiner import BasisRefiner
from .coefficient_attention import ScaleAttention
from .coefficient_pyramid import CoefficientPyramid, StrictPixelShuffleUpsample, StrictSkipFusion
from .contracts import RELATION_PHI_REFERENCE, SPECTRAL_BASIS_RANK
from .orthogonal_residual import OrthogonalResidualAttention
from .response_encoder import ResponseEncoder


class V10Stage(nn.Module):
    """一个展开阶段：预测 16 维基内更新和 121 波段测量零空间更新。"""

    def __init__(self, x_reference: Tensor, residual_reference: Tensor, use_memory: bool):
        super().__init__()
        self.use_memory = use_memory
        self.refiner = BasisRefiner(x_reference, residual_reference, rank=SPECTRAL_BASIS_RANK)
        self.coefficient_pyramid = CoefficientPyramid()
        self.response_encoder = ResponseEncoder()
        self.coarse_attention = ScaleAttention(64, window=8, use_memory=use_memory)
        self.coarse_to_middle = StrictPixelShuffleUpsample(64, 32)
        self.middle_skip_fusion = StrictSkipFusion(32)
        self.middle_attention = ScaleAttention(32, window=8, use_memory=use_memory)
        self.middle_to_fine = StrictPixelShuffleUpsample(32, 16)
        self.fine_skip_fusion = StrictSkipFusion(16)
        self.fine_attention = ScaleAttention(16, window=4, use_memory=use_memory)
        self.coefficient_output = nn.Conv2d(16, 16, 1, bias=False)
        self.orthogonal_residual = OrthogonalResidualAttention(residual_reference)
        nn.init.zeros_(self.coefficient_output.weight)

    @staticmethod
    def _project(basis: Tensor, cube: Tensor) -> Tensor:
        return torch.einsum("blk,blhw->bkhw", basis, cube)

    def forward(self, physical_cube: Tensor, previous_basis: Tensor, raw_phi: Tensor,
                previous_stage_cube: Tensor | None, collect_diagnostics: bool = False) -> dict:
        if self.use_memory != (previous_stage_cube is not None):
            raise ValueError("Stage 1 不得使用 Memory；Stage 2-5 必须提供上一阶段完整 Z")
        basis, basis_delta = self.refiner(previous_basis, physical_cube)
        coefficients = self._project(basis, physical_cube)
        # 新增残差分支必须真正读取基外内容；BF16 累加会留下不可忽略的基内泄漏。
        # 这里不改变原系数路径，只为残差分支在 FP32 中独立计算正交补。
        with torch.autocast(device_type=physical_cube.device.type, enabled=False):
            basis_fp32 = basis.float()
            physical_fp32 = physical_cube.float()
            residual_coefficients = self._project(basis_fp32, physical_fp32)
            basis_reconstruction = torch.einsum(
                "blk,bkhw->blhw", basis_fp32, residual_coefficients
            )
            orthogonal_residual_state = physical_fp32 - basis_reconstruction
        psi = self._project(basis, raw_phi / RELATION_PHI_REFERENCE)
        fine, middle, coarse = self.coefficient_pyramid(coefficients)
        psi_fine, psi_middle, psi_coarse = self.response_encoder(psi)

        memory_fine = memory_middle = memory_coarse = None
        if previous_stage_cube is not None:
            memory_coefficients = self._project(basis, previous_stage_cube)
            memory_fine, memory_middle, memory_coarse = self.coefficient_pyramid(memory_coefficients)

        coarse_hidden, coarse_diag = self.coarse_attention(
            coarse, psi_coarse, memory_coarse, return_diagnostics=True)
        middle_input = self.middle_skip_fusion(self.coarse_to_middle(coarse_hidden), middle)
        middle_hidden, middle_diag = self.middle_attention(
            middle_input, psi_middle, memory_middle, return_diagnostics=True)
        fine_input = self.fine_skip_fusion(self.middle_to_fine(middle_hidden), fine)
        fine_hidden, fine_diag = self.fine_attention(
            fine_input, psi_fine, memory_fine, return_diagnostics=True)

        coefficient_update = self.coefficient_output(fine_hidden)
        orthogonal_residual_update, phi_perp, residual_diagnostics = self.orthogonal_residual(
            orthogonal_residual_state, basis, raw_phi, return_diagnostics=True
        )
        output_cube = (physical_cube
                       + torch.einsum("blk,bkhw->blhw", basis, coefficient_update)
                       + orthogonal_residual_update)
        with torch.autocast(device_type=basis.device.type, enabled=False):
            basis_fp32 = basis.float()
            identity = torch.eye(SPECTRAL_BASIS_RANK, device=basis.device, dtype=torch.float32)
            orthogonality_error = (basis_fp32.transpose(1, 2) @ basis_fp32 - identity).abs().amax()
        diagnostics = {
            "basis_orthogonality_error": orthogonality_error,
            "basis_delta_frobenius": basis_delta.float().flatten(1).norm(dim=1).amax(),
            "coefficient_update_rms": coefficient_update.float().square().mean().sqrt(),
            "psi_rms_fine": psi_fine.float().square().mean().sqrt(),
            "psi_rms_middle": psi_middle.float().square().mean().sqrt(),
            "psi_rms_coarse": psi_coarse.float().square().mean().sqrt(),
            "memory_effect": (coarse_diag["memory_output_rms"] + middle_diag["memory_output_rms"]
                              + fine_diag["memory_output_rms"]) / 3.0,
            "stage_output_rms": output_cube.float().square().mean().sqrt(),
            **residual_diagnostics,
        }
        if collect_diagnostics:
            diagnostics.update({
                "coarse_attention_update_rms": coarse_diag["attention_update_rms"],
                "middle_attention_update_rms": middle_diag["attention_update_rms"],
                "fine_attention_update_rms": fine_diag["attention_update_rms"],
            })
        return {"cube": output_cube, "basis": basis, "coefficients": coefficients,
                "coefficient_update": coefficient_update, "psi": psi,
                "orthogonal_residual_state": orthogonal_residual_state,
                "orthogonal_residual_update": orthogonal_residual_update,
                "phi_perp": phi_perp,
                "scale_shapes": (fine.shape, middle.shape, coarse.shape), "diagnostics": diagnostics}
