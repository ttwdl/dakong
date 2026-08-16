"""显式基外、测量零空间残差修复。"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contracts import RELATION_PHI_REFERENCE, WAVELENGTHS


class NonAffinePixelLayerNorm(nn.Module):
    """逐像素通道归一化；无 affine，保证零内容仍为零。"""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels

    def forward(self, value: Tensor) -> Tensor:
        normalized = F.layer_norm(
            value.permute(0, 2, 3, 1), (self.channels,), weight=None, bias=None
        )
        return normalized.permute(0, 3, 1, 2)


class BiasFreeFeedForward(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = channels * 4
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class OrthogonalResidualAttention(nn.Module):
    """从完整基外残差预测不改变基系数、也不改变测量的 121 波段更新。"""

    def __init__(self, residual_reference: Tensor, channels: int = 32, window: int = 4):
        super().__init__()
        if residual_reference.shape != (WAVELENGTHS,):
            raise ValueError("residual_reference 必须为 [121]")
        if bool((residual_reference <= 0).any()):
            raise ValueError("residual_reference 必须严格为正")
        self.channels = channels
        self.window = window
        self.projection_epsilon = 1e-12
        self.register_buffer("residual_reference", residual_reference.float())
        self.content_projection = nn.Conv2d(WAVELENGTHS, channels, 1, bias=False)
        self.condition_projection = nn.Conv2d(WAVELENGTHS, channels, 1, bias=False)
        self.norm_content = NonAffinePixelLayerNorm(channels)
        self.query = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.key = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm_ffn = NonAffinePixelLayerNorm(channels)
        self.ffn = BiasFreeFeedForward(channels)
        self.output_projection = nn.Conv2d(channels, WAVELENGTHS, 1, bias=False)
        nn.init.zeros_(self.output_projection.weight)

    def _pack(self, value: Tensor) -> Tensor:
        batch, channels, height, width = value.shape
        if height % self.window or width % self.window:
            raise ValueError("残差 Attention 输入尺寸必须能被 4x4 窗口整除")
        return value.reshape(
            batch, channels, height // self.window, self.window, width // self.window, self.window
        ).permute(0, 2, 4, 3, 5, 1).reshape(-1, 1, self.window * self.window, channels)

    def _unpack(self, value: Tensor, shape: tuple[int, int, int, int]) -> Tensor:
        batch, channels, height, width = shape
        return value.reshape(
            batch, height // self.window, width // self.window,
            self.window, self.window, channels
        ).permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, height, width)

    @staticmethod
    def _basis_projection(basis: Tensor, value: Tensor) -> Tensor:
        coefficients = torch.einsum("blk,blhw->bkhw", basis, value)
        return torch.einsum("blk,bkhw->blhw", basis, coefficients)

    def _double_projection(self, candidate: Tensor, basis: Tensor,
                           raw_phi: Tensor) -> tuple[Tensor, Tensor]:
        # 解析约束在 FP32 中执行，避免 BF16 破坏正交性和测量零空间。
        device_type = candidate.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            basis_fp32 = basis.float()
            candidate_fp32 = candidate.float()
            phi_fp32 = raw_phi.float()
            candidate_outside = candidate_fp32 - self._basis_projection(basis_fp32, candidate_fp32)
            phi_outside = phi_fp32 - self._basis_projection(basis_fp32, phi_fp32)
            denominator = phi_outside.square().sum(dim=1, keepdim=True)
            numerator = (phi_outside * candidate_outside).sum(dim=1, keepdim=True)
            coefficient = torch.where(
                denominator > self.projection_epsilon,
                numerator / denominator.clamp_min(self.projection_epsilon),
                torch.zeros_like(numerator),
            )
            update = candidate_outside - phi_outside * coefficient
        return update.to(candidate.dtype), phi_outside.to(candidate.dtype)

    def forward(self, residual: Tensor, basis: Tensor, raw_phi: Tensor,
                return_diagnostics: bool = False):
        reference = self.residual_reference.to(residual.dtype)[None, :, None, None]
        content = self.content_projection(residual / reference)
        with torch.autocast(device_type=residual.device.type, enabled=False):
            basis_fp32 = basis.float()
            phi_fp32 = raw_phi.float()
            phi_outside = phi_fp32 - self._basis_projection(basis_fp32, phi_fp32)
        condition = self.condition_projection(
            phi_outside.to(residual.dtype) / RELATION_PHI_REFERENCE
        )
        normalized = self.norm_content(content)
        relation = torch.cat((normalized, condition), dim=1)
        query, key = self.query(relation), self.key(relation)
        value = self.value(normalized)
        attended = F.scaled_dot_product_attention(
            self._pack(query), self._pack(key), self._pack(value),
            dropout_p=0.0, is_causal=False,
        )
        attended = self._unpack(attended, query.shape)
        updated = content + attended
        hidden = updated + self.ffn(self.norm_ffn(updated))
        candidate = self.output_projection(hidden) * reference
        residual_update, phi_outside = self._double_projection(candidate, basis, raw_phi)
        if not return_diagnostics:
            return residual_update, phi_outside
        with torch.autocast(device_type=residual.device.type, enabled=False):
            projected = torch.einsum("blk,blhw->bkhw", basis.float(), residual_update.float())
            state_projected = torch.einsum("blk,blhw->bkhw", basis.float(), residual.float())
            measurement_effect = (raw_phi.float() * residual_update.float()).sum(dim=1)
        diagnostics = {
            "residual_state_rms": residual.float().square().mean().sqrt(),
            "residual_update_rms": residual_update.float().square().mean().sqrt(),
            "residual_projection_error": projected.abs().amax(),
            "residual_measurement_effect": measurement_effect.abs().amax(),
            "stage_basis_outside_error": state_projected.abs().amax(),
        }
        return residual_update, phi_outside, diagnostics
