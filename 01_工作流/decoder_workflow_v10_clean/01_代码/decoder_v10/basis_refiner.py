"""样本自适应正交光谱基更新。"""
import torch
from torch import Tensor, nn

class BasisRefiner(nn.Module):
    def __init__(self, x_reference: Tensor, residual_reference: Tensor, rank: int = 16):
        super().__init__()
        if x_reference.shape != (121,) or residual_reference.shape != (121,):
            raise ValueError("基描述参考必须为两个 [121] 向量")
        self.rank = rank
        self.register_buffer("x_descriptor_reference", x_reference.float().clamp_min(1e-8))
        self.register_buffer("residual_descriptor_reference", residual_reference.float().clamp_min(1e-8))
        self.slot_mlp = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))
        self.wavelength_filter = nn.Conv1d(rank, rank, 5, padding=2, groups=rank, bias=False)
        nn.init.zeros_(self.slot_mlp[-1].weight)
        nn.init.zeros_(self.slot_mlp[-1].bias)

    def forward(self, previous_basis: Tensor, physical_cube: Tensor) -> tuple[Tensor, Tensor]:
        cube = physical_cube.float()
        basis = previous_basis.float()
        coefficients = torch.einsum("blk,blhw->bkhw", basis, cube)
        reconstruction = torch.einsum("blk,bkhw->blhw", basis, coefficients)
        residual = cube - reconstruction
        mean_x = cube.mean(dim=(-2, -1)) / self.x_descriptor_reference
        rms_x = torch.sqrt(cube.square().mean(dim=(-2, -1)) + 1e-8) / self.x_descriptor_reference
        mean_r = residual.mean(dim=(-2, -1)) / self.residual_descriptor_reference
        rms_r = torch.sqrt(residual.square().mean(dim=(-2, -1)) + 1e-8) / self.residual_descriptor_reference
        descriptor = torch.stack(
            (
                basis,
                mean_x[:, :, None].expand_as(basis),
                rms_x[:, :, None].expand_as(basis),
                mean_r[:, :, None].expand_as(basis),
                rms_r[:, :, None].expand_as(basis),
            ),
            dim=-1,
        )
        raw_delta = self.slot_mlp(descriptor).squeeze(-1).transpose(1, 2)
        raw_delta = self.wavelength_filter(raw_delta).transpose(1, 2)
        norm = raw_delta.flatten(1).norm(dim=1).view(-1, 1, 1)
        delta = 0.1 * raw_delta / (norm + 0.1)
        # QR 必须明确退出 BF16 autocast，否则正交误差会被量化到约 1/256。
        with torch.autocast(device_type=previous_basis.device.type, enabled=False):
            q, r = torch.linalg.qr((basis + delta.float()).float(), mode="reduced")
            diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
            signs = torch.where(diagonal >= 0, torch.ones_like(diagonal), -torch.ones_like(diagonal))
            updated = q * signs[:, None, :]
        return updated.to(previous_basis.dtype), delta.to(previous_basis.dtype)
