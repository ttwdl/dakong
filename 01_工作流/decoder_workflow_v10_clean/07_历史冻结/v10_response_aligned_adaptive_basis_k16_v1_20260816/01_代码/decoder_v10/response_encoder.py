"""Psi 响应编码器：不使用 bias、GELU、LayerNorm 或动态归一化。"""
from torch import Tensor, nn
from .coefficient_pyramid import SlotwiseLinearDownsample

class ResponseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine_projection = nn.Conv2d(16, 16, 1, bias=False)
        self.to_middle = SlotwiseLinearDownsample(1, 16, 8)
        self.to_coarse = SlotwiseLinearDownsample(4, 8, 4)
    def forward(self, psi: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        fine = self.fine_projection(psi)
        middle = self.to_middle(fine)
        coarse = self.to_coarse(middle)
        return fine, middle, coarse
