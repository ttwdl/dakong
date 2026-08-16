"""严格 slot-major 系数金字塔与无跨像素上采样。"""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

class SlotwiseLinearDownsample(nn.Module):
    def __init__(self, input_slots: int, input_slot_channels: int, output_slot_channels: int):
        super().__init__()
        self.input_slots = input_slots
        self.input_slot_channels = input_slot_channels
        self.output_slots = input_slots * 4
        self.output_slot_channels = output_slot_channels
        self.slot_projection = nn.Conv2d(input_slot_channels, output_slot_channels, 1, bias=False)

    def forward(self, value: Tensor) -> Tensor:
        batch, channels, height, width = value.shape
        if channels != self.input_slots * self.input_slot_channels:
            raise ValueError("槽位通道数与合同不一致")
        if height % 2 or width % 2:
            raise ValueError("严格槽位下采样要求高宽能被 2 整除")
        slots = value.reshape(batch * self.input_slots, self.input_slot_channels, height, width)
        children = F.pixel_unshuffle(slots, 2)
        children = children.reshape(
            batch * self.input_slots, self.input_slot_channels, 4, height // 2, width // 2
        ).permute(0, 2, 1, 3, 4)
        children = children.reshape(batch * self.output_slots, self.input_slot_channels, height // 2, width // 2)
        children = self.slot_projection(children)
        return children.reshape(batch, self.output_slots * self.output_slot_channels, height // 2, width // 2)

class CoefficientPyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_middle = SlotwiseLinearDownsample(1, 16, 8)
        self.to_coarse = SlotwiseLinearDownsample(4, 8, 4)
    def forward(self, coefficients: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        fine = coefficients
        middle = self.to_middle(fine)
        coarse = self.to_coarse(middle)
        return fine, middle, coarse

class StrictPixelShuffleUpsample(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.expand = nn.Conv2d(input_channels, output_channels * 4, 1, bias=False)
        self.shuffle = nn.PixelShuffle(2)
    def forward(self, value: Tensor) -> Tensor:
        return F.gelu(self.shuffle(self.expand(value)))

class StrictSkipFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.project = nn.Conv2d(channels * 2, channels, 1, bias=False)
    def forward(self, upsampled: Tensor, skip: Tensor) -> Tensor:
        if upsampled.shape != skip.shape:
            raise ValueError("上采样结果与 skip 尺寸不一致")
        return F.gelu(self.project(torch.cat((upsampled, skip), dim=1)))
