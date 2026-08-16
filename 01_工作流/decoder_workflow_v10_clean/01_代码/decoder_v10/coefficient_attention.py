"""Psi-conditioned 局部空间 Softmax Attention。"""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

class PixelChannelLayerNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
    def forward(self, value: Tensor) -> Tensor:
        return self.norm(value.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class FeedForward(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = channels * 4
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False), nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)

class ScaleAttention(nn.Module):
    def __init__(self, channels: int, window: int, use_memory: bool):
        super().__init__()
        self.channels = channels
        self.window = window
        self.use_memory = use_memory
        self.norm_current = PixelChannelLayerNorm(channels)
        self.norm_memory = PixelChannelLayerNorm(channels) if use_memory else None
        self.query = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.self_key = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.self_value = nn.Conv2d(channels, channels, 1, bias=False)
        if use_memory:
            self.memory_key = nn.Conv2d(channels * 2, channels, 1, bias=False)
            self.memory_value = nn.Conv2d(channels, channels, 1, bias=False)
            self.fusion = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.norm_ffn = PixelChannelLayerNorm(channels)
        self.ffn = FeedForward(channels)

    def _pack(self, value: Tensor) -> Tensor:
        batch, channels, height, width = value.shape
        window = self.window
        if height % window or width % window:
            raise ValueError("Attention 输入尺寸必须能被窗口整除")
        return value.reshape(batch, channels, height // window, window, width // window, window).permute(
            0, 2, 4, 3, 5, 1
        ).reshape(-1, 1, window * window, channels)

    def _unpack(self, value: Tensor, shape: tuple[int, int, int, int]) -> Tensor:
        batch, channels, height, width = shape
        window = self.window
        return value.reshape(batch, height // window, width // window, window, window, channels).permute(
            0, 5, 1, 3, 2, 4
        ).reshape(batch, channels, height, width)

    def _attention(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        output = F.scaled_dot_product_attention(
            self._pack(query), self._pack(key), self._pack(value), dropout_p=0.0, is_causal=False
        )
        return self._unpack(output, query.shape)

    def forward(self, current: Tensor, condition: Tensor, memory: Tensor | None,
                return_diagnostics: bool = False):
        normalized = self.norm_current(current)
        relation = torch.cat((normalized, condition), dim=1)
        query = self.query(relation)
        self_output = self._attention(query, self.self_key(relation), self.self_value(normalized))
        if self.use_memory:
            if memory is None or self.norm_memory is None:
                raise ValueError("第二阶段以后必须提供 Memory")
            memory_normalized = self.norm_memory(memory)
            memory_relation = torch.cat((memory_normalized, condition), dim=1)
            memory_output = self._attention(
                query, self.memory_key(memory_relation), self.memory_value(memory_normalized)
            )
            attention_output = self.fusion(torch.cat((self_output, memory_output), dim=1))
        else:
            if memory is not None:
                raise ValueError("第一阶段不得提供 Memory")
            attention_output = self_output
            memory_output = torch.zeros((), device=current.device, dtype=current.dtype)
        updated = current + attention_output
        output = updated + self.ffn(self.norm_ffn(updated))
        if not return_diagnostics:
            return output
        return output, {
            "self_output_rms": self_output.float().square().mean().sqrt(),
            "memory_output_rms": memory_output.float().square().mean().sqrt(),
            "attention_update_rms": attention_output.float().square().mean().sqrt(),
        }
