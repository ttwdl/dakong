"""V9 Clean 的空间注意力核心与 concat-Q/K 光谱注意力。

本文件不构造完整 stage 或完整模型。严格空间金字塔和唯一 stage 定义在
``strict_sensing_aligned.py``，避免保留可误调用的旧模型路径。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..contracts import SPECTRAL_QK_WIDTH, SPECTRAL_RMS_EPSILON
from .common_blocks import (
    BANDS,
)


FINE_CHANNELS = 24
MIDDLE_CHANNELS = 48
COARSE_CHANNELS = 96
FINE_WINDOW = 4
MIDDLE_SHUFFLE_SLOT = 16
COARSE_WINDOW = 8
SPECTRAL_WINDOW = 4
# 256×256 输入共有4096个光谱窗口；默认一次向量化计算，避免 Python 分块循环拖慢GPU。
SPECTRAL_WINDOW_CHUNK = 4096
class PixelChannelLayerNorm(nn.Module):
    """逐像素只沿通道归一化，绝不跨 H×W 统计。"""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim != 4 or value.shape[1] != self.channels:
            raise ValueError(f"逐像素LayerNorm要求[B,{self.channels},H,W]")
        mean = value.mean(dim=1, keepdim=True)
        variance = (value - mean).square().mean(dim=1, keepdim=True)
        normalized = (value - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight + self.bias

class SpatialAttention(nn.Module):
    """局部或槽位重排空间 Self/Memory 注意力，Phi 只进入 Q/K。"""

    def __init__(
        self,
        channels: int,
        *,
        use_memory: bool,
        window_size: int,
        shuffle_slots: bool = False,
        use_phi: bool = True,
    ):
        super().__init__()
        self.channels = int(channels)
        self.use_memory = bool(use_memory)
        self.window_size = int(window_size)
        self.shuffle_slots = bool(shuffle_slots)
        self.use_phi = bool(use_phi)
        self.scale = self.channels ** -0.5

        qk_input_channels = channels * 2 if self.use_phi else channels
        self.query = nn.Conv2d(qk_input_channels, channels, 1, bias=False)
        self.self_key = nn.Conv2d(qk_input_channels, channels, 1, bias=False)
        self.self_value = nn.Conv2d(channels, channels, 1, bias=False)
        if use_memory:
            self.memory_key = nn.Conv2d(qk_input_channels, channels, 1, bias=False)
            self.memory_value = nn.Conv2d(channels, channels, 1, bias=False)
            self.fusion = nn.Conv2d(channels * 2, channels, 1, bias=False)
        else:
            self.memory_key = None
            self.memory_value = None
            self.fusion = nn.Conv2d(channels, channels, 1, bias=False)
        # 历史版本在 fusion 后还有一个同维度 1x1 线性投影。两层之间没有
        # 激活、归一化或门控，因此它不增加函数表达能力。1.1.0 删除该参数层，
        # 直接把 fusion 结果作为 Attention 更新量。
        #
        self.last_debug: dict[str, Tensor] = {}

    def _windows(self, value: Tensor) -> Tensor:
        batch, channels, height, width = value.shape
        size = self.window_size
        shaped = value.reshape(batch, channels, height // size, size, width // size, size)
        if self.shuffle_slots:
            # 每个固定槽位跨所有16×16大格组成一条非局部序列。
            return shaped.permute(0, 3, 5, 2, 4, 1).reshape(
                -1, (height // size) * (width // size), channels
            )
        return shaped.permute(0, 2, 4, 3, 5, 1).reshape(-1, size * size, channels)

    def _restore(self, value: Tensor, batch: int, height: int, width: int) -> Tensor:
        size = self.window_size
        if self.shuffle_slots:
            return value.reshape(batch, size, size, height // size, width // size, -1).permute(
                0, 5, 3, 1, 4, 2
            ).reshape(batch, -1, height, width)
        return value.reshape(batch, height // size, width // size, size, size, -1).permute(
            0, 5, 1, 3, 2, 4
        ).reshape(batch, -1, height, width)

    def _attend(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        weights = torch.softmax(
            (query.float() @ key.float().transpose(-2, -1)) * self.scale,
            dim=-1,
        ).to(value.dtype)
        return weights @ value

    def forward(self, feature: Tensor, memory: Tensor | None, condition: Tensor | None) -> Tensor:
        if feature.shape[1] != self.channels:
            raise ValueError("空间特征通道数与当前注意力合同不一致")
        if self.use_phi and (condition is None or feature.shape != condition.shape):
            raise ValueError("启用空间 Phi 时，特征与同尺度 Phi 条件必须同形")
        if feature.shape[-2] % self.window_size or feature.shape[-1] % self.window_size:
            raise ValueError("空间特征高宽不能被当前窗口或槽位大小整除")
        if self.use_memory and (memory is None or memory.shape != feature.shape):
            raise ValueError("第二阶段以后必须传入同尺度空间内部隐藏状态")
        if not self.use_memory and memory is not None:
            raise ValueError("第一阶段不得传入虚构空间记忆")

        batch, _, height, width = feature.shape
        current_qk_input = torch.cat((feature, condition), dim=1) if self.use_phi else feature
        query = self._windows(self.query(current_qk_input))
        self_key = self._windows(self.self_key(current_qk_input))
        self_value = self._windows(self.self_value(feature))
        self_result = self._restore(self._attend(query, self_key, self_value), batch, height, width)

        if self.use_memory:
            assert memory is not None and self.memory_key is not None and self.memory_value is not None
            memory_qk_input = torch.cat((memory, condition), dim=1) if self.use_phi else memory
            memory_key = self._windows(self.memory_key(memory_qk_input))
            memory_value = self._windows(self.memory_value(memory))
            memory_result = self._restore(
                self._attend(query, memory_key, memory_value), batch, height, width
            )
            fused = self.fusion(torch.cat((self_result, memory_result), dim=1))
            self.last_debug = {"self_rms": self_result.float().square().mean().sqrt().detach(), "memory_rms": memory_result.float().square().mean().sqrt().detach()}
        else:
            fused = self.fusion(self_result)
            self.last_debug = {"self_rms": self_result.float().square().mean().sqrt().detach()}
        return fused


class SpectralSoftmaxAttention(nn.Module):
    """4×4窗口内使用原生16槽 Q/K 的121波段完整 Softmax 注意力。"""

    def __init__(
        self,
        *,
        use_memory: bool,
        chunk_size: int = SPECTRAL_WINDOW_CHUNK,
        use_phi: bool = True,
    ):
        super().__init__()
        self.use_memory = bool(use_memory)
        self.use_phi = bool(use_phi)
        self.chunk_size = int(chunk_size)
        spatial_slots = SPECTRAL_WINDOW * SPECTRAL_WINDOW
        # Q/K 的条件方式与空间分支一致：先拼接内容和标定，再联合投影。
        # 注意力算子本身不同：这里沿121个波长 token 做标准Softmax注意力。
        # 每个波长 token 的16个内容槽与16个 Phi 槽拼成32维，再回到
        # 原生16槽关系宽度。Q/K 投影内部没有激活或额外归一化。
        descriptor_width = spatial_slots * 2 if self.use_phi else spatial_slots
        self.query = nn.Linear(descriptor_width, SPECTRAL_QK_WIDTH, bias=False)
        self.self_key = nn.Linear(descriptor_width, SPECTRAL_QK_WIDTH, bias=False)
        if use_memory:
            self.memory_key = nn.Linear(descriptor_width, SPECTRAL_QK_WIDTH, bias=False)
            self.fusion = nn.Conv2d(BANDS * 2, BANDS, 1, groups=BANDS, bias=False)
        else:
            self.memory_key = None
            self.fusion = nn.Conv2d(BANDS, BANDS, 1, groups=BANDS, bias=False)
        self.norm_ffn = PixelChannelLayerNorm(BANDS)
        self.ffn = nn.Sequential(
            nn.Conv2d(BANDS, BANDS * 4, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(BANDS * 4, BANDS, 1, bias=False),
        )
        self.output = nn.Conv2d(BANDS, BANDS, 1, groups=BANDS, bias=False)
        self.last_debug_shapes: dict[str, tuple[int, ...]] = {}
        self.last_debug_scales: dict[str, Tensor] = {}

    @staticmethod
    def normalize_window_content(value: Tensor) -> Tensor:
        """每个[121,16]窗口只用一个FP32 RMS，不改变内部相对比例。"""

        scale = torch.sqrt(
            value.float().square().mean(dim=(-2, -1), keepdim=True)
            + SPECTRAL_RMS_EPSILON
        )
        return (value.float() / scale).to(value.dtype)

    @staticmethod
    def _pair_by_band(first: Tensor, second: Tensor) -> Tensor:
        batch, bands, height, width = first.shape
        return torch.stack((first, second), dim=2).reshape(batch, bands * 2, height, width)

    def partition_windows(self, value: Tensor) -> tuple[Tensor, tuple[int, int, int, int, int]]:
        """[B,121,H,W] -> [B*Nw,121,16]，16个位置不平均。"""

        batch, bands, height, width = value.shape
        pad_h = (-height) % SPECTRAL_WINDOW
        pad_w = (-width) % SPECTRAL_WINDOW
        padded = F.pad(value, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else value
        padded_h, padded_w = padded.shape[-2:]
        windows = padded.reshape(
            batch,
            bands,
            padded_h // SPECTRAL_WINDOW,
            SPECTRAL_WINDOW,
            padded_w // SPECTRAL_WINDOW,
            SPECTRAL_WINDOW,
        ).permute(0, 2, 4, 1, 3, 5).reshape(-1, bands, SPECTRAL_WINDOW * SPECTRAL_WINDOW)
        return windows, (batch, height, width, padded_h, padded_w)

    def restore_windows(self, windows: Tensor, shape_info: tuple[int, int, int, int, int]) -> Tensor:
        batch, height, width, padded_h, padded_w = shape_info
        restored = windows.reshape(
            batch,
            padded_h // SPECTRAL_WINDOW,
            padded_w // SPECTRAL_WINDOW,
            BANDS,
            SPECTRAL_WINDOW,
            SPECTRAL_WINDOW,
        ).permute(0, 3, 1, 4, 2, 5).reshape(batch, BANDS, padded_h, padded_w)
        return restored[..., :height, :width]

    @staticmethod
    def _softmax_attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        return F.scaled_dot_product_attention(
            query.unsqueeze(1),
            key.unsqueeze(1),
            value.unsqueeze(1),
            dropout_p=0.0,
            is_causal=False,
        ).squeeze(1)

    def _process_chunk(self, image: Tensor, phi: Tensor, memory: Tensor | None) -> tuple[Tensor, Tensor | None]:
        normalized_image = self.normalize_window_content(image)
        query_input = (
            torch.cat((normalized_image, phi), dim=-1)
            if self.use_phi
            else normalized_image
        )
        self_key_input = query_input
        query = self.query(query_input)
        self_key = self.self_key(self_key_input)
        self_result = self._softmax_attention(query, self_key, normalized_image)
        if not self.use_memory:
            return self_result, None
        assert memory is not None and self.memory_key is not None
        normalized_memory = self.normalize_window_content(memory)
        memory_key_input = (
            torch.cat((normalized_memory, phi), dim=-1)
            if self.use_phi
            else normalized_memory
        )
        memory_key = self.memory_key(memory_key_input)
        return self_result, self._softmax_attention(query, memory_key, normalized_memory)

    def forward(self, cube: Tensor, memory: Tensor | None, response: Tensor) -> tuple[Tensor, Tensor]:
        if cube.shape != response.shape or cube.shape[1] != BANDS:
            raise ValueError("光谱分支要求 cube 与 Phi 同为 [B,121,H,W]")
        if self.use_memory and (memory is None or memory.shape != cube.shape):
            raise ValueError("第二阶段以后必须传入全分辨率光谱内部隐藏状态")
        if not self.use_memory and memory is not None:
            raise ValueError("第一阶段不得传入虚构光谱记忆")

        image_windows, shape_info = self.partition_windows(cube)
        phi_windows, _ = self.partition_windows(response)
        memory_windows = self.partition_windows(memory)[0] if memory is not None else None
        self_parts: list[Tensor] = []
        memory_parts: list[Tensor] = []
        for start in range(0, image_windows.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, image_windows.shape[0])
            self_result, memory_result = self._process_chunk(
                image_windows[start:end],
                phi_windows[start:end],
                memory_windows[start:end] if memory_windows is not None else None,
            )
            self_parts.append(self_result)
            if memory_result is not None:
                memory_parts.append(memory_result)

        self_result = self.restore_windows(torch.cat(self_parts, dim=0), shape_info)
        if self.use_memory:
            memory_result = self.restore_windows(torch.cat(memory_parts, dim=0), shape_info)
            attention_update = self.fusion(self._pair_by_band(self_result, memory_result))
            self.last_debug_scales = {"self_rms": self_result.float().square().mean().sqrt().detach(), "memory_rms": memory_result.float().square().mean().sqrt().detach()}
        else:
            attention_update = self.fusion(self_result)
            self.last_debug_scales = {"self_rms": self_result.float().square().mean().sqrt().detach()}
        # 两次残差保留原始物理内容；输出只读取纯更新，避免重复写回 X_t。
        attention_hidden = cube + attention_update
        ffn_update = self.ffn(self.norm_ffn(attention_hidden))
        total_update = attention_update + ffn_update
        hidden = cube + total_update
        residual = self.output(total_update)
        self.last_debug_shapes = {
            "window_descriptor": tuple(image_windows.shape),
            "qk_input": (
                image_windows.shape[0],
                BANDS,
                SPECTRAL_WINDOW**2 * (2 if self.use_phi else 1),
            ),
            "query_key": (image_windows.shape[0], BANDS, SPECTRAL_QK_WIDTH),
            "softmax_relation": (image_windows.shape[0], BANDS, BANDS),
            "spectral_ffn": (cube.shape[0], BANDS * 4, cube.shape[-2], cube.shape[-1]),
        }
        return residual, hidden

