"""V6 Clean：全分辨率低秩光谱注意力、无动量的空间—光谱展开网络。

阅读顺序：PhiConditionPyramid -> SpatialAttention -> LowRankSpectralAttention
-> SpatialSpectralPrior -> FullV6Model。Clean/Mixed 仅是实验身份，不进入计算图。
"""

from __future__ import annotations

from typing import TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .common_blocks import (
    BANDS,
    HSTFeedForward,
    HyPaNet,
    PixelShuffleUpsample,
    PixelUnshuffleDownsample,
    ReconstructionOutput,
    SkipFusion,
    SystemMetadata,
    check_inputs,
    group_norm,
    hqs_data_update,
    physical_initial,
)


PROJECT_VERSION = "1.0.0"
FINE_CHANNELS = 24
MIDDLE_CHANNELS = 48
COARSE_CHANNELS = 96
FINE_WINDOW = 4
MIDDLE_SHUFFLE_SLOT = 16
COARSE_WINDOW = 8
SPECTRAL_WINDOW = 4
SPECTRAL_RANK = 24
# 256×256 输入共有4096个光谱窗口；默认一次向量化计算，避免 Python 分块循环拖慢GPU。
SPECTRAL_WINDOW_CHUNK = 4096

EXPERIMENTS: dict[str, dict[str, int | str]] = {
    "v6_5stage_clean": {"stages": 5, "noise_identity": "clean"},
    "v6_7stage_clean": {"stages": 7, "noise_identity": "clean"},
    "v6_5stage_mixed": {"stages": 5, "noise_identity": "mixed"},
    "v6_7stage_mixed": {"stages": 7, "noise_identity": "mixed"},
}

SpatialHiddenState: TypeAlias = tuple[Tensor, Tensor, Tensor]
SpectralHiddenState: TypeAlias = Tensor
PhiConditionPyramid: TypeAlias = tuple[Tensor, Tensor, Tensor]


class PhiConditionPyramid(nn.Module):
    """逐像素编码 Phi 后重排槽位；不对原始 Phi 做归一化或空间平均。"""

    def __init__(self):
        super().__init__()
        self.fine_pixel_projection = nn.Conv2d(BANDS, FINE_CHANNELS, 1, bias=False)
        self.middle_pixel_projection = nn.Conv2d(BANDS, MIDDLE_CHANNELS // 4, 1, bias=False)
        self.coarse_pixel_projection = nn.Conv2d(BANDS, COARSE_CHANNELS // 16, 1, bias=False)

    @staticmethod
    def _position_major_unshuffle(value: Tensor, scale: int) -> Tensor:
        """把 PixelUnshuffle 的通道优先顺序改为与空间特征一致的位置优先顺序。"""

        batch, channels, height, width = value.shape
        rearranged = F.pixel_unshuffle(value, scale)
        slots = scale * scale
        return rearranged.reshape(
            batch, channels, slots, height // scale, width // scale
        ).permute(0, 2, 1, 3, 4).reshape(
            batch, slots * channels, height // scale, width // scale
        )

    def forward(self, response: Tensor) -> PhiConditionPyramid:
        if response.shape[1] != BANDS or response.shape[-2] % 16 or response.shape[-1] % 16:
            raise ValueError("Phi 必须为 [B,121,H,W]，且高宽能被16整除")
        fine = F.gelu(self.fine_pixel_projection(response))
        middle = self._position_major_unshuffle(
            F.gelu(self.middle_pixel_projection(response)), 2
        )
        # 空间特征的 Coarse 是连续两次 2× PixelUnshuffle，因此 Phi 也必须按
        # 完全相同的嵌套槽位顺序重排；一次 4× 虽然尺寸相同，但通道次序不同。
        coarse = self._position_major_unshuffle(
            self._position_major_unshuffle(
                F.gelu(self.coarse_pixel_projection(response)), 2
            ),
            2,
        )
        return fine, middle, coarse


class SpatialAttention(nn.Module):
    """局部或槽位重排空间 Self/Memory 注意力，Phi 只进入 Q/K。"""

    def __init__(
        self,
        channels: int,
        *,
        use_memory: bool,
        window_size: int,
        shuffle_slots: bool = False,
    ):
        super().__init__()
        self.channels = int(channels)
        self.use_memory = bool(use_memory)
        self.window_size = int(window_size)
        self.shuffle_slots = bool(shuffle_slots)
        self.scale = self.channels ** -0.5

        self.query = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.self_key = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.self_value = nn.Conv2d(channels, channels, 1, bias=False)
        if use_memory:
            self.memory_key = nn.Conv2d(channels * 2, channels, 1, bias=False)
            self.memory_value = nn.Conv2d(channels, channels, 1, bias=False)
            self.fusion = nn.Conv2d(channels * 2, channels, 1, bias=False)
        else:
            self.memory_key = None
            self.memory_value = None
            self.fusion = nn.Conv2d(channels, channels, 1, bias=False)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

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

    def forward(self, feature: Tensor, memory: Tensor | None, condition: Tensor) -> Tensor:
        if feature.shape != condition.shape or feature.shape[1] != self.channels:
            raise ValueError("空间特征与同尺度 Phi 条件必须同形")
        if feature.shape[-2] % self.window_size or feature.shape[-1] % self.window_size:
            raise ValueError("空间特征高宽不能被当前窗口或槽位大小整除")
        if self.use_memory and (memory is None or memory.shape != feature.shape):
            raise ValueError("第二阶段以后必须传入同尺度空间内部隐藏状态")
        if not self.use_memory and memory is not None:
            raise ValueError("第一阶段不得传入虚构空间记忆")

        batch, _, height, width = feature.shape
        query = self._windows(self.query(torch.cat((feature, condition), dim=1)))
        self_key = self._windows(self.self_key(torch.cat((feature, condition), dim=1)))
        self_value = self._windows(self.self_value(feature))
        self_result = self._restore(self._attend(query, self_key, self_value), batch, height, width)

        if self.use_memory:
            assert memory is not None and self.memory_key is not None and self.memory_value is not None
            memory_key = self._windows(self.memory_key(torch.cat((memory, condition), dim=1)))
            memory_value = self._windows(self.memory_value(memory))
            memory_result = self._restore(
                self._attend(query, memory_key, memory_value), batch, height, width
            )
            fused = self.fusion(torch.cat((self_result, memory_result), dim=1))
        else:
            fused = self.fusion(self_result)
        return self.output(fused)


class SpatialBlock(nn.Module):
    """残差注意力加前馈层；归一化只作用于图像特征，不作用于 Phi。"""

    def __init__(self, channels: int, *, use_memory: bool, window_size: int, shuffle_slots: bool = False):
        super().__init__()
        self.use_memory = bool(use_memory)
        self.norm_current = group_norm(channels)
        self.norm_memory = group_norm(channels) if use_memory else None
        self.attention = SpatialAttention(
            channels,
            use_memory=use_memory,
            window_size=window_size,
            shuffle_slots=shuffle_slots,
        )
        self.norm_ffn = group_norm(channels)
        self.ffn = HSTFeedForward(channels)

    def forward(self, feature: Tensor, memory: Tensor | None, condition: Tensor) -> Tensor:
        normalized_memory = self.norm_memory(memory) if self.use_memory and memory is not None else None
        feature = feature + self.attention(self.norm_current(feature), normalized_memory, condition)
        return feature + self.ffn(self.norm_ffn(feature))


class LowRankSpectralAttention(nn.Module):
    """4×4窗口内的121波段 rank24 线性 Self/Memory 注意力。"""

    def __init__(self, *, use_memory: bool, chunk_size: int = SPECTRAL_WINDOW_CHUNK):
        super().__init__()
        self.use_memory = bool(use_memory)
        self.chunk_size = int(chunk_size)
        spatial_slots = SPECTRAL_WINDOW * SPECTRAL_WINDOW
        self.wavelength_embedding = nn.Parameter(torch.zeros(1, BANDS, SPECTRAL_RANK))
        nn.init.trunc_normal_(self.wavelength_embedding, std=0.02)

        self.query_image = nn.Linear(spatial_slots, SPECTRAL_RANK, bias=False)
        self.query_phi = nn.Linear(spatial_slots, SPECTRAL_RANK, bias=False)
        self.self_key_image = nn.Linear(spatial_slots, SPECTRAL_RANK, bias=False)
        self.self_key_phi = nn.Linear(spatial_slots, SPECTRAL_RANK, bias=False)
        if use_memory:
            self.memory_key_hidden = nn.Linear(spatial_slots, SPECTRAL_RANK, bias=False)
            self.memory_key_phi = nn.Linear(spatial_slots, SPECTRAL_RANK, bias=False)
            self.fusion = nn.Conv2d(BANDS * 2, BANDS, 1, groups=BANDS, bias=False)
        else:
            self.memory_key_hidden = None
            self.memory_key_phi = None
            self.fusion = nn.Conv2d(BANDS, BANDS, 1, groups=BANDS, bias=False)
        self.output = nn.Conv2d(BANDS, BANDS, 1, groups=BANDS, bias=False)
        self.last_debug_shapes: dict[str, tuple[int, ...]] = {}

    @staticmethod
    def _feature_map(value: Tensor) -> Tensor:
        return F.elu(value, alpha=1.0) + 1.0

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

    def _linear_attention(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        # 用 FP32 完成归一化，避免 BF16 下分母精度不足。
        q = self._feature_map(query.float())
        k = self._feature_map(key.float())
        v = value.float()
        key_value = k.transpose(-2, -1) @ v  # [N,24,16]，绝不形成 [N,121,121]。
        key_sum = k.sum(dim=-2)
        numerator = q @ key_value
        denominator = torch.einsum("blr,br->bl", q, key_sum).unsqueeze(-1).clamp_min(1e-6)
        return (numerator / denominator).to(value.dtype)

    def _process_chunk(self, image: Tensor, phi: Tensor, memory: Tensor | None) -> tuple[Tensor, Tensor | None]:
        position = self.wavelength_embedding.to(dtype=image.dtype, device=image.device)
        query = self.query_image(image) + self.query_phi(phi) + position
        self_key = self.self_key_image(image) + self.self_key_phi(phi) + position
        self_result = self._linear_attention(query, self_key, image)
        if not self.use_memory:
            return self_result, None
        assert memory is not None and self.memory_key_hidden is not None and self.memory_key_phi is not None
        memory_key = self.memory_key_hidden(memory) + self.memory_key_phi(phi) + position
        return self_result, self._linear_attention(query, memory_key, memory)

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
        else:
            attention_update = self.fusion(self_result)
        # 与空间 Transformer 一致：隐藏状态保留当前光谱描述，再叠加注意力更新。
        # 输出残差只读取更新量，避免把物理输入再次作为大残差写回 X_t。
        hidden = cube + attention_update
        residual = self.output(attention_update)
        self.last_debug_shapes = {
            "window_descriptor": tuple(image_windows.shape),
            "query_key": (image_windows.shape[0], BANDS, SPECTRAL_RANK),
            "compressed_relation": (image_windows.shape[0], SPECTRAL_RANK, SPECTRAL_WINDOW**2),
        }
        return residual, hidden


class SpatialSpectralPrior(nn.Module):
    """24/48/96 空间金字塔与全分辨率 rank24 光谱分支。"""

    def __init__(self, *, use_memory: bool):
        super().__init__()
        self.use_memory = bool(use_memory)
        self.input_projection = nn.Conv2d(BANDS, FINE_CHANNELS, 3, padding=1)
        self.down_to_middle = PixelUnshuffleDownsample(FINE_CHANNELS, MIDDLE_CHANNELS)
        self.down_to_coarse = PixelUnshuffleDownsample(MIDDLE_CHANNELS, COARSE_CHANNELS)
        self.coarse = SpatialBlock(
            COARSE_CHANNELS, use_memory=use_memory, window_size=COARSE_WINDOW
        )
        self.up_to_middle = PixelShuffleUpsample(COARSE_CHANNELS, MIDDLE_CHANNELS)
        self.fuse_middle = SkipFusion(MIDDLE_CHANNELS)
        self.middle = SpatialBlock(
            MIDDLE_CHANNELS,
            use_memory=use_memory,
            window_size=MIDDLE_SHUFFLE_SLOT,
            shuffle_slots=True,
        )
        self.up_to_fine = PixelShuffleUpsample(MIDDLE_CHANNELS, FINE_CHANNELS)
        self.fuse_fine = SkipFusion(FINE_CHANNELS)
        self.fine = SpatialBlock(FINE_CHANNELS, use_memory=use_memory, window_size=FINE_WINDOW)
        self.spatial_output = nn.Conv2d(FINE_CHANNELS, BANDS, 3, padding=1)
        self.spectral = LowRankSpectralAttention(use_memory=use_memory)
        self.domain_fusion = nn.Conv2d(BANDS * 2, BANDS, 1, bias=False)

    def forward(
        self,
        physical_cube: Tensor,
        previous_spatial: SpatialHiddenState | None,
        previous_spectral: SpectralHiddenState | None,
        conditions: PhiConditionPyramid,
        response: Tensor,
    ) -> tuple[Tensor, SpatialHiddenState, SpectralHiddenState]:
        if self.use_memory:
            if previous_spatial is None:
                raise ValueError("第二阶段以后缺少三尺度空间隐藏状态")
            previous_fine, previous_middle, previous_coarse = previous_spatial
        else:
            if previous_spatial is not None:
                raise ValueError("第一阶段不应传入空间隐藏状态")
            previous_fine = previous_middle = previous_coarse = None

        condition_fine, condition_middle, condition_coarse = conditions
        current_fine = self.input_projection(physical_cube)
        current_middle = self.down_to_middle(current_fine)
        current_coarse = self.down_to_coarse(current_middle)

        hidden_coarse = self.coarse(current_coarse, previous_coarse, condition_coarse)
        middle_input = self.fuse_middle(self.up_to_middle(hidden_coarse), current_middle)
        hidden_middle = self.middle(middle_input, previous_middle, condition_middle)
        fine_input = self.fuse_fine(self.up_to_fine(hidden_middle), current_fine)
        hidden_fine = self.fine(fine_input, previous_fine, condition_fine)

        spatial_residual = self.spatial_output(hidden_fine)
        spectral_residual, spectral_hidden = self.spectral(
            physical_cube, previous_spectral, response
        )
        residual = self.domain_fusion(torch.cat((spatial_residual, spectral_residual), dim=1))
        denoised = physical_cube + residual
        return denoised, (hidden_fine, hidden_middle, hidden_coarse), spectral_hidden


class FullV6Model(nn.Module):
    """5/7阶段无动量展开；各阶段去噪器参数互不共享。"""

    def __init__(self, stages: int, experiment_id: str):
        super().__init__()
        if stages not in {5, 7}:
            raise ValueError("V6 只建立5阶段和7阶段模型")
        self.stages = int(stages)
        self.experiment_id = experiment_id
        self.noise_identity = str(EXPERIMENTS[experiment_id]["noise_identity"])
        self.hypanet = HyPaNet(stages, 64)
        self.condition_encoder = PhiConditionPyramid()
        self.denoisers = nn.ModuleList(
            SpatialSpectralPrior(use_memory=stage > 0) for stage in range(stages)
        )

    def forward(
        self,
        measurement: Tensor,
        calibrated_response: Tensor,
        metadata: SystemMetadata,
    ) -> ReconstructionOutput:
        check_inputs(measurement, calibrated_response, metadata)
        previous_denoised = physical_initial(measurement, calibrated_response, metadata)
        previous_spatial: SpatialHiddenState | None = None
        previous_spectral: SpectralHiddenState | None = None
        outputs: list[Tensor] = []
        alphas = self.hypanet(measurement, calibrated_response)
        conditions = self.condition_encoder(calibrated_response)

        for stage, denoiser in enumerate(self.denoisers):
            physical_cube = hqs_data_update(
                previous_denoised,
                measurement,
                calibrated_response,
                metadata,
                alphas[:, stage],
            )
            denoised, current_spatial, current_spectral = denoiser(
                physical_cube,
                previous_spatial,
                previous_spectral if stage > 0 else None,
                conditions,
                calibrated_response,
            )
            outputs.append(denoised)
            if stage < self.stages - 1:
                previous_denoised = denoised
                previous_spatial = current_spatial
                previous_spectral = current_spectral

        return ReconstructionOutput(
            cube=outputs[-1],
            stage_outputs=outputs,
            diagnostics={
                "project_version": PROJECT_VERSION,
                "experiment_id": self.experiment_id,
                "noise_identity_is_data_only": True,
                "stages": self.stages,
                "momentum": False,
                "scalar_gates": False,
                "physical_residual_gate": False,
                "stage_parameter_sharing": False,
                "spatial_channels": (FINE_CHANNELS, MIDDLE_CHANNELS, COARSE_CHANNELS),
                "fine_attention": "4x4_local_self_memory",
                "middle_attention": "slot16_shuffle_self_memory_only",
                "coarse_attention": "8x8_local_self_memory",
                "spectral_attention": "4x4_full_resolution_rank24_linear_self_memory",
                "spectral_hidden_state": "current_descriptor_plus_attention_update",
                "phi_in_qk": True,
                "phi_in_value": False,
            },
        )


def build_v6_model(experiment_id: str, seed: int = 20260729) -> FullV6Model:
    """按四实验身份构造模型；同阶段 Clean/Mixed 得到完全相同初始权重。"""

    if experiment_id not in EXPERIMENTS:
        raise ValueError(f"未知实验身份：{experiment_id}，可选值为 {tuple(EXPERIMENTS)}")
    stages = int(EXPERIMENTS[experiment_id]["stages"])
    # fork_rng 让构造过程可复现，同时不污染调用者后续随机数流。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return FullV6Model(stages=stages, experiment_id=experiment_id)
