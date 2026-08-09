"""LADE-DUN-Cal-Full：九阶段展开重建与 16 步潜扩散先验。

这个模型有两段训练：先训练潜空间真值编码/扩散先验，再进行正式九阶段重建。
推理时输入仍只有 ``Y[B,1,H,W]`` 和 ``Phi[B,121,H,W]``，不会读取高光谱真值。

阅读顺序：潜 token 编解码 -> 16 步扩散 -> Trident Transformer -> GCGAP 数据步 ->
FullLADEDUN.forward。``truth_encoder``、扩散步数和九阶段模块都写入 checkpoint
输入约定；不要把训练阶段专用编码器误当成推理输入。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import (
    ReconstructionOutput,
    SystemMetadata,
    adjoint_operator,
    forward_operator,
    physical_initial,
    project_response,
)
from .common import _check_inputs

MODEL_NAME = "lade_dun_cal_full"
BANDS = 121
STAGES = 9
BASE_CHANNELS = 48
LATENT_TOKENS = 16
LATENT_DIM = 256
DIFFUSION_STEPS = 16
WINDOW_SIZE = 8


def group_norm(channels: int) -> nn.GroupNorm:
    """为指定通道数建立适合 micro batch 的 GroupNorm。"""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)

class ResidualBottleneck(nn.Module):
    """在潜特征中学习保持尺寸不变的局部残差。"""
    def __init__(self, channels: int):
        super().__init__()
        inner = max(16, channels // 4)
        self.body = nn.Sequential(
            group_norm(channels), nn.GELU(), nn.Conv2d(channels, inner, 1, bias=False),
            nn.Conv2d(inner, inner, 3, padding=1, bias=False), nn.GELU(),
            nn.Conv2d(inner, channels, 1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)

class WindowSpatialAttention(nn.Module):
    """可扩展的局部多头自注意力，避免在 240x240 上构造全局像素矩阵。"""

    def __init__(self, channels: int, heads: int = 4, window_size: int = 8):
        super().__init__()
        heads = min(heads, channels)
        while channels % heads:
            heads -= 1
        self.heads = heads
        self.window_size = window_size
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        self.norm = group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.depthwise = nn.Conv2d(3 * channels, 3 * channels, 3, padding=1, groups=3 * channels, bias=False)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        window = self.window_size
        pad_h, pad_w = (-height) % window, (-width) % window
        normalized = self.norm(x)
        if pad_h or pad_w:
            mode = "reflect" if pad_h < height and pad_w < width else "replicate"
            value = F.pad(normalized, (0, pad_w, 0, pad_h), mode=mode)
        else:
            value = normalized
        padded_h, padded_w = value.shape[-2:]
        q, k, v = self.depthwise(self.qkv(value)).chunk(3, dim=1)

        def partition(tensor: Tensor) -> Tensor:
            tensor = tensor.reshape(batch, self.heads, self.head_dim, padded_h // window, window, padded_w // window, window)
            return tensor.permute(0, 3, 5, 1, 4, 6, 2).reshape(-1, self.heads, window * window, self.head_dim)

        q, k, v = partition(q), partition(k), partition(v)
        attention = torch.softmax((q.float() @ k.float().transpose(-2, -1)) * self.scale, dim=-1).to(x.dtype)
        attended = attention @ v
        attended = attended.reshape(batch, padded_h // window, padded_w // window, self.heads, window, window, self.head_dim)
        attended = attended.permute(0, 3, 6, 1, 4, 2, 5).reshape(batch, channels, padded_h, padded_w)
        return self.output(attended[..., :height, :width])

class ChannelSelfAttention(nn.Module):
    """在通道轴上显式计算注意力，作为 MixS2 的光谱分支。"""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.depthwise = nn.Conv2d(3 * channels, 3 * channels, 3, padding=1, groups=3 * channels, bias=False)
        self.temperature = nn.Parameter(torch.ones(1, 1, 1))
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.depthwise(self.qkv(self.norm(x))).chunk(3, dim=1)
        q = F.normalize(q.flatten(2), dim=-1)
        k = F.normalize(k.flatten(2), dim=-1)
        attention = torch.softmax((q.float() @ k.float().transpose(-2, -1)) * self.temperature.float(), dim=-1).to(x.dtype)
        return self.output((attention @ v.flatten(2)).reshape_as(x))

class CrossPriorAttention(nn.Module):
    """把 16/4/1 个 256 维潜 token 作为键和值注入二维特征。"""

    def __init__(self, channels: int, heads: int = 4, prior_dim: int = LATENT_DIM):
        super().__init__()
        heads = min(heads, channels)
        while channels % heads:
            heads -= 1
        self.heads = heads
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        self.query = nn.Conv2d(channels, channels, 1, bias=False)
        self.key_value = nn.Linear(prior_dim, channels * 2, bias=False)
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, feature: Tensor, prior: Tensor | None) -> Tensor:
        if prior is None:
            return torch.zeros_like(feature)
        batch, channels, height, width = feature.shape
        query = self.query(feature).reshape(batch, self.heads, self.head_dim, height * width).transpose(-2, -1)
        key, value = self.key_value(prior).chunk(2, dim=-1)
        key = key.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        value = value.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        attention = torch.softmax((query.float() @ key.float().transpose(-2, -1)) * self.scale, dim=-1).to(feature.dtype)
        result = (attention @ value).transpose(-2, -1).reshape(batch, height * width, channels)
        return self.output(result.transpose(1, 2).reshape(batch, channels, height, width))

class TridentTransformer(nn.Module):
    """空间、光谱、潜先验三路交互的 clean-room Trident 适配。"""

    def __init__(self, channels: int = 64, depth: int = 1):
        super().__init__()
        heads = 4
        self.spatial = nn.ModuleList([WindowSpatialAttention(channels, heads=heads, window_size=WINDOW_SIZE) for _ in range(depth)])
        self.spectral = nn.ModuleList([ChannelSelfAttention(channels) for _ in range(depth)])
        self.prior = nn.ModuleList([CrossPriorAttention(channels, heads=heads) for _ in range(depth)])
        self.spatial_to_spectral = nn.ModuleList([nn.Conv2d(channels, channels, 1) for _ in range(depth)])
        self.spectral_to_spatial = nn.ModuleList([nn.Conv2d(channels, channels, 1) for _ in range(depth)])
        self.mix = nn.ModuleList([nn.Conv2d(3 * channels, channels, 1) for _ in range(depth)])
        self.ffn = nn.ModuleList([ResidualBottleneck(channels) for _ in range(depth)])

    def forward(self, x: Tensor, prior: Tensor | None = None) -> Tensor:
        for spatial, spectral, prior_flow, spa_to_spec, spec_to_spa, mix, ffn in zip(
            self.spatial,
            self.spectral,
            self.prior,
            self.spatial_to_spectral,
            self.spectral_to_spatial,
            self.mix,
            self.ffn,
        ):
            spatial_feature = spatial(x)
            spectral_feature = spectral(x + torch.sigmoid(spa_to_spec(spatial_feature)) * x)
            spatial_feature = spatial_feature * torch.sigmoid(spec_to_spa(F.adaptive_avg_pool2d(spectral_feature, 1)))
            prior_feature = prior_flow(x, prior)
            x = ffn(x + mix(torch.cat((spatial_feature, spectral_feature, prior_feature), dim=1)))
        return x


class LADETokenEncoder(nn.Module):
    """把 121 波段条件或“条件+真值”编码为 16 个 256 维潜 token。"""

    def __init__(self, input_channels: int):
        super().__init__()
        self.input_channels = input_channels
        self.input = nn.Conv2d(input_channels * LATENT_TOKENS, 64, 3, padding=1)
        self.blocks = nn.Sequential(ResidualBottleneck(64), ResidualBottleneck(64))
        self.token_mlp = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, LATENT_DIM),
            nn.GELU(),
            nn.Linear(LATENT_DIM, LATENT_DIM),
        )

    def forward(self, cube: Tensor) -> Tensor:
        height, width = cube.shape[-2:]
        pad_h, pad_w = (-height) % 4, (-width) % 4
        if pad_h or pad_w:
            mode = "reflect" if pad_h < height and pad_w < width else "replicate"
            cube = F.pad(cube, (0, pad_w, 0, pad_h), mode=mode)
        feature = F.pixel_unshuffle(cube, 4)
        feature = F.adaptive_avg_pool2d(self.blocks(self.input(feature)), (4, 4))
        tokens = feature.flatten(2).transpose(1, 2)
        return self.token_mlp(tokens)


class LADETokenDecoder(nn.Module):
    """把扩散后的潜 token 解码回 121 波段重建条件。"""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(LATENT_DIM, 128, 3, padding=1),
            ResidualBottleneck(128),
            ResidualBottleneck(128),
            nn.Conv2d(128, 121, 3, padding=1),
        )

    def forward(self, tokens: Tensor, output_size: tuple[int, int]) -> Tensor:
        if tokens.shape[1:] != (LATENT_TOKENS, LATENT_DIM):
            raise ValueError("LADE 潜变量必须为 [B,16,256]")
        grid = tokens.transpose(1, 2).reshape(tokens.shape[0], LATENT_DIM, 4, 4)
        grid = F.interpolate(grid, size=output_size, mode="bilinear", align_corners=False)
        return self.body(grid)


class LADETokenDenoiser(nn.Module):
    """来源式条件噪声预测：拼接条件 token、时间和当前噪声 token。"""

    def __init__(self, timesteps: int = DIFFUSION_STEPS):
        super().__init__()
        self.max_period = timesteps * 10.0
        layers: list[nn.Module] = [nn.Linear(2 * LATENT_DIM + 1, LATENT_DIM), nn.LeakyReLU(0.1, inplace=True)]
        for _ in range(5):
            layers.extend((nn.Linear(LATENT_DIM, LATENT_DIM), nn.LeakyReLU(0.1, inplace=True)))
        self.net = nn.Sequential(*layers)

    def forward(self, noisy: Tensor, condition: Tensor, timesteps: Tensor) -> Tensor:
        if noisy.shape != condition.shape or noisy.shape[1:] != (LATENT_TOKENS, LATENT_DIM):
            raise ValueError("LADE 扩散条件与潜变量必须同为 [B,16,256]")
        time = ((timesteps.float() + 1.0) / self.max_period)[:, None, None].expand(-1, noisy.shape[1], 1)
        return self.net(torch.cat((condition, time.to(noisy.dtype), noisy), dim=-1))


class LatentDiffusionPrior(nn.Module):
    """16x256 真值潜编码器、条件扩散、前向加噪和 16 步后验均值采样。"""
    def __init__(self):
        super().__init__()
        self.truth_encoder = LADETokenEncoder(242)
        self.truth_decoder = LADETokenDecoder()
        self.condition_encoder = LADETokenEncoder(121)
        self.denoiser = LADETokenDenoiser(DIFFUSION_STEPS)
        self.training_diffusion_steps = DIFFUSION_STEPS
        self.inference_steps = DIFFUSION_STEPS
        self.diffusion_steps = self.inference_steps
        self.linear_start = 0.1
        self.linear_end = 0.99
        # 沿用来源实现：所谓 linear schedule 是在 beta 的平方根上等距采样后再平方。
        betas = torch.linspace(
            self.linear_start ** 0.5,
            self.linear_end ** 0.5,
            self.training_diffusion_steps,
            dtype=torch.float64,
        ).square()
        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        alpha_cumprod_previous = F.pad(alpha_cumprod[:-1], (1, 0), value=1.0)
        posterior_variance = betas * (1.0 - alpha_cumprod_previous) / (1.0 - alpha_cumprod)
        self.register_buffer("betas", betas.float())
        self.register_buffer("alpha_cumprod", alpha_cumprod.float())
        self.register_buffer("posterior_variance", posterior_variance.float())
        self.register_buffer(
            "posterior_mean_coefficient_1",
            (betas * alpha_cumprod_previous.sqrt() / (1.0 - alpha_cumprod)).float(),
        )
        self.register_buffer(
            "posterior_mean_coefficient_2",
            ((1.0 - alpha_cumprod_previous) * alphas.sqrt() / (1.0 - alpha_cumprod)).float(),
        )
        self.last_training_timesteps: Tensor | None = None
        self.last_reverse_step_count = 0
        self._last_truth_shape: tuple[int, int] | None = None
    def encode_truth(self, truth: Tensor, condition_cube: Tensor | None = None) -> Tensor:
        self._last_truth_shape = tuple(truth.shape[-2:])
        condition_cube = torch.zeros_like(truth) if condition_cube is None else condition_cube
        return self.truth_encoder(torch.cat((truth, condition_cube), dim=1))
    def decode_truth(self, latent: Tensor) -> Tensor:
        if self._last_truth_shape is None:
            raise RuntimeError("必须先 encode_truth 才能按原尺寸 decode_truth")
        return self.truth_decoder(latent, self._last_truth_shape)

    @staticmethod
    def _extract(values: Tensor, timesteps: Tensor, target: Tensor) -> Tensor:
        return values.gather(0, timesteps).reshape(-1, *([1] * (target.ndim - 1))).to(dtype=target.dtype)

    def q_sample(self, clean_latent: Tensor, timesteps: Tensor, noise: Tensor | None = None) -> tuple[Tensor, Tensor]:
        r"""前向扩散 \(x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon\)。"""
        noise = torch.randn_like(clean_latent) if noise is None else noise
        alpha_bar = self._extract(self.alpha_cumprod, timesteps, clean_latent)
        noisy = alpha_bar.sqrt() * clean_latent + (1.0 - alpha_bar).clamp_min(0).sqrt() * noise
        return noisy, noise

    def predict_noise(self, noisy: Tensor, timesteps: Tensor, condition: Tensor) -> Tensor:
        return self.denoiser(noisy, condition, timesteps)

    def diffusion_training_pair(
        self,
        clean_latent: Tensor,
        condition: Tensor,
        timesteps: Tensor | None = None,
        noise: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if timesteps is None:
            timesteps = torch.randint(0, self.training_diffusion_steps, (clean_latent.shape[0],), device=clean_latent.device)
        noisy, target_noise = self.q_sample(clean_latent, timesteps, noise)
        predicted_noise = self.predict_noise(noisy, timesteps, condition)
        self.last_training_timesteps = timesteps.detach()
        return predicted_noise, target_noise, timesteps

    def reverse_sample(self, condition: Tensor, initial_noise: Tensor | None = None) -> Tensor:
        """按来源实现的 16 步后验均值反向采样，不额外注入后验方差。"""
        latent = torch.randn_like(condition) if initial_noise is None else initial_noise
        self.last_reverse_step_count = 0
        for step in reversed(range(self.inference_steps)):
            timestep = torch.full((condition.shape[0],), step, device=condition.device, dtype=torch.long)
            predicted_noise = self.predict_noise(latent, timestep, condition)
            alpha_bar = self.alpha_cumprod[step].to(dtype=latent.dtype)
            clean = (
                latent - (1.0 - alpha_bar).clamp_min(0).sqrt() * predicted_noise
            ) / alpha_bar.sqrt().clamp_min(1e-6)
            clean = clean.clamp(-1.0, 1.0)
            coefficient_1 = self.posterior_mean_coefficient_1[step].to(dtype=latent.dtype)
            coefficient_2 = self.posterior_mean_coefficient_2[step].to(dtype=latent.dtype)
            latent = coefficient_1 * clean + coefficient_2 * latent
            self.last_reverse_step_count += 1
        return latent

    def forward(self, cube: Tensor) -> Tensor:
        return self.reverse_sample(self.condition_encoder(cube))


class TridentUNetPrior(nn.Module):
    """五位置 Trident Transformer U 形近端，含潜先验与跨阶段交互。"""
    def __init__(self, bands: int = 121, dim: int = 48):
        super().__init__()
        self.trident_positions = 5
        self.input = nn.Conv2d(bands, dim, 1)
        self.stage_gates = nn.ModuleList([nn.Sequential(nn.Conv2d(2 * width, width, 1), nn.Sigmoid()) for width in (dim, dim * 2, dim * 4, dim * 2, dim)])
        self.encoder0 = TridentTransformer(dim, 1)
        self.down0 = nn.Conv2d(dim, dim * 2, 4, 2, 1)
        self.encoder1 = TridentTransformer(dim * 2, 1)
        self.down1 = nn.Conv2d(dim * 2, dim * 4, 4, 2, 1)
        self.bottleneck = TridentTransformer(dim * 4, 1)
        self.up1 = nn.ConvTranspose2d(dim * 4, dim * 2, 2, 2)
        self.fuse1 = nn.Conv2d(dim * 4, dim * 2, 1)
        self.decoder1 = TridentTransformer(dim * 2, 1)
        self.up0 = nn.ConvTranspose2d(dim * 2, dim, 2, 2)
        self.fuse0 = nn.Conv2d(dim * 2, dim, 1)
        self.decoder0 = TridentTransformer(dim, 1)
        self.output = nn.Conv2d(dim, bands, 1)
        # 来源在瓶颈把 16 个潜 token 下采样为 1 个；单 key softmax 与 query 无关。
        # 保留来源模块与参数；这个数学上无梯度的 query 投影不参与参数更新。
        for block in self.bottleneck.prior:
            for parameter in block.query.parameters():
                parameter.requires_grad_(False)
    def _inject(self, feature: Tensor, history: Tensor | None, index: int) -> Tensor:
        history = torch.zeros_like(feature) if history is None else history
        gate = self.stage_gates[index](torch.cat((feature, history), dim=1))
        return feature + gate * history
    @staticmethod
    def _prior_scales(latent: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if latent.shape[1:] != (LATENT_TOKENS, LATENT_DIM):
            raise ValueError("Trident 潜先验必须为 [B,16,256]")
        middle = latent.reshape(latent.shape[0], 4, 4, LATENT_DIM).mean(dim=2)
        coarse = middle.mean(dim=1, keepdim=True)
        return latent, middle, coarse
    def forward(self, cube: Tensor, latent: Tensor, history: tuple[Tensor, ...] | None) -> tuple[Tensor, tuple[Tensor, ...]]:
        histories = (None,) * 5 if history is None else history
        prior0, prior1, prior2 = self._prior_scales(latent)
        e0 = self.encoder0(self._inject(self.input(cube), histories[0], 0), prior0)
        e1 = self.encoder1(self._inject(self.down0(e0), histories[1], 1), prior1)
        bottleneck = self.bottleneck(self._inject(self.down1(e1), histories[2], 2), prior2)
        d1 = self.decoder1(self._inject(self.fuse1(torch.cat((self.up1(bottleneck), e1), dim=1)), histories[3], 3), prior1)
        d0 = self.decoder0(self._inject(self.fuse0(torch.cat((self.up0(d1), e0), dim=1)), histories[4], 4), prior0)
        return cube + self.output(d0), (e0, e1, bottleneck, d1, d0)


class LADEGCGAP(nn.Module):
    """LADE-DUN 的 GCGAP 型数据更新，按 K16 逐像素宽带算子独立适配。"""

    def __init__(self):
        super().__init__()
        self.degradation_learning = nn.Sequential(
            nn.Conv2d(122, 121, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(121, 121, 3, padding=1, groups=121, bias=False),
            nn.Conv2d(121, 121, 1, bias=False),
        )
        self.measurement_residual_fusion = nn.Conv2d(3, 1, 1)
        self.gradient_learning = nn.Sequential(
            nn.Conv2d(242, 121, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(121, 121, 3, padding=1, groups=121, bias=False),
            nn.Conv2d(121, 121, 1),
        )

    def forward(
        self,
        measurement: Tensor,
        cube: Tensor,
        calibrated_response: Tensor,
        metadata: SystemMetadata,
    ) -> tuple[Tensor, Tensor]:
        learned_delta = self.degradation_learning(torch.cat((measurement, calibrated_response), dim=1))
        learned_response = project_response(calibrated_response + learned_delta, metadata.response_bounds)
        projected = forward_operator(cube, learned_response, metadata)
        fused_residual = self.measurement_residual_fusion(
            torch.cat((projected - measurement, projected, measurement), dim=1)
        )
        backprojected = adjoint_operator(fused_residual, learned_response, metadata)
        update = self.gradient_learning(torch.cat((cube, backprojected), dim=1))
        return update, learned_response


class FullLADEDUN(nn.Module):
    """结合潜空间扩散先验与物理数据一致性的完整 LADE-DUN。

    输入 measurement 为 ``[B,1,H,W]``，固定响应与输出均含 121 个波段。模型有
    潜先验和重建两个训练阶段，修改潜空间维度会使 checkpoint 参数形状变化。
    """
    def __init__(self):
        super().__init__()
        self.stages = STAGES
        self.training_phase = "reconstruction"
        self.data_steps = nn.ModuleList([LADEGCGAP() for _ in range(STAGES)])
        self.latent_prior = LatentDiffusionPrior()
        self.priors = nn.ModuleList([TridentUNetPrior() for _ in range(STAGES)])
        # 第 0 阶段没有上一阶段，跨阶段门在物理上不存在，因此不列为应训练参数。
        for parameter in self.priors[0].stage_gates.parameters():
            parameter.requires_grad_(False)
        self.set_training_phase("reconstruction")
    def set_training_phase(self, phase: str) -> None:
        if phase not in ("latent_pretrain", "reconstruction"):
            raise ValueError("LADE 只允许 latent_pretrain 或 reconstruction 两阶段")
        self.training_phase = phase
        phase_one_trainable = phase == "latent_pretrain"
        for parameter in self.latent_prior.truth_encoder.parameters():
            parameter.requires_grad_(phase_one_trainable)
        for parameter in self.latent_prior.truth_decoder.parameters():
            parameter.requires_grad_(phase_one_trainable)
    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """生成物理初值，在潜空间先验和展开数据步之间迭代得到最终重建。"""
        _check_inputs(measurement, calibrated_response, metadata)
        cube, outputs = physical_initial(measurement, calibrated_response, metadata), []
        latent = self.latent_prior(cube)
        history = None
        for stage in range(STAGES):
            cube, learned_operator = self.data_steps[stage](measurement, cube, calibrated_response, metadata)
            cube, history = self.priors[stage](cube, latent, history)
            outputs.append(cube)
        return ReconstructionOutput(cube, outputs, diagnostics={
            "stage_count": STAGES,
            "training_diffusion_steps": self.latent_prior.training_diffusion_steps,
            "inference_diffusion_steps": self.latent_prior.inference_steps,
            "reverse_steps_executed": self.latent_prior.last_reverse_step_count,
            "training_phase": self.training_phase,
            "latent": latent,
            "data_update": "source_adapted_gc_gap",
            "last_learned_operator": learned_operator,
        })


def build_model() -> FullLADEDUN:
    """建立默认 LADE-DUN，训练阶段由训练入口按现有流程设置。"""
    return FullLADEDUN()
