"""CPG-RDLUF-Cal-Full：RDLUF 母体加局部 K16 相位图和有界响应修正。

统一输入仍是 ``Y[B,1,H,W]`` 与固定 ``Phi_cal[B,121,H,W]``。网络只能在标定
不确定度给出的范围内提出响应修正，不能任意改写芯片；16 个图节点对应 4x4
相位，而不是 16 块独立芯片。

阅读顺序：自带 MixS2/RDLGD -> LocalPhaseGraph -> BoundedResponseCorrection ->
FullCPGRDLUF.forward 九阶段循环。此文件故意自带完整母体，避免继承导致 checkpoint
键隐式变化；不要合并注册模块或改变响应修正参考基准。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..imaging_physics import (
    ReconstructionOutput,
    SystemMetadata,
    adjoint_operator,
    bounded_step,
    forward_operator,
    physical_initial,
    project_response,
)
from .common import _check_inputs

MODEL_NAME = "cpg_rdluf_cal_full"
BANDS = 121
STAGES = 9
BASE_CHANNELS = 48
PHASE_NODES = 16  # K16 的 4x4 周期共有 16 个节点，不是 16 个输出波段。
TOP_K = 4         # 每个相位节点选择响应最相似的 4 个邻居。


def group_norm(channels: int) -> nn.GroupNorm:
    """按通道数选择可整除的组数，建立稳定的小 batch 归一化层。"""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)

class HSTFeedForward(nn.Module):
    """使用深度卷积混合局部空间信息的门控前馈块。"""
    def __init__(self, channels: int, expansion: int = 4):
        super().__init__()
        hidden = channels * expansion
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, feature: Tensor) -> Tensor:
        return self.net(feature)

class MixS2SpatialInception(nn.Module):
    """以多种空间卷积感受野提取局部结构特征。"""
    def __init__(self, channels: int, expansion: int = 2):
        super().__init__()
        output = channels * expansion
        quarter = output // 4
        sixth = max(1, output // 6)
        self.norm = group_norm(channels)
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, quarter, 1, bias=False),
            nn.Sequential(
                nn.Conv2d(channels, sixth, 1, bias=False), nn.GELU(),
                nn.Conv2d(sixth, sixth, 3, padding=1, groups=sixth, bias=False), nn.GELU(),
                nn.Conv2d(sixth, quarter, 1, bias=False),
            ),
            nn.Sequential(
                nn.Conv2d(channels, sixth, 1, bias=False), nn.GELU(),
                nn.Conv2d(sixth, sixth, 3, padding=1, groups=sixth, bias=False), nn.GELU(),
                nn.Conv2d(sixth, quarter, 1, bias=False), nn.GELU(),
                nn.Conv2d(quarter, quarter, 3, padding=1, groups=quarter, bias=False), nn.GELU(),
                nn.Conv2d(quarter, quarter, 1, bias=False),
            ),
            nn.Sequential(nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False), nn.Conv2d(channels, quarter, 1, bias=False)),
        ])

    def forward(self, feature: Tensor) -> Tensor:
        normalized = self.norm(feature)
        return torch.cat(tuple(branch(normalized) for branch in self.branches), dim=1)

class MixS2SpectralBranch(nn.Module):
    """在通道维混合光谱相关信息的 MixS2 分支。"""
    def __init__(self, channels: int, heads: int):
        super().__init__()
        while channels % heads:
            heads -= 1
        self.heads = heads
        self.norm = group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.depthwise = nn.Conv2d(3 * channels, 3 * channels, 3, padding=1, groups=3 * channels, bias=False)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.output = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, feature: Tensor, spatial_interaction: Tensor) -> Tensor:
        batch, channels, height, width = feature.shape
        query, key, value = self.depthwise(self.qkv(self.norm(feature))).chunk(3, dim=1)
        query, key, value = (item * spatial_interaction for item in (query, key, value))

        def split(item: Tensor) -> Tensor:
            return item.reshape(batch, self.heads, channels // self.heads, height * width)

        query, key, value = split(query), split(key), split(value)
        query, key = F.normalize(query, dim=-1), F.normalize(key, dim=-1)
        attention = torch.softmax((query.float() @ key.float().transpose(-2, -1)) * self.temperature.float(), dim=-1).to(feature.dtype)
        return self.output((attention @ value).reshape(batch, channels, height, width))

class MixS2Block(nn.Module):
    """来源式 MixS2：空间 Inception、光谱注意力及双向交互。"""

    def __init__(self, channels: int):
        super().__init__()
        expanded = channels * 2
        self.spatial_branch = MixS2SpatialInception(channels)
        self.spatial_to_spectral = nn.Conv2d(expanded, 1, 1, bias=False)
        self.spectral_branch = MixS2SpectralBranch(channels, heads=max(1, channels // 48))
        hidden = max(1, channels // 8)
        self.spectral_to_spatial = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, expanded, 1, bias=False),
        )
        self.spatial_output = nn.Conv2d(expanded, channels, 1, bias=False)
        self.ffn = HSTFeedForward(channels)
        self.norm_ffn = group_norm(channels)

    def forward(self, feature: Tensor) -> Tensor:
        spatial = self.spatial_branch(feature)
        spatial_interaction = self.spatial_to_spectral(spatial)
        spectral = self.spectral_branch(feature, spatial_interaction)
        spectral_interaction = torch.sigmoid(self.spectral_to_spatial(F.adaptive_avg_pool2d(spectral, 1)))
        spatial = self.spatial_output(F.gelu(spatial) * spectral_interaction)
        mixed = feature + spatial + feature + spectral
        return mixed + self.ffn(self.norm_ffn(mixed))

class MixS2StageInteraction(nn.Module):
    """融合当前阶段与历史阶段的多尺度特征。"""
    def __init__(self, channels: int):
        super().__init__()
        self.previous_encoder = nn.Conv2d(channels, channels, 1, bias=False)
        self.previous_decoder = nn.Conv2d(channels, channels, 1, bias=False)
        self.phi = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.gamma = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)

    def forward(self, feature: Tensor, previous_encoder: Tensor, previous_decoder: Tensor) -> Tensor:
        state = F.leaky_relu(self.previous_encoder(previous_encoder) + self.previous_decoder(previous_decoder), 0.1)
        return torch.sigmoid(self.phi(state)) * feature + self.gamma(state)

class MixS2UNetPrior(nn.Module):
    """完整五位置 MixS2 U 形近端：编码2、瓶颈1、解码2。"""
    def __init__(self, bands: int = 121, dim: int = 48):
        super().__init__()
        self.mixs2_positions = 5
        self.input = nn.Conv2d(bands, dim, 1)
        self.encoder0 = MixS2Block(dim)
        self.down0 = nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1)
        self.encoder1 = MixS2Block(dim * 2)
        self.down1 = nn.Conv2d(dim * 2, dim * 4, 4, stride=2, padding=1)
        self.bottleneck = MixS2Block(dim * 4)
        self.stage_interactions = nn.ModuleList([
            MixS2StageInteraction(dim),
            MixS2StageInteraction(dim * 2),
            MixS2StageInteraction(dim * 4),
            MixS2StageInteraction(dim * 2),
            MixS2StageInteraction(dim),
        ])
        self.interaction0 = nn.Sequential(nn.Conv2d(dim * 7, dim, 1), nn.GELU(), nn.Conv2d(dim, dim, 3, padding=1))
        self.interaction1 = nn.Sequential(nn.Conv2d(dim * 7, dim * 2, 1), nn.GELU(), nn.Conv2d(dim * 2, dim * 2, 3, padding=1))
        self.up1 = nn.ConvTranspose2d(dim * 4, dim * 2, 2, stride=2)
        self.fuse1 = nn.Conv2d(dim * 4, dim * 2, 1)
        self.decoder1 = MixS2Block(dim * 2)
        self.up0 = nn.ConvTranspose2d(dim * 2, dim, 2, stride=2)
        self.fuse0 = nn.Conv2d(dim * 2, dim, 1)
        self.decoder0 = MixS2Block(dim)
        self.output = nn.Conv2d(dim, bands, 1)

    def forward(self, cube: Tensor, history: tuple[Tensor, ...] | None = None) -> tuple[Tensor, tuple[Tensor, ...]]:
        e0 = self.encoder0(self.input(cube))
        if history is not None:
            e0 = self.stage_interactions[0](e0, history[0], history[4])
        e1 = self.encoder1(self.down0(e0))
        if history is not None:
            e1 = self.stage_interactions[1](e1, history[1], history[3])
        bottleneck = self.bottleneck(self.down1(e1))
        if history is not None:
            bottleneck = self.stage_interactions[2](bottleneck, history[2], history[2])

        e0_down = F.interpolate(e0, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        e1_up = F.interpolate(e1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        bottleneck_up1 = F.interpolate(bottleneck, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        bottleneck_up0 = F.interpolate(bottleneck, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        e0_cross = self.interaction0(torch.cat((e0, e1_up, bottleneck_up0), dim=1))
        e1_cross = self.interaction1(torch.cat((e0_down, e1, bottleneck_up1), dim=1))

        d1 = self.decoder1(self.fuse1(torch.cat((self.up1(bottleneck), e1_cross), dim=1)))
        if history is not None:
            d1 = self.stage_interactions[3](d1, history[1], history[3])
        d0 = self.decoder0(self.fuse0(torch.cat((self.up0(d1), e0_cross), dim=1)))
        if history is not None:
            d0 = self.stage_interactions[4](d0, history[0], history[4])
        return cube + self.output(d0), (e0, e1, bottleneck, d1, d0)

class RDLGD(nn.Module):
    """RDLUF 的退化矩阵残差学习与显式数据梯度步。"""

    def __init__(self):
        super().__init__()
        self.degradation_residual = nn.Sequential(
            nn.Conv2d(122, 121, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(121, 121, 3, padding=1, groups=121, bias=False),
            nn.Conv2d(121, 121, 1),
        )
        self.step_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        measurement: Tensor,
        cube: Tensor,
        response: Tensor,
        metadata: SystemMetadata,
    ) -> tuple[Tensor, Tensor]:
        relative = 0.05 * torch.tanh(self.degradation_residual(torch.cat((measurement, response), dim=1)))
        learned_response = project_response(response + response.abs() * relative, metadata.response_bounds)
        step = bounded_step(self.step_logit, learned_response, metadata)
        residual = forward_operator(cube, learned_response, metadata) - measurement
        return cube - step * adjoint_operator(residual, learned_response, metadata), learned_response


class LocalPhaseGraph(nn.Module):
    """逐物理 4x4 块构图；块间不交换场景特征。"""

    def __init__(self, channels: int):
        super().__init__()
        self.project = nn.Conv2d(channels, channels, 1)
        self.top_k = 4
        self.last_block_count = 0
        self.last_adjacency: Tensor | None = None

    @staticmethod
    def _unfold_nodes(tensor: Tensor) -> Tensor:
        channels = tensor.shape[1]
        patches = F.unfold(tensor, kernel_size=4, stride=4)
        return patches.reshape(1, channels, 16, -1).permute(0, 3, 2, 1)[0]

    @staticmethod
    def _fold_nodes(nodes: Tensor, channels: int, output_size: tuple[int, int]) -> Tensor:
        patches = nodes.permute(2, 1, 0).reshape(1, channels * 16, -1)
        return F.fold(patches, output_size=output_size, kernel_size=4, stride=4)

    def _single(self, feature: Tensor, response: Tensor, filter_ids: Tensor, origin: Tensor) -> Tensor:
        _, channels, height, width = feature.shape
        pad_top, pad_left = int(origin[0].item()) % 4, int(origin[1].item()) % 4
        pad_bottom = (-(pad_top + height)) % 4
        pad_right = (-(pad_left + width)) % 4
        padding = (pad_left, pad_right, pad_top, pad_bottom)
        padded_feature = F.pad(feature, padding)
        padded_response = F.pad(response, padding)
        padded_ids = F.pad(filter_ids[None, None].float(), padding, value=-1.0)
        raw_features = self._unfold_nodes(padded_feature)
        raw_responses = self._unfold_nodes(padded_response)
        raw_ids = self._unfold_nodes(padded_ids).squeeze(-1).long()
        raw_valid = raw_ids >= 0
        safe_ids = raw_ids.clamp(0, 15)
        block_count = raw_features.shape[0]

        node_features = torch.zeros_like(raw_features)
        node_responses = torch.zeros_like(raw_responses)
        node_counts = torch.zeros((block_count, 16), dtype=feature.dtype, device=feature.device)
        node_features.scatter_add_(1, safe_ids[..., None].expand(-1, -1, channels), raw_features * raw_valid[..., None])
        node_responses.scatter_add_(1, safe_ids[..., None].expand(-1, -1, response.shape[1]), raw_responses * raw_valid[..., None])
        node_counts.scatter_add_(1, safe_ids, raw_valid.to(feature.dtype))
        node_valid = node_counts > 0

        normalized = F.normalize(node_responses.float(), dim=-1, eps=1e-8)
        similarity = normalized @ normalized.transpose(1, 2)
        valid_pairs = node_valid[:, :, None] & node_valid[:, None, :]
        eye = torch.eye(16, dtype=torch.bool, device=feature.device)[None]
        candidate = similarity.masked_fill(~valid_pairs | eye, float("-inf"))
        values, indices = candidate.topk(self.top_k, dim=-1)
        directed = torch.zeros_like(valid_pairs)
        directed.scatter_(2, indices, values.isfinite())
        adjacency_mask = (directed | directed.transpose(1, 2) | eye) & valid_pairs
        adjacency = adjacency_mask.to(feature.dtype)
        adjacency = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mixed_nodes = adjacency @ node_features
        raw_mixed = torch.gather(mixed_nodes, 1, safe_ids[..., None].expand(-1, -1, channels))
        raw_mixed = raw_mixed * raw_valid[..., None]
        folded = self._fold_nodes(raw_mixed, channels, padded_feature.shape[-2:])
        self.last_block_count += block_count
        self.last_adjacency = adjacency.detach()
        return folded[..., pad_top:pad_top + height, pad_left:pad_left + width]

    def forward(self, feature: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> Tensor:
        batch, channels, height, width = feature.shape
        self.last_block_count = 0
        outputs = []
        for sample in range(batch):
            outputs.append(self._single(
                feature[sample:sample + 1],
                calibrated_response[sample:sample + 1],
                metadata.filter_index_map[sample],
                metadata.phase_origin_rc[sample],
            ))
        return feature + self.project(torch.cat(outputs, dim=0))


class BoundedResponseCorrection(nn.Module):
    """依据标定不确定度预测有界响应修正，不直接覆盖固定响应。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(122, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 121, 3, padding=1))
    def forward(
        self,
        calibrated_response: Tensor,
        uncertainty: Tensor | None,
        measurement: Tensor,
        bounds: tuple[float, float],
    ) -> tuple[Tensor, Tensor, bool]:
        if uncertainty is None:
            zero = calibrated_response.sum() * 0.0
            return calibrated_response, zero, False
        normalized_correction = torch.tanh(self.net(torch.cat((calibrated_response, measurement), dim=1)))
        corrected = project_response(calibrated_response + uncertainty * normalized_correction, bounds)
        valid = uncertainty > 0
        realized_normalized_correction = (corrected - calibrated_response) / (uncertainty + 1e-8)
        regularizer = realized_normalized_correction[valid].square().mean() if valid.any() else normalized_correction.sum() * 0.0
        return corrected, regularizer, bool(valid.any())


class FullCPGRDLUF(nn.Module):
    """带标定响应修正分支的完整 CPG-RDLUF 展开网络。

    输入 measurement ``[B,1,H,W]`` 与固定响应 ``[B,121,H,W]``，输出统一的
    ``ReconstructionOutput``。修改阶段数或修正分支会改变模型结构和 checkpoint。
    """
    def __init__(self, use_graph: bool = True, use_response: bool = True, use_memory: bool = True):
        super().__init__()
        self.stages = STAGES
        self.use_graph, self.use_response, self.use_memory = use_graph, use_response, use_memory
        self.data_steps = nn.ModuleList([RDLGD() for _ in range(STAGES)])
        self.priors = nn.ModuleList([MixS2UNetPrior(BANDS, BASE_CHANNELS) for _ in range(STAGES)])
        self.graph_encoders = nn.ModuleList([nn.Conv2d(BANDS, BASE_CHANNELS, 3, padding=1) for _ in range(STAGES)])
        self.graphs = nn.ModuleList([LocalPhaseGraph(BASE_CHANNELS) for _ in range(STAGES)])
        self.correctors = nn.ModuleList([BoundedResponseCorrection() for _ in range(STAGES)])
        self.decoders = nn.ModuleList([nn.Conv2d(BASE_CHANNELS, BANDS, 3, padding=1) for _ in range(STAGES)])
        for stage, prior in enumerate(self.priors):
            if stage == 0 or not use_memory:
                for parameter in prior.stage_interactions.parameters():
                    parameter.requires_grad_(False)

    def forward(self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata) -> ReconstructionOutput:
        """交替执行物理数据更新、先验恢复和有界响应修正，输出 121 波段结果。"""
        _check_inputs(measurement, calibrated_response, metadata)
        response = calibrated_response
        cube, history, outputs = physical_initial(measurement, response, metadata), None, []
        stage_regularizers, stage_responses, correction_enabled = [], [], False
        for stage in range(STAGES):
            if self.use_response:
                response, regularizer, enabled = self.correctors[stage](
                    calibrated_response,
                    metadata.calibration_uncertainty_map,
                    measurement,
                    metadata.response_bounds,
                )
                correction_enabled = correction_enabled or enabled
            else:
                response = calibrated_response
                regularizer = cube.sum() * 0.0
            cube, learned_operator = self.data_steps[stage](measurement, cube, response, metadata)
            cube, new_history = self.priors[stage](cube, history if self.use_memory else None)
            if self.use_graph:
                feature = self.graphs[stage](self.graph_encoders[stage](cube), calibrated_response, metadata)
                cube = cube + self.decoders[stage](feature)
            history = new_history if self.use_memory else None
            outputs.append(cube)
            stage_regularizers.append(regularizer)
            stage_responses.append(response)
        all_stage_regularizer = torch.stack(stage_regularizers).mean()
        return ReconstructionOutput(
            cube,
            outputs,
            response if self.use_response else None,
            {
                "stage_count": STAGES,
                "phase_nodes": PHASE_NODES,
                "graph_scope": "independent_physical_4x4_blocks",
                "graph_top_k": TOP_K,
                "correction_reference": "original_calibrated_response_each_stage",
                "correction_enabled": correction_enabled,
                "correction_regularizer": all_stage_regularizer,
                "stage_correction_regularizers": stage_regularizers,
                "stage_corrected_responses": stage_responses,
                "last_mother_rdlgd_learned_operator": learned_operator,
                "mother_operator_is_not_reported_as_response_correction": True,
            },
        )


def build_model() -> FullCPGRDLUF:
    """建立 CPG-RDLUF；模型工厂只通过这个无参数入口构建默认结构。"""
    return FullCPGRDLUF()
