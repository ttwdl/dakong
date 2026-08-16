"""V9 最小光谱/Phi 消融；先构造完整基线，再删除唯一目标路径。"""

from __future__ import annotations

import torch
from torch import nn

from ..contracts import BANDS, VARIANT_IDENTITIES, VARIANTS
from .v9_model import V9CleanModel, build_full_reference


def _remove_spectral_phi(model: V9CleanModel) -> None:
    """删除光谱 Q/K 的 Phi 半边，同时保留图像半边的初始权重。"""

    for stage in model.stage_modules:
        spectral = stage.spectral
        spectral.use_phi = False
        for name in ("query", "self_key", "memory_key"):
            old = getattr(spectral, name)
            if old is None:
                continue
            replacement = nn.Linear(16, 16, bias=False)
            with torch.no_grad():
                replacement.weight.copy_(old.weight[:, :16])
            setattr(spectral, name, replacement)


def _remove_spectral_branch(model: V9CleanModel) -> None:
    """删除光谱模块，并从完整融合层复制空间输入对应的权重。"""

    for stage in model.stage_modules:
        old_fusion = stage.domain_fusion
        replacement = nn.Conv2d(BANDS, BANDS, 1, bias=False)
        with torch.no_grad():
            replacement.weight.copy_(old_fusion.weight[:, :BANDS])
        del stage.spectral
        stage.spectral_enabled = False
        stage.domain_fusion = replacement


def _remove_spatial_phi(model: V9CleanModel) -> None:
    """删除空间 Q/K 的 Phi 半边，不保留无梯度的条件编码器参数。"""

    model.spatial_phi_enabled = False
    model.condition_encoder = None
    for stage in model.stage_modules:
        for block_name in ("fine", "middle", "coarse"):
            attention = getattr(stage, block_name).attention
            attention.use_phi = False
            channels = attention.channels
            for name in ("query", "self_key", "memory_key"):
                old = getattr(attention, name)
                if old is None:
                    continue
                replacement = nn.Conv2d(channels, channels, 1, bias=False)
                with torch.no_grad():
                    replacement.weight.copy_(old.weight[:, :channels])
                setattr(attention, name, replacement)


def build_model(variant: str, seed: int = 20260729) -> V9CleanModel:
    """按消融身份构造模型；所有变体都从相同完整初始化开始。"""

    if variant not in VARIANTS:
        raise KeyError(f"未知 V9 最小消融：{variant}；可选={list(VARIANTS)}")
    model = build_full_reference(seed)
    model.variant = variant
    model.model_identity = VARIANT_IDENTITIES[variant]
    if variant == "01_no_spectral_phi_qk":
        _remove_spectral_phi(model)
    elif variant == "02_no_spectral_branch":
        _remove_spectral_branch(model)
    elif variant == "03_no_spatial_phi_qk":
        _remove_spatial_phi(model)
    elif variant == "04_no_spatial_and_spectral_phi_qk":
        _remove_spatial_phi(model)
        _remove_spectral_phi(model)
    return model
