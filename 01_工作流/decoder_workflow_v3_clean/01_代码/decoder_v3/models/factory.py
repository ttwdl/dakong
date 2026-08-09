"""根据设置文件中的模型名建立对应 Python 模型。"""

from __future__ import annotations

from torch import nn

from .cpg_rdluf import build_model as build_cpg_rdluf
from .dauhst import build_model as build_dauhst
from .dauhst_sa_121 import build_model as build_dauhst_sa_121
from .dauhst_sa_latent import build_model as build_dauhst_sa_latent
from .herosnet import build_model as build_herosnet
from .lade_dun import build_model as build_lade_dun
from .maun import build_model as build_maun
from .maun_x import build_model as build_maun_x
from .maun_x_ablations import (
    build_five_stage_no_attention_no_late_supervision,
    build_no_attention_no_late_supervision,
    build_no_late_supervision,
    build_no_latent_attention,
    build_seven_stage_no_attention_no_late_supervision,
)
from .maun_x_denoiser_memory import (
    build_five_stage_denoiser_feature_memory,
    build_seven_stage_denoiser_feature_memory,
)
from .maun_x_denoiser_memory_no_momentum import (
    build_five_stage_denoiser_feature_memory_no_momentum,
    build_seven_stage_denoiser_feature_memory_no_momentum,
)
from .maun_x_phi_unet_memory_no_momentum import (
    build_five_stage_phi_unet_memory_no_momentum,
    build_seven_stage_phi_unet_memory_no_momentum,
)
from .pixel_calibrated import build_model as build_pixel_calibrated
from .rdluf import build_model as build_rdluf
from .residual_unet import build_model as build_residual_unet
from .specat import build_model as build_specat
from .srnet import build_model as build_srnet


MODEL_BUILDERS = {
    "dauhst_cal_full": build_dauhst,
    "rdluf_cal_full": build_rdluf,
    "maun_cal_full": build_maun,
    "maun_x_full": build_maun_x,
    "maun_x_no_latent_attention": build_no_latent_attention,
    "maun_x_no_late_supervision": build_no_late_supervision,
    "maun_x_no_attention_no_late_supervision": build_no_attention_no_late_supervision,
    "maun_x_5stage_no_attention_no_late_supervision": build_five_stage_no_attention_no_late_supervision,
    "maun_x_7stage_no_attention_no_late_supervision": build_seven_stage_no_attention_no_late_supervision,
    "maun_x_5stage_denoiser_feature_memory": build_five_stage_denoiser_feature_memory,
    "maun_x_7stage_denoiser_feature_memory": build_seven_stage_denoiser_feature_memory,
    "maun_x_5stage_denoiser_feature_memory_no_momentum": build_five_stage_denoiser_feature_memory_no_momentum,
    "maun_x_7stage_denoiser_feature_memory_no_momentum": build_seven_stage_denoiser_feature_memory_no_momentum,
    "maun_x_5stage_phi_unet_memory_no_momentum": build_five_stage_phi_unet_memory_no_momentum,
    "maun_x_7stage_phi_unet_memory_no_momentum": build_seven_stage_phi_unet_memory_no_momentum,
    "herosnet_cal_full": build_herosnet,
    "cpg_rdluf_cal_full": build_cpg_rdluf,
    "lade_dun_cal_full": build_lade_dun,
    "srnet_cal_full": build_srnet,
    "specat_cal_full": build_specat,
    "residual_unet_cal_full": build_residual_unet,
    "pixel_calibrated_full": build_pixel_calibrated,
    "dauhst_sa_latent_full": build_dauhst_sa_latent,
    "dauhst_sa_121_full": build_dauhst_sa_121,
}


def build_model(name: str) -> nn.Module:
    """建立指定模型；名称写错时列出可用名称。"""
    if name not in MODEL_BUILDERS:
        valid_names = "、".join(MODEL_BUILDERS)
        raise KeyError(f"未知 V3 网络：{name}。可用名称：{valid_names}")
    return MODEL_BUILDERS[name]()


def count_parameters(model: nn.Module) -> int:
    """统计需要训练的参数数量。"""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
