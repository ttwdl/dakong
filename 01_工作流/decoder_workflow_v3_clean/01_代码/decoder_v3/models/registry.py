"""十二个模型的名称、结构说明和构造入口。"""

from __future__ import annotations

from torch import nn

from .common import ArchitectureContract
from .cpg_rdluf import build_model as build_cpg_rdluf
from .dauhst import build_model as build_dauhst
from .dauhst_sa_121 import build_model as build_dauhst_sa_121
from .dauhst_sa_latent import build_model as build_dauhst_sa_latent
from .herosnet import build_model as build_herosnet
from .lade_dun import build_model as build_lade_dun
from .maun import build_model as build_maun
from .pixel_calibrated import build_model as build_pixel_calibrated
from .rdluf import build_model as build_rdluf
from .residual_unet import build_model as build_residual_unet
from .specat import build_model as build_specat
from .srnet import build_model as build_srnet


MODEL_CONTRACTS = {
    "dauhst_cal_full": ArchitectureContract(9, "HyPaNet + HQS + 9 个局部/非局部 HS-MSA HST"),
    "rdluf_cal_full": ArchitectureContract(9, "9 阶段 RDLGD + MixS2 + 块间/阶段交互"),
    "maun_cal_full": ArchitectureContract(19, "来源类默认 19 阶段 HQS + FISTA + CSFormer + 跨阶段记忆"),
    "herosnet_cal_full": ArchitectureContract(8, "8 阶段 DGDM + HFIM + Recovery Subnet"),
    "cpg_rdluf_cal_full": ArchitectureContract(9, "完整 RDLUF 母体 + 16 节点相位图 + 有界响应修正"),
    "lade_dun_cal_full": ArchitectureContract(9, "9 阶段 Trident Transformer + 真值潜编码器 + 16 步潜扩散"),
    "srnet_cal_full": ArchitectureContract(0, "HyperspecI 双输入层级 U 形网络 + 全部光谱注意力"),
    "specat_cal_full": ArchitectureContract(0, "完整层级 SSM-AB + K16 物理投影损失"),
    "residual_unet_cal_full": ArchitectureContract(0, "64/128/256/512 编解码器 + 1024 瓶颈 + 双残差块"),
    "pixel_calibrated_full": ArchitectureContract(0, "完整 Residual U-Net + 每分辨率逐像素 FiLM"),
    "dauhst_sa_latent_full": ArchitectureContract(9, "9 阶段 DAUHST + 每阶段潜特征注意力"),
    "dauhst_sa_121_full": ArchitectureContract(9, "9 阶段 DAUHST + 每阶段 121x121 波长注意力"),
}


MODEL_BUILDERS = {
    "dauhst_cal_full": build_dauhst,
    "rdluf_cal_full": build_rdluf,
    "maun_cal_full": build_maun,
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
    """根据固定名称建立模型。

    如果名称写错，错误信息会同时列出全部合法名称。
    """
    if name not in MODEL_BUILDERS:
        valid_names = "、".join(MODEL_BUILDERS)
        raise KeyError(f"未知 V3 网络：{name}。可用名称：{valid_names}")
    return MODEL_BUILDERS[name]()


def count_parameters(model: nn.Module) -> int:
    """统计需要训练的参数数量。"""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
