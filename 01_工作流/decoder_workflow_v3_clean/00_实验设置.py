"""第 00 步：V3 Clean 唯一需要经常手动修改的设置文件。

使用方法：直接打开本文件，只修改“用户设置区”的常量，然后打开对应的运行脚本，
修改后先运行 ``01_检查V3Clean.py``，检查通过再运行后续编号脚本。
不要在这里写训练循环，也不要修改下面的检查函数。
"""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# 研究代码只使用版本号和独立结果目录管理。
PROJECT_VERSION = "0.1.0"
EXPERIMENT_VERSION = "exp004"

# =============================================================================
# 1. 用户设置区：数据、标定和结果位置
# =============================================================================

# 已有 ICVL 121 波段缓存。目录中必须存在 manifest.json。
DATASET_CACHE = (PROJECT_ROOT / "../decoder_workflow/03_运行数据/icvl_121_float32_cache").resolve()

# 固定芯片标定 release。训练和推理只读使用，不会原地修改。
CALIBRATION_RELEASE = (PROJECT_ROOT / "../calibration_workflow/03_输出/release_512x512").resolve()

# 所有训练、评估、推理和汇总结果的根目录。
RESULT_ROOT = PROJECT_ROOT / "05_结果"

# =============================================================================
# 2. 当前要运行的模型和随机种子
# =============================================================================

SELECTED_MODEL = "maun_x_full"
SELECTED_SEED = 20260729

# V3 Clean 当前模型库；本次训练入口只运行 SELECTED_MODEL 的三个种子。
MODEL_LIBRARY = (
    "dauhst_cal_full",
    "rdluf_cal_full",
    "maun_cal_full",
    "maun_x_full",
    "maun_x_no_latent_attention",
    "maun_x_no_late_supervision",
    "maun_x_no_attention_no_late_supervision",
    "maun_x_5stage_no_attention_no_late_supervision",
    "maun_x_7stage_no_attention_no_late_supervision",
    "maun_x_5stage_denoiser_feature_memory",
    "maun_x_7stage_denoiser_feature_memory",
    "maun_x_5stage_denoiser_feature_memory_no_momentum",
    "maun_x_7stage_denoiser_feature_memory_no_momentum",
    "maun_x_5stage_phi_unet_memory_no_momentum",
    "maun_x_7stage_phi_unet_memory_no_momentum",
    "herosnet_cal_full",
    "cpg_rdluf_cal_full",
    "lade_dun_cal_full",
    "srnet_cal_full",
    "specat_cal_full",
    "residual_unet_cal_full",
    "pixel_calibrated_full",
    "dauhst_sa_latent_full",
    "dauhst_sa_121_full",
)
ALL_SEEDS = (20260729, 20260730, 20260731)

# exp003 做两项单变量消融和一项“双重关闭”消融，每个模型先跑同一个种子。
# 这里与上面的 exp002 正式三种子实验彼此独立，不会覆盖已有结果。
ABLATION_EXPERIMENT_VERSION = "exp003"
ABLATION_SEED = 20260729
ABLATION_MODELS = (
    "maun_x_no_latent_attention",
    "maun_x_no_late_supervision",
    "maun_x_no_attention_no_late_supervision",
)

# exp005 只比较“双重关闭”母体的5阶段和7阶段版本，使用与远端exp003相同设置。
STAGE_REDUCTION_EXPERIMENT_VERSION = "exp005"
STAGE_REDUCTION_SEED = 20260729
STAGE_REDUCTION_EPOCHS = 150
STAGE_REDUCTION_MODELS = (
    "maun_x_5stage_no_attention_no_late_supervision",
    "maun_x_7stage_no_attention_no_late_supervision",
)

# exp006 与 exp005 一一对应，只替换跨阶段记忆来源：
# exp005 重新编码上一阶段物理结果 X_{t-1}；exp006 直接读取上一阶段去噪器
# fine/middle/coarse 三尺度隐藏特征 H_{t-1}。其余公平比较设置保持一致。
DENOISER_MEMORY_EXPERIMENT_VERSION = "exp006"
DENOISER_MEMORY_SEED = 20260729
DENOISER_MEMORY_EPOCHS = 150
DENOISER_MEMORY_MODELS = (
    "maun_x_5stage_denoiser_feature_memory",
    "maun_x_7stage_denoiser_feature_memory",
)

# exp007 与 exp006 的记忆路径完全相同，只删除学习型 FISTA 动量：
# X_t = HQS(Z_{t-1}, Y, Phi, alpha_t)，Z_t,H_t = D_t(X_t,H_{t-1})。
DENOISER_MEMORY_NO_MOMENTUM_EXPERIMENT_VERSION = "exp007"
DENOISER_MEMORY_NO_MOMENTUM_SEED = 20260729
DENOISER_MEMORY_NO_MOMENTUM_EPOCHS = 150
DENOISER_MEMORY_NO_MOMENTUM_MODELS = (
    "maun_x_5stage_denoiser_feature_memory_no_momentum",
    "maun_x_7stage_denoiser_feature_memory_no_momentum",
)

# exp008 在 exp007 的无动量递推和上一阶段三尺度去噪记忆上，增加固定标定响应
# Phi_cal 对 coarse/middle/fine 空间注意力 Q/K 的条件化；Value 仍来自图像特征。
# 这里是单一 8x8 窗口版本，不是未来文档中的双窗口 Shuffle 候选。
PHI_UNET_MEMORY_EXPERIMENT_VERSION = "exp008"
PHI_UNET_MEMORY_SEED = 20260729
PHI_UNET_MEMORY_EPOCHS = 150
PHI_UNET_MEMORY_MODELS = (
    "maun_x_5stage_phi_unet_memory_no_momentum",
    "maun_x_7stage_phi_unet_memory_no_momentum",
)

# =============================================================================
# 3. 训练块和训练数量
# =============================================================================

EPOCHS = 200                 # exp004 在 exp002 的 150 轮断点上继续到 200 轮。
PATCH_SIZE = 128             # 每个训练块为 128x128。
MICRO_BATCH_SIZE = 4         # 每次前向和反向同时放进 GPU 的样本数；4090 可尝试改为 4。
EFFECTIVE_BATCH_SIZE = 4     # 累积几张样本的梯度后，才执行一次 optimizer.step()。
PATCHES_PER_EPOCH = 2048     # 每轮随机组合多少个场景块和芯片响应块。
CHIP_HEIGHT = 512
CHIP_WIDTH = 512
SENSOR_STRIDE = 64           # 芯片覆盖采样的默认步长。
LOSS_PROFILE = "B"
SCHEDULER_NAME = "cosine"

# =============================================================================
# 4. 只作用于场景的物理一致增强
# =============================================================================

# 修改本区参数后建议增加 EXPERIMENT_VERSION，使用新的结果目录。
# 固定标定响应不会跟随场景翻转、转置或缩放。

AUGMENTATION = {
    "enabled": True,
    "horizontal_flip": True,
    "horizontal_flip_probability": 0.5,
    "vertical_flip": True,
    "vertical_flip_probability": 0.5,
    "transpose": True,
    "transpose_probability": 0.5,
    # 默认关闭。打开后只改变场景中物体的空间尺度，不缩放固定标定响应。
    "random_spatial_scale": False,
    "random_spatial_scale_probability": 0.5,
    "spatial_scale_range": [0.9, 1.1],
    "global_intensity_scale": True,
    "intensity_scale_range": [0.9, 1.1],
    "spectral_perturbation": False,  # 必须保持 False：禁止逐波段独立随机扰动。
    "smooth_illumination_augmentation": False,
    "smooth_illumination_range": [0.95, 1.05],
}

# None 表示不加光子噪声；40000 和 10000 表示参考光子数。
NOISE_LEVELS = (None, 40_000, 10_000)

# =============================================================================
# 5. 评估和整片推理
# =============================================================================

# 评估和推理都读取这个权重。路径不存在时，脚本会在写结果前给出中文错误。
CHECKPOINT_PATH = (
    RESULT_ROOT / PROJECT_VERSION / EXPERIMENT_VERSION
    / SELECTED_MODEL / f"seed{SELECTED_SEED}" / "best.pt"
)

# 实际 measurement 使用 .npy；允许 [512,512]、[1,512,512] 或 [1,1,512,512]。
MEASUREMENT_PATH = PROJECT_ROOT / "04_输入" / "measurement_512x512.npy"
INFERENCE_BLOCK_SIZE = 128
INFERENCE_STRIDE = 64
INFERENCE_OUTPUT = (
    RESULT_ROOT / PROJECT_VERSION / EXPERIMENT_VERSION
    / SELECTED_MODEL / f"seed{SELECTED_SEED}" / "reconstruction_121x512x512.npy"
)


def validate_user_settings() -> None:
    """尽早拦截容易造成无效实验的设置错误。"""

    if not PROJECT_VERSION.strip() or not EXPERIMENT_VERSION.strip():
        raise ValueError("PROJECT_VERSION 和 EXPERIMENT_VERSION 不能为空")
    if any(character in EXPERIMENT_VERSION for character in '<>:"/\\|?*'):
        raise ValueError("EXPERIMENT_VERSION 不能包含 Windows 路径非法字符")
    if SELECTED_MODEL not in MODEL_LIBRARY:
        raise ValueError(f"SELECTED_MODEL 不在可用模型中：{SELECTED_MODEL}")
    if SELECTED_SEED not in ALL_SEEDS:
        raise ValueError(f"SELECTED_SEED 不在 ALL_SEEDS 中：{SELECTED_SEED}")
    if SCHEDULER_NAME not in {"plateau", "cosine"}:
        raise ValueError("SCHEDULER_NAME 只能是 plateau 或 cosine")
    if (CHIP_HEIGHT, CHIP_WIDTH) != (512, 512):
        raise ValueError("当前固定芯片必须保持 512x512")
    if not 0 < PATCH_SIZE <= min(CHIP_HEIGHT, CHIP_WIDTH):
        raise ValueError("PATCH_SIZE 必须大于 0 且不能超过芯片尺寸")
    if not 0 < SENSOR_STRIDE <= PATCH_SIZE:
        raise ValueError("SENSOR_STRIDE 必须满足 0 < stride <= patch size")
    if (
        MICRO_BATCH_SIZE <= 0
        or EFFECTIVE_BATCH_SIZE <= 0
        or PATCHES_PER_EPOCH <= 0
        or EPOCHS <= 0
    ):
        raise ValueError("micro batch、有效 batch、每轮样本数和 epoch 必须是正整数")
    if EFFECTIVE_BATCH_SIZE % MICRO_BATCH_SIZE:
        raise ValueError("EFFECTIVE_BATCH_SIZE 必须能被 MICRO_BATCH_SIZE 整除")
    for probability_name in (
        "horizontal_flip_probability",
        "vertical_flip_probability",
        "transpose_probability",
        "random_spatial_scale_probability",
    ):
        probability = float(AUGMENTATION[probability_name])
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"AUGMENTATION['{probability_name}'] 必须在 0 到 1 之间")
    lower, upper = AUGMENTATION["intensity_scale_range"]
    if not 0 < float(lower) <= float(upper):
        raise ValueError("强度缩放范围必须为正且递增")
    scale_lower, scale_upper = (float(value) for value in AUGMENTATION["spatial_scale_range"])
    if not 0 < scale_lower <= 1.0 <= scale_upper:
        raise ValueError(
            "AUGMENTATION['spatial_scale_range'] 必须满足 0 < 最小值 <= 1 <= 最大值"
        )
    if AUGMENTATION.get("spectral_perturbation"):
        raise ValueError("禁止逐波段独立光谱扰动，请保持 spectral_perturbation=False")
    if not 0 < INFERENCE_STRIDE <= INFERENCE_BLOCK_SIZE <= 512:
        raise ValueError("整片推理必须满足 0 < stride <= block size <= 512")


def experiment_dict(model: str | None = None, seed: int | None = None) -> dict:
    """返回可写入结果目录的普通字典，不夹带 Python 对象。"""

    validate_user_settings()
    selected_model = model or SELECTED_MODEL
    selected_seed = int(SELECTED_SEED if seed is None else seed)
    if selected_model not in MODEL_LIBRARY or selected_seed not in ALL_SEEDS:
        raise ValueError("模型或随机种子不在正式实验矩阵中")
    return {
        "project_version": PROJECT_VERSION,
        "experiment_version": EXPERIMENT_VERSION,
        "model": selected_model,
        "seed": selected_seed,
        "epochs": EPOCHS,
        "patch_size": PATCH_SIZE,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "patches_per_epoch": PATCHES_PER_EPOCH,
        "chip_height": CHIP_HEIGHT,
        "chip_width": CHIP_WIDTH,
        "sensor_stride": SENSOR_STRIDE,
        "calibration_release": str(CALIBRATION_RELEASE),
        "augmentation": dict(AUGMENTATION),
        "noise_levels": list(NOISE_LEVELS),
        "loss_profile": LOSS_PROFILE,
        "scheduler_name": SCHEDULER_NAME,
    }


def all_experiments() -> list[dict]:
    """返回当前设置中可直接运行的模型/种子组合。"""

    return [experiment_dict(SELECTED_MODEL, seed) for seed in ALL_SEEDS]


def ablation_experiments() -> list[dict]:
    """返回 exp003 的三个单种子消融任务，不改变正式训练设置。"""

    rows = []
    for model in ABLATION_MODELS:
        row = experiment_dict(model, ABLATION_SEED)
        row["experiment_version"] = ABLATION_EXPERIMENT_VERSION
        rows.append(row)
    return rows


def stage_reduction_experiments() -> list[dict]:
    """返回5阶段和7阶段双消融任务，并固定为远端exp003的公平训练设置。"""

    rows = []
    for model in STAGE_REDUCTION_MODELS:
        row = experiment_dict(model, STAGE_REDUCTION_SEED)
        row.update({
            "experiment_version": STAGE_REDUCTION_EXPERIMENT_VERSION,
            "epochs": STAGE_REDUCTION_EPOCHS,
            "micro_batch_size": 1,
            "effective_batch_size": 4,
            "patches_per_epoch": 2048,
        })
        rows.append(row)
    return rows


def denoiser_memory_experiments() -> list[dict]:
    """返回与 exp005 公平对应的5/7阶段去噪隐藏特征记忆任务。"""

    rows = []
    for model in DENOISER_MEMORY_MODELS:
        row = experiment_dict(model, DENOISER_MEMORY_SEED)
        row.update({
            "experiment_version": DENOISER_MEMORY_EXPERIMENT_VERSION,
            "epochs": DENOISER_MEMORY_EPOCHS,
            "micro_batch_size": 1,
            "effective_batch_size": 4,
            "patches_per_epoch": 2048,
        })
        rows.append(row)
    return rows


def denoiser_memory_no_momentum_experiments() -> list[dict]:
    """返回 exp007 的5/7阶段去噪隐藏特征记忆无动量任务。"""

    rows = []
    for model in DENOISER_MEMORY_NO_MOMENTUM_MODELS:
        row = experiment_dict(model, DENOISER_MEMORY_NO_MOMENTUM_SEED)
        row.update({
            "experiment_version": DENOISER_MEMORY_NO_MOMENTUM_EXPERIMENT_VERSION,
            "epochs": DENOISER_MEMORY_NO_MOMENTUM_EPOCHS,
            "micro_batch_size": 1,
            "effective_batch_size": 4,
            "patches_per_epoch": 2048,
        })
        rows.append(row)
    return rows


def phi_unet_memory_experiments() -> list[dict]:
    """返回 exp008 的5/7阶段 Phi 条件单窗口 U-Net 记忆任务。"""

    rows = []
    for model in PHI_UNET_MEMORY_MODELS:
        row = experiment_dict(model, PHI_UNET_MEMORY_SEED)
        row.update({
            "experiment_version": PHI_UNET_MEMORY_EXPERIMENT_VERSION,
            "epochs": PHI_UNET_MEMORY_EPOCHS,
            "micro_batch_size": 1,
            "effective_batch_size": 4,
            "patches_per_epoch": 2048,
        })
        rows.append(row)
    return rows
