"""第 00 步：V3 Clean 唯一需要经常手动修改的设置文件。

使用方法：直接打开本文件，只修改“用户设置区”的常量，然后打开对应的运行脚本，
修改后先运行 ``01_检查V3Clean.py``，检查通过再运行后续编号脚本。
不要在这里写训练循环，也不要修改下面的检查函数。
"""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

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

SELECTED_MODEL = "dauhst_cal_full"
SELECTED_SEED = 20260729

# 远端批量训练使用下面的 12 个模型和 3 个种子，共 36 项。
ALL_MODELS = (
    "dauhst_cal_full",
    "rdluf_cal_full",
    "maun_cal_full",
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

# =============================================================================
# 3. 训练块和训练数量
# =============================================================================

EPOCHS = 100                 # 完整训练轮数。
PATCH_SIZE = 128             # 每个训练块为 128x128。
MICRO_BATCH_SIZE = 1         # 显存中一次放几个样本。
PATCHES_PER_EPOCH = 2048     # 每轮随机组合多少个场景块和芯片响应块。
CHIP_HEIGHT = 512
CHIP_WIDTH = 512
SENSOR_STRIDE = 64           # 芯片覆盖采样的默认步长。
LOSS_PROFILE = "B"

# =============================================================================
# 4. 只作用于场景的物理一致增强
# =============================================================================

AUGMENTATION = {
    "enabled": True,
    "horizontal_flip": True,
    "horizontal_flip_probability": 0.5,
    "vertical_flip": True,
    "vertical_flip_probability": 0.5,
    "transpose": False,
    "transpose_probability": 0.5,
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
CHECKPOINT_PATH = RESULT_ROOT / "formal_main" / "请改成真实实验目录" / "best.pt"

# 实际 measurement 使用 .npy；允许 [512,512]、[1,512,512] 或 [1,1,512,512]。
MEASUREMENT_PATH = PROJECT_ROOT / "04_输入" / "measurement_512x512.npy"
INFERENCE_BLOCK_SIZE = 128
INFERENCE_STRIDE = 64
INFERENCE_OUTPUT = RESULT_ROOT / "manual_inference" / "reconstruction_121x512x512.npy"


def validate_user_settings() -> None:
    """尽早拦截容易造成无效实验的设置错误。"""

    if SELECTED_MODEL not in ALL_MODELS:
        raise ValueError(f"SELECTED_MODEL 不在当前 12 个 Full 模型中：{SELECTED_MODEL}")
    if SELECTED_SEED not in ALL_SEEDS:
        raise ValueError(f"SELECTED_SEED 不在 ALL_SEEDS 中：{SELECTED_SEED}")
    if (CHIP_HEIGHT, CHIP_WIDTH) != (512, 512):
        raise ValueError("当前固定芯片必须保持 512x512")
    if not 0 < PATCH_SIZE <= min(CHIP_HEIGHT, CHIP_WIDTH):
        raise ValueError("PATCH_SIZE 必须大于 0 且不能超过芯片尺寸")
    if not 0 < SENSOR_STRIDE <= PATCH_SIZE:
        raise ValueError("SENSOR_STRIDE 必须满足 0 < stride <= patch size")
    if MICRO_BATCH_SIZE <= 0 or PATCHES_PER_EPOCH <= 0 or EPOCHS <= 0:
        raise ValueError("batch size、每轮样本数和 epoch 必须是正整数")
    lower, upper = AUGMENTATION["intensity_scale_range"]
    if not 0 < float(lower) <= float(upper):
        raise ValueError("强度缩放范围必须为正且递增")
    if AUGMENTATION.get("spectral_perturbation"):
        raise ValueError("禁止逐波段独立光谱扰动，请保持 spectral_perturbation=False")
    if not 0 < INFERENCE_STRIDE <= INFERENCE_BLOCK_SIZE <= 512:
        raise ValueError("整片推理必须满足 0 < stride <= block size <= 512")


def experiment_dict(model: str | None = None, seed: int | None = None) -> dict:
    """返回可写入结果目录的普通字典，不夹带 Python 对象。"""

    validate_user_settings()
    selected_model = model or SELECTED_MODEL
    selected_seed = int(SELECTED_SEED if seed is None else seed)
    if selected_model not in ALL_MODELS or selected_seed not in ALL_SEEDS:
        raise ValueError("模型或随机种子不在正式实验矩阵中")
    return {
        "model": selected_model,
        "seed": selected_seed,
        "epochs": EPOCHS,
        "patch_size": PATCH_SIZE,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "patches_per_epoch": PATCHES_PER_EPOCH,
        "chip_height": CHIP_HEIGHT,
        "chip_width": CHIP_WIDTH,
        "sensor_stride": SENSOR_STRIDE,
        "calibration_release": str(CALIBRATION_RELEASE),
        "augmentation": dict(AUGMENTATION),
        "noise_levels": list(NOISE_LEVELS),
        "loss_profile": LOSS_PROFILE,
    }


def all_experiments() -> list[dict]:
    """按模型优先、种子其次的稳定顺序生成 36 项远端实验。"""

    return [experiment_dict(model, seed) for model in ALL_MODELS for seed in ALL_SEEDS]
