"""V6 本地训练集中设置；只改 ACTIVE_EXPERIMENT_ID 即可选择模型。"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_VERSION = "1.0.0"
SEED = 20260729

# 用户只需在四个身份中选一个。运行07前还需把 START_TRAINING 改为 True。
ACTIVE_EXPERIMENT_ID = "v6_5stage_clean"
START_TRAINING = False

DATASET_CACHE = Path(
    os.environ.get(
        "V6_DATASET_CACHE",
        str((PROJECT_ROOT / "../decoder_workflow/03_运行数据/icvl_121_float32_cache").resolve()),
    )
).expanduser().resolve()
CALIBRATION_RELEASE = (
    PROJECT_ROOT / "03_资源/标定/release_256x256_simulation_v1"
).resolve()
RESULT_ROOT = PROJECT_ROOT / "05_结果"

PATCH_SIZE = 256
PATCHES_PER_EPOCH = 2048
EPOCHS = 200
MICRO_BATCH_SIZE = 4
EFFECTIVE_BATCH_SIZE = 4
VALIDATION_INTERVAL = 5
LOSS_PROFILE = "B"
SCHEDULER_NAME = "cosine"
INITIAL_LEARNING_RATE = 1e-4
MINIMUM_LEARNING_RATE = 1e-6
WARMUP_EPOCHS = 5
USE_BF16 = True

AUGMENTATION = {
    "enabled": True,
    "horizontal_flip": True,
    "horizontal_flip_probability": 0.5,
    "vertical_flip": True,
    "vertical_flip_probability": 0.5,
    "transpose": True,
    "transpose_probability": 0.5,
    "global_intensity_scale": True,
    "intensity_scale_range": [0.9, 1.1],
    "random_spatial_scale": True,
    "random_spatial_scale_probability": 0.5,
    "spatial_scale_range": [0.9, 1.1],
    "spectral_perturbation": False,
    "smooth_illumination_augmentation": False,
}

EXPERIMENT_IDENTITIES = {
    "v6_5stage_clean": {"stages": 5, "noise_mode": "none", "experiment_version": "exp001_clean"},
    "v6_7stage_clean": {"stages": 7, "noise_mode": "none", "experiment_version": "exp001_clean"},
    "v6_5stage_mixed": {"stages": 5, "noise_mode": "mixed_reference_photons", "experiment_version": "exp002_mixed_noise"},
    "v6_7stage_mixed": {"stages": 7, "noise_mode": "mixed_reference_photons", "experiment_version": "exp002_mixed_noise"},
}


def _row(experiment_id: str) -> dict:
    identity = EXPERIMENT_IDENTITIES[experiment_id]
    clean = identity["noise_mode"] == "none"
    return {
        "project_version": PROJECT_VERSION,
        "experiment_version": identity["experiment_version"],
        "model": experiment_id,
        "seed": SEED,
        "epochs": EPOCHS,
        "patch_size": PATCH_SIZE,
        "patches_per_epoch": PATCHES_PER_EPOCH,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "validation_interval": VALIDATION_INTERVAL,
        "loss_profile": LOSS_PROFILE,
        "scheduler_name": SCHEDULER_NAME,
        "initial_learning_rate": INITIAL_LEARNING_RATE,
        "minimum_learning_rate": MINIMUM_LEARNING_RATE,
        "warmup_epochs": WARMUP_EPOCHS,
        "use_bf16": USE_BF16,
        "noise_mode": identity["noise_mode"],
        "noise_levels": [None] if clean else [None, 40_000, 10_000],
        "read_noise_electrons": 0.0 if clean else 5.0,
        "sample_calibration_uncertainty": False,
        "augmentation": dict(AUGMENTATION),
        "sampling_profile": "v6_balanced_scene_dynamic",
        "calibration_release": str(CALIBRATION_RELEASE),
        "calibration_kind": "simulation",
        "formal_training_allowed": False,
        "weight_initialization": "from_scratch",
    }


def experiment_dict() -> dict:
    return _row(ACTIVE_EXPERIMENT_ID)


def direct_fusion_clean_experiments() -> list[dict]:
    return [_row(name) for name in ("v6_5stage_clean", "v6_7stage_clean")]


def direct_fusion_mixed_noise_experiments() -> list[dict]:
    return [_row(name) for name in ("v6_5stage_mixed", "v6_7stage_mixed")]


def direct_fusion_remote_experiments() -> list[dict]:
    return direct_fusion_clean_experiments() + direct_fusion_mixed_noise_experiments()


def validate_user_settings() -> None:
    if ACTIVE_EXPERIMENT_ID not in EXPERIMENT_IDENTITIES:
        raise ValueError(f"ACTIVE_EXPERIMENT_ID 不合法：{ACTIVE_EXPERIMENT_ID}")
    if PATCH_SIZE != 256 or PATCHES_PER_EPOCH != 2048 or EPOCHS != 200:
        raise ValueError("V6 固定使用 patch256、2048块/轮、200轮")
    if MICRO_BATCH_SIZE != 4 or EFFECTIVE_BATCH_SIZE != 4:
        raise ValueError("按用户确认，V6 micro/effective batch 固定为4")
    if LOSS_PROFILE != "B" or VALIDATION_INTERVAL != 5:
        raise ValueError("V6 固定使用 Loss B 并每5轮验证")
