"""V9 最小光谱/Phi 消融的唯一用户设置入口。

数组序号由 ``V9_ABLATION_INDEX`` 自动选择，用户不需要手工改模型代码。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
PROJECT_VERSION = "v9_clean"
EXPERIMENT_VERSION = "v9_minimum_phi_factorial_slot16_v3_lossc_zerocharb"
VARIANT_IDENTITIES = {
    "01_no_spectral_phi_qk": "v9_eleventh_full121_slot16_no_spectral_phi_qk_zerocharb",
    "02_no_spectral_branch": "v9_eleventh_full121_slot16_no_spectral_branch_zerocharb",
    "03_no_spatial_phi_qk": "v9_eleventh_full121_slot16_no_spatial_phi_qk_zerocharb",
    "04_no_spatial_and_spectral_phi_qk": "v9_eleventh_full121_slot16_no_spatial_and_spectral_phi_qk_zerocharb",
}
VARIANTS = tuple(VARIANT_IDENTITIES)
TRAINING_PURPOSE = "simulation_research_only"
EXECUTION_SITE = os.environ.get("V9_EXECUTION_SITE", "local_single_rtx4090")
SEED = 20260729
RELATION_PHI_REFERENCE_KIND = "valid_pixel_global_rms"
RELATION_PHI_REFERENCE = 0.4090171722974383

DATASET_CACHE = Path(
    os.environ.get(
        "V9_DATASET_CACHE",
        str(PROJECT_ROOT.parent / "decoder_workflow" / "03_运行数据" / "icvl_121_float32_cache"),
    )
).resolve()
CALIBRATION_RELEASE = (PROJECT_ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1").resolve()
RESULT_ROOT = Path(
    os.environ.get("V9_RESULT_ROOT", str(PROJECT_ROOT / "05_结果" / "local_single"))
).resolve()

PATCH_SIZE = 256
PATCHES_PER_EPOCH = 2048
EPOCHS = 200
MICRO_BATCH_SIZE = 4
EFFECTIVE_BATCH_SIZE = 4
VALIDATION_INTERVAL = 5
LOSS_PROFILE = "C"
INITIAL_LEARNING_RATE = 1e-4
MINIMUM_LEARNING_RATE = 1e-6
WARMUP_EPOCHS = 5
USE_BF16 = True
CHECKPOINT_EPOCHS = [5, 10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200]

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


def _experiment_row(variant: str) -> dict:
    """生成一个固定消融任务；除目标路径外训练合同完全相同。"""

    if variant not in VARIANT_IDENTITIES:
        raise KeyError(f"未知消融：{variant}")
    no_spectral_phi = variant in {
        "01_no_spectral_phi_qk",
        "04_no_spatial_and_spectral_phi_qk",
    }
    no_spatial_phi = variant in {
        "03_no_spatial_phi_qk",
        "04_no_spatial_and_spectral_phi_qk",
    }
    no_spectral_branch = variant == "02_no_spectral_branch"
    model_identity = VARIANT_IDENTITIES[variant]

    return {
        "project_version": PROJECT_VERSION,
        "experiment_version": EXPERIMENT_VERSION,
        "model_identity": model_identity,
        "training_purpose": TRAINING_PURPOSE,
        "execution_site": EXECUTION_SITE,
        "model": variant,
        "variant": variant,
        "stages": 5,
        "seed": SEED,
        "epochs": EPOCHS,
        "scheduler_horizon_epochs": EPOCHS,
        "patch_size": PATCH_SIZE,
        "patches_per_epoch": PATCHES_PER_EPOCH,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "validation_interval": VALIDATION_INTERVAL,
        "loss_profile": LOSS_PROFILE,
        "charbonnier_form": "sqrt_error2_plus_epsilon2_minus_epsilon",
        "charbonnier_epsilon": 1e-3,
        "measurement_reference_kind": "train162_center_measurement_signal_scale",
        "scheduler_name": "cosine",
        "initial_learning_rate": INITIAL_LEARNING_RATE,
        "minimum_learning_rate": MINIMUM_LEARNING_RATE,
        "warmup_epochs": WARMUP_EPOCHS,
        "use_bf16": USE_BF16,
        "noise_mode": "none",
        "noise_levels": [None],
        "read_noise_electrons": 0.0,
        "sample_calibration_uncertainty": False,
        "augmentation": dict(AUGMENTATION),
        "sampling_profile": "v9_balanced_scene_dynamic",
        "calibration_release": str(CALIBRATION_RELEASE),
        "calibration_kind": "simulation",
        "weight_initialization": "from_scratch",
        "supervision": "final_only",
        "loss_b_shape_norm_stabilization": "clamp_squared_norm_before_sqrt_1e-8",
        "convolution_variant": "strict_slotwise_pointwise",
        "ablation": variant,
        "phi_in_hqs": True,
        "phi_in_prior": not (no_spatial_phi and (no_spectral_phi or no_spectral_branch)),
        "phi_in_spatial_qk": not no_spatial_phi,
        "phi_in_spectral_qk": not no_spectral_phi and not no_spectral_branch,
        "spatial_branch": True,
        "spectral_branch": not no_spectral_branch,
        "spatial_attention_output_projection": "removed",
        "spatial_qk_fusion": "image_only_conv1x1" if no_spatial_phi else "concat_then_conv1x1",
        "spatial_qk_input_multiplier": 1 if no_spatial_phi else 2,
        "spectral_output_projection": "retained",
        "spectral_qk_fusion": (
            "absent" if no_spectral_branch else
            "image_only_linear" if no_spectral_phi else
            "concat_then_linear"
        ),
        "spectral_qk_input_width": 0 if no_spectral_branch else 16 if no_spectral_phi else 32,
        "spectral_qk_width": 16,
        "spectral_relation_shape": "full_121x121",
        "spectral_wavelength_embedding": False,
        "spectral_attention": "absent" if no_spectral_branch else "scaled_dot_product_softmax",
        "spectral_qk_normalization": "whole_window_rms",
        "spectral_value_normalization": "whole_window_rms",
        "spectral_ffn": "absent" if no_spectral_branch else "per_pixel_121_484_121",
        "spectral_memory": "absent" if no_spectral_branch else "post_attention_post_ffn_hidden",
        "relation_phi_scaling": "fixed_valid_pixel_global_rms",
        "relation_phi_reference_kind": RELATION_PHI_REFERENCE_KIND,
        "relation_phi_reference": RELATION_PHI_REFERENCE,
        "phi_in_hqs_form": "raw",
        "phi_in_qk_form": (
            "absent_from_attention_qk" if no_spatial_phi and (no_spectral_phi or no_spectral_branch) else
            "spectral_only_fixed_reference_scaled" if no_spatial_phi else
            "spatial_only_fixed_reference_scaled" if no_spectral_phi or no_spectral_branch else
            "fixed_reference_scaled"
        ),
        "spectral_branch_scale_control": "none",
        "domain_fusion": "linear",
        "strict_paired_slot_pyramid": True,
        "image_phi_projection_weights": "phi_projection_absent" if no_spatial_phi else "separate",
        "pre_attention_spatial_normalization": "pixel_channel_layer_norm",
        "checkpoint_epochs": list(CHECKPOINT_EPOCHS),
        "formal_training_allowed": False,
    }


def experiment_rows() -> list[dict]:
    return [_experiment_row(variant) for variant in VARIANTS]


def selected_experiment() -> dict:
    raw = os.environ.get("V9_ABLATION_INDEX", "0")
    try:
        index = int(raw)
    except ValueError as error:
        raise ValueError(f"V9_ABLATION_INDEX 必须是0到3，实际={raw!r}") from error
    rows = experiment_rows()
    if index not in range(len(rows)):
        raise ValueError(f"V9_ABLATION_INDEX 必须是0到3，实际={index}")
    return rows[index]


def validate_user_settings() -> None:
    rows = experiment_rows()
    if [row["variant"] for row in rows] != list(VARIANTS):
        raise ValueError("V9 消融顺序必须固定为数组0-3")
    for row in rows:
        expected = {
            "project_version": PROJECT_VERSION,
            "experiment_version": EXPERIMENT_VERSION,
            "model_identity": VARIANT_IDENTITIES[row["variant"]],
            "training_purpose": TRAINING_PURPOSE,
            "seed": SEED,
            "patch_size": PATCH_SIZE,
            "patches_per_epoch": PATCHES_PER_EPOCH,
            "epochs": EPOCHS,
            "micro_batch_size": MICRO_BATCH_SIZE,
            "effective_batch_size": EFFECTIVE_BATCH_SIZE,
            "loss_profile": LOSS_PROFILE,
            "charbonnier_form": "sqrt_error2_plus_epsilon2_minus_epsilon",
            "charbonnier_epsilon": 1e-3,
            "measurement_reference_kind": "train162_center_measurement_signal_scale",
            "spectral_qk_width": 16,
            "spectral_relation_shape": "full_121x121",
            "spectral_wavelength_embedding": False,
            "spectral_qk_normalization": "whole_window_rms",
            "spectral_value_normalization": "whole_window_rms",
            "relation_phi_scaling": "fixed_valid_pixel_global_rms",
            "relation_phi_reference_kind": RELATION_PHI_REFERENCE_KIND,
            "relation_phi_reference": RELATION_PHI_REFERENCE,
            "phi_in_hqs_form": "raw",
            "spectral_branch_scale_control": "none",
            "formal_training_allowed": False,
        }
        for key, value in expected.items():
            if row[key] != value:
                raise ValueError(f"V9 固定合同被修改：{key}={row[key]!r}")
    if not CALIBRATION_RELEASE.is_dir():
        raise FileNotFoundError(f"缺少 V9 标定 release：{CALIBRATION_RELEASE}")
    response = np.load(CALIBRATION_RELEASE / "phi_calibrated.npy", mmap_mode="r")
    valid = np.load(CALIBRATION_RELEASE / "valid_pixel_mask.npy", mmap_mode="r")
    valid_values = np.asarray(response[:, valid], dtype=np.float64)
    observed_reference = float(np.sqrt(np.mean(valid_values * valid_values)))
    if not np.isclose(observed_reference, RELATION_PHI_REFERENCE, rtol=0.0, atol=1e-12):
        raise ValueError(
            "标定响应RMS与V9关系单位合同不一致："
            f"expected={RELATION_PHI_REFERENCE}, observed={observed_reference}"
        )
