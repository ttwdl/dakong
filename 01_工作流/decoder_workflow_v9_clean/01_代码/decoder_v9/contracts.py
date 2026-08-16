"""V9 固定模型与张量合同。"""

PROJECT_VERSION = "v9_clean"
EXPERIMENT_VERSION = "v9_eleventh_full121_softmax_slot16_qk_v6_lossc_zerocharb"
MODEL_IDENTITY = "v9_eleventh_strict_full121_softmax_slot16_qk_zerocharb"
TRAINING_PURPOSE = "simulation_research_only"
BANDS = 121
SPECTRAL_WINDOW = 4
SPECTRAL_SLOTS = SPECTRAL_WINDOW * SPECTRAL_WINDOW
SPECTRAL_QK_INPUT_WIDTH = SPECTRAL_SLOTS * 2
SPECTRAL_QK_WIDTH = SPECTRAL_SLOTS
RELATION_PHI_REFERENCE_KIND = "valid_pixel_global_rms"
RELATION_PHI_REFERENCE = 0.4090171722974383
SPECTRAL_RMS_EPSILON = 1e-6


def make_run_version(experiment: dict) -> str:
    """生成训练、续训、验证和测试共同使用的唯一运行身份。"""

    return "/".join(
        [
            str(experiment["project_version"]),
            str(experiment["experiment_version"]),
            str(experiment["model"]),
            f"seed{experiment['seed']}",
            str(experiment["noise_mode"]),
        ]
    )
