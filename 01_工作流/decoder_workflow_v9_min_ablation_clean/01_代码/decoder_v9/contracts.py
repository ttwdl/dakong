"""V9 最小光谱/Phi 消融的固定模型与张量合同。"""

PROJECT_VERSION = "v9_clean"
EXPERIMENT_VERSION = "v9_minimum_phi_factorial_slot16_v3_lossc_zerocharb"
FULL_REFERENCE_IDENTITY = "v9_eleventh_strict_full121_softmax_slot16_qk_zerocharb"
VARIANT_IDENTITIES = {
    "01_no_spectral_phi_qk": "v9_eleventh_full121_slot16_no_spectral_phi_qk_zerocharb",
    "02_no_spectral_branch": "v9_eleventh_full121_slot16_no_spectral_branch_zerocharb",
    "03_no_spatial_phi_qk": "v9_eleventh_full121_slot16_no_spatial_phi_qk_zerocharb",
    "04_no_spatial_and_spectral_phi_qk": "v9_eleventh_full121_slot16_no_spatial_and_spectral_phi_qk_zerocharb",
}
VARIANTS = tuple(VARIANT_IDENTITIES)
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
