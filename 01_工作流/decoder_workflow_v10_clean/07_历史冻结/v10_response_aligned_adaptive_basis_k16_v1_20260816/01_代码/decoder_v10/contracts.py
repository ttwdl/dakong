"""V10 唯一身份、物理单位和训练协议来源。"""
from dataclasses import asdict, dataclass

PROJECT_VERSION = "v10_clean"
EXPERIMENT_VERSION = "v10_response_aligned_adaptive_basis_k16_v1"
MODEL_IDENTITY = "v10_adaptive_orthogonal_basis_coefficient_unfolding_k16"
CHECKPOINT_SCHEMA_VERSION = 5
TRAINING_PURPOSE = "simulation_research_only"
SEED = 20260729
SPLIT_SEED = 20260728
STAGE_COUNT = 5
SPECTRAL_BASIS_RANK = 16
WAVELENGTHS = 121
X_REFERENCE = 2768.0400390625
Y_REFERENCE = 498793.96875
RESPONSE_REFERENCE = 1.0
RELATION_PHI_REFERENCE = 0.4090171722974383
RELATION_PHI_REFERENCE_KIND = "valid_pixel_global_rms"
LOSS_WEIGHTS = {"cube": 0.45, "shape": 0.20, "measurement": 0.20, "basis": 0.10, "phase": 0.05}

@dataclass(frozen=True)
class ExperimentContract:
    project_version: str = PROJECT_VERSION
    experiment_version: str = EXPERIMENT_VERSION
    model_identity: str = MODEL_IDENTITY
    checkpoint_schema_version: int = CHECKPOINT_SCHEMA_VERSION
    training_purpose: str = TRAINING_PURPOSE
    seed: int = SEED
    stage_count: int = STAGE_COUNT
    spectral_basis_rank: int = SPECTRAL_BASIS_RANK
    wavelengths: int = WAVELENGTHS
    x_reference: float = X_REFERENCE
    y_reference: float = Y_REFERENCE
    response_reference: float = RESPONSE_REFERENCE
    relation_phi_reference: float = RELATION_PHI_REFERENCE
    relation_phi_reference_kind: str = RELATION_PHI_REFERENCE_KIND
    loss_profile: str = "cube_shape_measurement_basis_phase_v1"

CONTRACT = ExperimentContract()

def as_dict() -> dict:
    return asdict(CONTRACT)
