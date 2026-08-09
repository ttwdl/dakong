"""把用户设置、标定输入、运行数据和场景缓存组装成一次实验。

建议阅读顺序：先看 ``load_user_settings``，再看 ``make_loaders``。本文件只负责
“把配置变成可运行对象”，不实现神经网络或损失公式。训练 batch 中的 measurement、
calibrated_response 和 target 分别是 ``[B,1,H,W]``、``[B,121,H,W]`` 和
``[B,121,H,W]``。

物理配置和固定验证位置用于保证同一实验内部可复现。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch.utils.data import DataLoader

from .calibration import CalibrationRelease, load_calibration_release
from .data import (
    K16PatchDataset,
    collate_k16,
    collate_k16_evaluation,
    set_experiment_random_state,
    split_cache_scenes,
)
from .objectives import LossReferences
from .physical_config import build_physical_config
from .imaging_physics import ImagingConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / "00_实验设置.py"
RUN_DATA_ROOT = PROJECT_ROOT / "02_配置" / "运行数据"


def load_user_settings() -> ModuleType:
    """每次从磁盘读取设置，避免编辑后仍使用旧的模块缓存。"""

    if not SETTINGS_PATH.is_file():
        raise FileNotFoundError(f"缺少用户设置脚本：{SETTINGS_PATH}")
    specification = importlib.util.spec_from_file_location("v3_clean_user_settings", SETTINGS_PATH)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"无法加载用户设置脚本：{SETTINGS_PATH}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.validate_user_settings()
    return module


def selected_experiment() -> dict:
    """读取 ``00_实验设置.py`` 当前选中的单个模型和种子设置。"""
    settings = load_user_settings()
    return settings.experiment_dict()


def experiment_rows() -> list[dict]:
    """生成远端数组使用的实验行：当前模型分别配对 ``ALL_SEEDS``。"""
    settings = load_user_settings()
    return settings.all_experiments()


def ablation_rows() -> list[dict]:
    """生成 exp003 两个单变量消融任务，供独立 Slurm 数组入口调用。"""
    settings = load_user_settings()
    return settings.ablation_experiments()


def stage_reduction_rows() -> list[dict]:
    """生成5阶段和7阶段双消融的两个远端训练任务。"""
    settings = load_user_settings()
    return settings.stage_reduction_experiments()


def denoiser_memory_rows() -> list[dict]:
    """生成“当前 X_t + 上一阶段 H_{t-1}”的5/7阶段公平对照任务。"""
    settings = load_user_settings()
    return settings.denoiser_memory_experiments()


def denoiser_memory_no_momentum_rows() -> list[dict]:
    """生成“上一阶段去噪隐藏特征记忆 + 无动量”的5/7阶段任务。"""
    settings = load_user_settings()
    return settings.denoiser_memory_no_momentum_experiments()


def phi_unet_memory_rows() -> list[dict]:
    """生成 exp008 的5/7阶段 Phi 条件单窗口 U-Net 记忆任务。"""
    settings = load_user_settings()
    return settings.phi_unet_memory_experiments()


# =============================================================================
# 2. 物理配置和数据位置
# =============================================================================


def result_root() -> Path:
    """每次读取设置中的结果目录，避免导入模块时缓存旧路径。"""
    return Path(load_user_settings().RESULT_ROOT).expanduser().resolve()


def read_json(path: Path) -> dict:
    """读取 UTF-8 JSON；缺失时直接指出应该先运行哪个检查脚本。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少文件：{path}。请先运行项目根目录的 01_检查V3Clean.py。")
    return json.loads(path.read_text(encoding="utf-8"))


def cache_directory() -> Path:
    """返回 ``00_实验设置.py`` 中声明的 ICVL 场景缓存。"""
    path = Path(load_user_settings().DATASET_CACHE).expanduser().resolve()
    if not (path / "manifest.json").is_file():
        raise FileNotFoundError(f"ICVL 缓存不完整：{path}。至少应包含 manifest.json。")
    return path


def calibration_release(configured_path: str | Path | None = None) -> CalibrationRelease:
    """只读加载一份固定标定 release，绝不在训练期间生成或修改响应。"""
    configured = configured_path if configured_path is not None else load_user_settings().CALIBRATION_RELEASE
    return load_calibration_release(Path(configured).expanduser().resolve())


def load_runtime_config() -> tuple[ImagingConfig, LossReferences]:
    """读取当前物理配置和七项损失参考值。"""
    imaging_config = build_physical_config(tuple(load_user_settings().NOISE_LEVELS))
    loss_payload = read_json(RUN_DATA_ROOT / "损失参考值.json")
    references = LossReferences(loss_payload["values"], float(loss_payload["latent_reference"]))
    return imaging_config, references


# =============================================================================
# 3. 固定验证数据
# =============================================================================


def validation_dataset(
    valid_paths: list[Path],
    imaging_config: ImagingConfig,
    bank: dict,
    split: str,
    release: CalibrationRelease,
    experiment: dict,
) -> K16PatchDataset:
    """按照固定坐标建立验证集，便于比较不同版本。"""
    position_lookup = {
        (row["scene_index"], row["position_index"]): (row["scene_index"], row["top"], row["left"])
        for row in bank["positions"]
    }
    cases = [row for row in bank["cases"] if row["selection_split"] == split]
    positions = []
    max_start = experiment["chip_height"] - 128
    max_column = experiment["chip_width"] - 128
    for row in cases:
        scene_index, top, left = position_lookup[(row["scene_index"], row["position_index"])]
        position_index = int(row["position_index"])
        sensor_top = (position_index * experiment["sensor_stride"]) % (max_start + 1)
        sensor_left = (position_index * experiment["sensor_stride"] * 2) % (max_column + 1)
        positions.append((scene_index, top, left, sensor_top, sensor_left))
    return K16PatchDataset(
        valid_paths,
        imaging_config,
        release,
        len(cases),
        128,
        20260821,
        training=False,
        fixed_positions=positions,
        fixed_noise_levels=[row["noise_n_reference"] for row in cases],
        fixed_noise_seeds=[row["noise_seed"] for row in cases],
        augmentation_config={"enabled": False},
        chip_height=experiment["chip_height"],
        chip_width=experiment["chip_width"],
        sensor_stride=experiment["sensor_stride"],
    )


# =============================================================================
# 4. 训练和正式评估 DataLoader
# =============================================================================


def make_loaders(experiment: dict) -> dict[str, DataLoader]:
    """建立随机训练集和每五轮使用的固定 checkpoint 验证集。"""
    imaging_config, _ = load_runtime_config()
    release = calibration_release(experiment["calibration_release"])
    train_paths, _, valid_paths = split_cache_scenes(cache_directory())
    train_dataset = K16PatchDataset(
        train_paths,
        imaging_config,
        release,
        experiment["patches_per_epoch"],
        experiment["patch_size"],
        experiment["seed"],
        training=True,
        augmentation_config=experiment["augmentation"],
        chip_height=experiment["chip_height"],
        chip_width=experiment["chip_width"],
        sensor_stride=experiment["sensor_stride"],
    )
    bank = read_json(RUN_DATA_ROOT / "训练过程验证位置.json")
    accurate = validation_dataset(valid_paths, imaging_config, bank, "checkpoint_40", release, experiment)
    calibrated = validation_dataset(valid_paths, imaging_config, bank, "checkpoint_40", release, experiment)
    generator = torch.Generator().manual_seed(set_experiment_random_state(experiment["seed"]).spatial_sampling)
    train_loader = DataLoader(
        train_dataset,
        batch_size=experiment["micro_batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_k16,
        generator=generator,
    )
    evaluation_options = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": 2,
        "pin_memory": True,
        "collate_fn": collate_k16_evaluation,
    }
    return {
        "train": train_loader,
        "checkpoint_accurate": DataLoader(accurate, **evaluation_options),
        "checkpoint_calibrated": DataLoader(calibrated, **evaluation_options),
    }


def make_formal_loaders() -> tuple[DataLoader, DataLoader]:
    """建立只用于正式模型选择的 60 个固定验证位置。"""
    imaging_config, _ = load_runtime_config()
    experiment = experiment_rows()[0]
    release = calibration_release(experiment["calibration_release"])
    _, _, valid_paths = split_cache_scenes(cache_directory())
    bank = read_json(RUN_DATA_ROOT / "正式验证位置.json")
    accurate = validation_dataset(valid_paths, imaging_config, bank, "formal_selection_60", release, experiment)
    calibrated = validation_dataset(valid_paths, imaging_config, bank, "formal_selection_60", release, experiment)
    options = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": 2,
        "pin_memory": True,
        "collate_fn": collate_k16_evaluation,
    }
    return DataLoader(accurate, **options), DataLoader(calibrated, **options)


def _test_positions(test_paths: list[Path], patch_size: int = 128) -> list[tuple[int, int, int]]:
    """为20个测试场景各生成5个固定位置，并均衡16种裁剪相位。"""
    phases = np.tile(np.arange(16), 7)[:100]
    np.random.default_rng(20260811).shuffle(phases)
    positions = []
    for scene_index, path in enumerate(test_paths):
        shape = np.load(path, mmap_mode="r").shape
        rng = np.random.default_rng(20260811 + scene_index)
        for position_index in range(5):
            target_row, target_column = divmod(int(phases[scene_index * 5 + position_index]), 4)
            top = int(rng.integers(0, shape[0] - patch_size + 1))
            left = int(rng.integers(0, shape[1] - patch_size + 1))
            top += (target_row - top) % 4
            left += (target_column - left) % 4
            if top + patch_size > shape[0]:
                top -= 4
            if left + patch_size > shape[1]:
                left -= 4
            positions.append((scene_index, top, left))
    return positions


def make_test_loader() -> DataLoader:
    """建立固定的20场景、5位置、3噪声独立测试集，共300个案例。"""
    imaging_config, _ = load_runtime_config()
    experiment = selected_experiment()
    release = calibration_release(experiment["calibration_release"])
    _, _, _, test_paths = split_cache_scenes(cache_directory(), include_test=True)
    positions = _test_positions(test_paths, experiment["patch_size"])
    expanded_positions = [position for position in positions for _ in range(3)]
    noise_levels = [noise for _ in positions for noise in (None, 40_000, 10_000)]
    noise_seeds = [20263000 + index for index in range(len(expanded_positions))]
    dataset = K16PatchDataset(
        test_paths,
        imaging_config,
        release,
        len(expanded_positions),
        experiment["patch_size"],
        20260812,
        training=False,
        fixed_positions=expanded_positions,
        fixed_noise_levels=noise_levels,
        fixed_noise_seeds=noise_seeds,
        augmentation_config={"enabled": False},
        chip_height=experiment["chip_height"],
        chip_width=experiment["chip_width"],
        sensor_stride=experiment["sensor_stride"],
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_k16_evaluation,
    )
