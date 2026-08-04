"""把用户设置、固定标定、冻结协议和场景缓存组装成一次实验。

建议阅读顺序：先看 ``load_user_settings``，再看 ``make_loaders``。本文件只负责
“把配置变成可运行对象”，不实现神经网络或损失公式。训练 batch 中的 measurement、
calibrated_response 和 target 分别是 ``[B,1,H,W]``、``[B,121,H,W]`` 和
``[B,121,H,W]``。

不要随意改动冻结协议、正式验证 bank 或场景划分；这些内容属于实验公平性合同。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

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
from .protocol import ProtocolConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / "00_实验设置.py"
CONFIG_ROOT = PROJECT_ROOT / "02_配置"
FROZEN_ROOT = CONFIG_ROOT / "冻结协议"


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


def configuration_hash(configuration: dict) -> str:
    """JSON 规范化后计算哈希，相同设置始终得到相同结果。"""

    encoded = json.dumps(configuration, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def settings_source_hash() -> str:
    return hashlib.sha256(SETTINGS_PATH.read_bytes()).hexdigest()


def selected_experiment() -> dict:
    settings = load_user_settings()
    return settings.experiment_dict()


def experiment_rows() -> list[dict]:
    settings = load_user_settings()
    return settings.all_experiments()


# =============================================================================
# 2. 冻结资源和数据位置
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


def load_protocol() -> tuple[dict, ProtocolConfig, LossReferences]:
    """读取冻结的物理协议和七项损失参考值。"""
    manifest = read_json(FROZEN_ROOT / "protocol_manifest.json")
    protocol_values = {**manifest["protocol"], "noise_levels": tuple(load_user_settings().NOISE_LEVELS)}
    protocol = ProtocolConfig(**protocol_values)
    loss_payload = read_json(FROZEN_ROOT / "loss_references.json")
    references = LossReferences(
        loss_payload["values"],
        loss_payload["bank_hash"],
        float(loss_payload["latent_reference"]),
    )
    return manifest, protocol, references


# =============================================================================
# 3. 固定验证数据
# =============================================================================


def validation_dataset(
    valid_paths: list[Path],
    protocol: ProtocolConfig,
    bank: dict,
    split: str,
    release: CalibrationRelease,
    experiment: dict,
) -> K16PatchDataset:
    """按照冻结坐标建立验证集，不在评估时重新随机抽位置。"""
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
        protocol,
        release,
        len(cases),
        128,
        20260821,
        training=False,
        fixed_positions=positions,
        fixed_noise_levels=[row["noise_n_reference"] for row in cases],
        fixed_noise_seeds=[row["noise_seed"] for row in cases],
        release_hash=release.release_hash,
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
    _, protocol, _ = load_protocol()
    release = calibration_release(experiment["calibration_release"])
    train_paths, _, valid_paths = split_cache_scenes(cache_directory())
    train_dataset = K16PatchDataset(
        train_paths,
        protocol,
        release,
        experiment["patches_per_epoch"],
        experiment["patch_size"],
        experiment["seed"],
        training=True,
        release_hash=release.release_hash,
        augmentation_config=experiment["augmentation"],
        chip_height=experiment["chip_height"],
        chip_width=experiment["chip_width"],
        sensor_stride=experiment["sensor_stride"],
    )
    bank = read_json(FROZEN_ROOT / "checkpoint_bank.json")
    accurate = validation_dataset(valid_paths, protocol, bank, "checkpoint_40", release, experiment)
    calibrated = validation_dataset(valid_paths, protocol, bank, "checkpoint_40", release, experiment)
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
    _, protocol, _ = load_protocol()
    experiment = experiment_rows()[0]
    release = calibration_release(experiment["calibration_release"])
    _, _, valid_paths = split_cache_scenes(cache_directory())
    bank = read_json(FROZEN_ROOT / "formal_selection_bank.json")
    accurate = validation_dataset(valid_paths, protocol, bank, "formal_selection_60", release, experiment)
    calibrated = validation_dataset(valid_paths, protocol, bank, "formal_selection_60", release, experiment)
    options = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": 2,
        "pin_memory": True,
        "collate_fn": collate_k16_evaluation,
    }
    return DataLoader(accurate, **options), DataLoader(calibrated, **options)
