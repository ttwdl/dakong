"""V6 实验组装：单块256标定、动态训练与固定验证/测试。"""

from __future__ import annotations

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
from .models.common_blocks import ImagingConfig
from .objectives import LossReferences
from .physical_config import build_physical_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / "05_本地训练设置.py"
RUN_DATA_ROOT = PROJECT_ROOT / "02_配置" / "运行数据"


def load_user_settings() -> ModuleType:
    if not SETTINGS_PATH.is_file():
        raise FileNotFoundError(f"缺少用户设置：{SETTINGS_PATH}")
    specification = importlib.util.spec_from_file_location(
        "v6_clean_user_settings", SETTINGS_PATH
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"无法加载：{SETTINGS_PATH}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.validate_user_settings()
    return module


def selected_experiment() -> dict:
    return load_user_settings().experiment_dict()


def direct_fusion_clean_rows() -> list[dict]:
    return load_user_settings().direct_fusion_clean_experiments()


def direct_fusion_mixed_noise_rows() -> list[dict]:
    return load_user_settings().direct_fusion_mixed_noise_experiments()


def direct_fusion_remote_rows() -> list[dict]:
    return load_user_settings().direct_fusion_remote_experiments()


def experiment_rows() -> list[dict]:
    return direct_fusion_remote_rows()


def result_root() -> Path:
    return Path(load_user_settings().RESULT_ROOT).expanduser().resolve()


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"缺少运行数据：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def cache_directory() -> Path:
    path = Path(load_user_settings().DATASET_CACHE).expanduser().resolve()
    if not (path / "manifest.json").is_file():
        raise FileNotFoundError(f"ICVL缓存不完整：{path}")
    return path


def calibration_release(configured_path: str | Path | None = None) -> CalibrationRelease:
    configured = (
        configured_path
        if configured_path is not None
        else load_user_settings().CALIBRATION_RELEASE
    )
    release = load_calibration_release(Path(configured).expanduser().resolve())
    if release.response.shape != (121, 256, 256):
        raise ValueError(f"V6标定必须为[121,256,256]，实际{release.response.shape}")
    return release


def load_runtime_config(
    experiment: dict | None = None,
) -> tuple[ImagingConfig, LossReferences]:
    settings = load_user_settings()
    effective = experiment or selected_experiment()
    levels = tuple(effective.get("noise_levels", [None]))
    read_noise = float(effective.get("read_noise_electrons", 0.0))
    imaging_config = build_physical_config(
        levels, read_noise_electrons=read_noise
    )
    payload = read_json(RUN_DATA_ROOT / "损失参考值_patch256_v6.json")
    if payload.get("patch_size") != settings.PATCH_SIZE or payload.get("sample_count") != 40:
        raise ValueError("V6损失参考必须来自相同标定下40个patch256无噪声样本")
    references = LossReferences(
        payload["values"], float(payload.get("latent_reference", 1.0))
    )
    return imaging_config, references


def _fixed_dataset(
    paths: list[Path],
    experiment: dict,
    bank_name: str,
    split: str,
    *,
    unified_test_noise: bool = False,
) -> K16PatchDataset:
    runtime_experiment = (
        {
            **experiment,
            "noise_levels": [None, 40_000, 10_000],
            "read_noise_electrons": 5.0,
        }
        if unified_test_noise
        else experiment
    )
    imaging_config, _ = load_runtime_config(runtime_experiment)
    release = calibration_release(experiment["calibration_release"])
    bank = read_json(RUN_DATA_ROOT / bank_name)
    lookup = {
        (int(row["scene_index"]), int(row["position_index"])): row
        for row in bank["positions"]
    }
    cases = [row for row in bank["cases"] if row["selection_split"] == split]
    if not unified_test_noise and experiment["noise_mode"] == "none":
        cases = [row for row in cases if row["noise_n_reference"] is None]
    fixed_positions: list[tuple[int, int, int]] = []
    noise_levels: list[int | None] = []
    noise_seeds: list[int] = []
    for case in cases:
        position = lookup[(int(case["scene_index"]), int(case["position_index"]))]
        fixed_positions.append(
            (int(position["scene_index"]), int(position["top"]), int(position["left"]))
        )
        noise_levels.append(case["noise_n_reference"])
        noise_seeds.append(int(case["noise_seed"]))
    return K16PatchDataset(
        paths,
        imaging_config,
        release,
        len(cases),
        256,
        int(experiment["seed"]),
        training=False,
        fixed_positions=fixed_positions,
        fixed_noise_levels=noise_levels,
        fixed_noise_seeds=noise_seeds,
        augmentation_config={"enabled": False},
        sampling_profile="v6_fixed_scene_positions",
    )


def _evaluation_loader(dataset: K16PatchDataset) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_k16_evaluation,
    )


def make_loaders(experiment: dict) -> dict[str, DataLoader]:
    imaging_config, _ = load_runtime_config(experiment)
    release = calibration_release(experiment["calibration_release"])
    train_paths, _, valid_paths = split_cache_scenes(cache_directory())
    train_dataset = K16PatchDataset(
        train_paths,
        imaging_config,
        release,
        int(experiment["patches_per_epoch"]),
        256,
        int(experiment["seed"]),
        training=True,
        augmentation_config=experiment["augmentation"],
        sampling_profile="v6_balanced_scene_dynamic",
    )
    validation = _fixed_dataset(
        valid_paths,
        experiment,
        "验证位置_patch256_three_noise_v6.json",
        "validation_best_100",
    )
    generator = torch.Generator().manual_seed(
        set_experiment_random_state(int(experiment["seed"])).spatial_sampling
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(experiment["micro_batch_size"]),
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_k16,
        generator=generator,
    )
    validation_loader = _evaluation_loader(validation)
    return {
        "train": train_loader,
        "validation_accurate": validation_loader,
        "validation_calibrated": validation_loader,
    }


def make_test_loader(experiment: dict) -> DataLoader:
    _, _, _, test_paths = split_cache_scenes(
        cache_directory(), include_test=True
    )
    dataset = _fixed_dataset(
        test_paths,
        experiment,
        "独立测试位置_patch256_three_noise_v6.json",
        "independent_test_100",
        unified_test_noise=True,
    )
    return _evaluation_loader(dataset)


def run_directory(experiment: dict) -> Path:
    return (
        result_root()
        / experiment["project_version"]
        / experiment["experiment_version"]
        / experiment["model"]
        / f"seed{experiment['seed']}"
    )
