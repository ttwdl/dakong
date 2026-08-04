"""从 ICVL 场景和固定芯片 release 生成可复现的训练 batch。

顺序：场景划分 -> 独立抽场景/芯片坐标 -> 只增强场景 -> 裁固定响应 -> 前向
积分 -> 加测量噪声。target、measurement、response 分别为 ``[121,P,P]``、
``[1,P,P]``、``[121,P,P]``；这里绝不能增强标定响应。

建议阅读顺序：``K16PatchDataset.__getitem__`` -> ``collate_k16`` ->
``move_batch``。本文件还集中管理随机种子，保证断点恢复后采样顺序不漂移。
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .calibration import CalibrationRelease
from .protocol import (
    ProtocolConfig,
    SystemMetadata,
    add_measurement_noise,
    forward_operator,
    make_filter_index_map,
)


SPLIT_SEED = 20260728
SGD_SCENE_COUNT = 162
VALID_SCENE_COUNT = 20


def _derived_seed(base_seed: int, stream: str, epoch: int = 0, index: int = 0) -> int:
    payload = f"{int(base_seed)}|{stream}|{int(epoch)}|{int(index)}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") % (2**63 - 1)


@dataclass(frozen=True)
class ExperimentSeedStreams:
    experiment: int
    model_initialization: int
    spatial_sampling: int
    augmentation: int
    measurement_noise: int

    @classmethod
    def from_experiment_seed(cls, seed: int) -> "ExperimentSeedStreams":
        return cls(
            experiment=int(seed),
            model_initialization=_derived_seed(seed, "model_initialization"),
            spatial_sampling=_derived_seed(seed, "spatial_sampling"),
            augmentation=_derived_seed(seed, "augmentation"),
            measurement_noise=_derived_seed(seed, "measurement_noise"),
        )


def split_cache_scenes(
    cache_directory: str | Path,
    include_test: bool = False,
    frozen_selection: str | Path | None = None,
):
    """固定返回 162 SGD、0 loss-reference、20 validation；测试仅在人工冻结后返回。"""
    cache_directory = Path(cache_directory)
    manifest = json.loads((cache_directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest.get("expected_scene_count") != 202:
        raise RuntimeError("ICVL 121 波段缓存必须为完整 202 场景")
    paths = [cache_directory / item["cache_file"] for _, item in sorted(manifest["scenes"].items())]
    if len(paths) != 202 or not all(path.is_file() for path in paths):
        raise RuntimeError("ICVL 缓存清单与实际文件不一致")
    order = np.random.default_rng(SPLIT_SEED).permutation(202)
    sgd = [paths[i] for i in order[:SGD_SCENE_COUNT]]
    loss_reference: list[Path] = []
    valid_start = SGD_SCENE_COUNT
    valid = [paths[i] for i in order[valid_start:valid_start + VALID_SCENE_COUNT]]
    if not include_test:
        return sgd, loss_reference, valid
    if frozen_selection is None or not Path(frozen_selection).is_file():
        raise RuntimeError("独立测试集仍封存：需要人工确认后的不可覆盖冻结文件")
    frozen = json.loads(Path(frozen_selection).read_text(encoding="utf-8"))
    if frozen.get("frozen_before_test") is not True or frozen.get("test_used_for_selection") is not False:
        raise RuntimeError("冻结文件缺少测试隔离标记")
    return sgd, loss_reference, valid, [paths[i] for i in order[valid_start + VALID_SCENE_COUNT:]]


class K16PatchDataset(Dataset):
    def __init__(
        self,
        scene_paths: list[Path],
        protocol: ProtocolConfig,
        calibration_release: CalibrationRelease,
        sample_count: int,
        patch_size: int,
        seed: int,
        training: bool = True,
        fixed_positions: list[tuple[int, int, int]] | None = None,
        fixed_noise_levels: list[int | None] | None = None,
        fixed_noise_seeds: list[int] | None = None,
        release_hash: str = "UNRELEASED_LOCAL_AUDIT",
        augmentation_config: dict | None = None,
        chip_height: int = 512,
        chip_width: int = 512,
        sensor_stride: int = 64,
    ):
        if not scene_paths:
            raise ValueError("scene_paths 不能为空")
        self.scene_paths = list(scene_paths)
        self.protocol = protocol
        self.sample_count = int(sample_count)
        self.patch_size = int(patch_size)
        self.seed = int(seed)
        self.streams = ExperimentSeedStreams.from_experiment_seed(seed)
        self.training = bool(training)
        self.fixed_positions = fixed_positions
        self.fixed_noise_levels = fixed_noise_levels
        self.fixed_noise_seeds = fixed_noise_seeds
        self.release_hash = release_hash
        self.calibration_release = calibration_release
        self.chip_height = int(chip_height)
        self.chip_width = int(chip_width)
        self.sensor_stride = int(sensor_stride)
        self.augmentation_config = dict(augmentation_config or {})
        if self.calibration_release.response.shape != (121, self.chip_height, self.chip_width):
            raise ValueError("固定标定矩阵必须为 [121,chip_height,chip_width]")
        if self.chip_height < self.patch_size or self.chip_width < self.patch_size:
            raise ValueError("芯片尺寸必须不小于训练块尺寸")
        if fixed_positions is not None and len(fixed_positions) != sample_count:
            raise ValueError("fixed_positions 长度必须等于 sample_count")
        if fixed_noise_levels is not None and len(fixed_noise_levels) != sample_count:
            raise ValueError("固定噪声列表长度必须等于 sample_count")
        if fixed_noise_seeds is not None and len(fixed_noise_seeds) != sample_count:
            raise ValueError("固定噪声种子列表长度必须等于 sample_count")
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.sample_count

    def _sensor_position(self, rng: np.random.Generator, index: int) -> tuple[int, int]:
        max_top = self.chip_height - self.patch_size
        max_left = self.chip_width - self.patch_size
        rows = list(range(0, max_top + 1, self.sensor_stride))
        columns = list(range(0, max_left + 1, self.sensor_stride))
        if rows[-1] != max_top:
            rows.append(max_top)
        if columns[-1] != max_left:
            columns.append(max_left)
        coverage = [(row, column) for row in rows for column in columns]
        if index % 2 == 0:
            return coverage[(index // 2 + self.epoch) % len(coverage)]
        return int(rng.integers(max_top + 1)), int(rng.integers(max_left + 1))

    def _position(self, index: int) -> tuple[int, int, int, int, int]:
        if self.fixed_positions is not None:
            fixed = self.fixed_positions[index]
            if len(fixed) == 5:
                return tuple(int(value) for value in fixed)
            scene_index, top, left = (int(value) for value in fixed)
            sensor_top = top % (self.chip_height - self.patch_size + 1)
            sensor_left = left % (self.chip_width - self.patch_size + 1)
            return scene_index, top, left, sensor_top, sensor_left
        rng = np.random.default_rng(_derived_seed(self.streams.spatial_sampling, "patch", self.epoch, index))
        scene_index = int(rng.integers(len(self.scene_paths)))
        cube = np.load(self.scene_paths[scene_index], mmap_mode="r")
        top = int(rng.integers(0, cube.shape[0] - self.patch_size + 1))
        left = int(rng.integers(0, cube.shape[1] - self.patch_size + 1))
        sensor_top, sensor_left = self._sensor_position(rng, index)
        return scene_index, top, left, sensor_top, sensor_left

    def _augment_target(self, target: torch.Tensor, index: int) -> torch.Tensor:
        if not self.training:
            return target
        rng = np.random.default_rng(_derived_seed(self.streams.augmentation, "scene", self.epoch, index))
        config = self.augmentation_config
        if not config.get("enabled", True):
            return target
        if config.get("horizontal_flip", True) and rng.random() < float(config.get("horizontal_flip_probability", 0.5)):
            target = target.flip(-1)
        if config.get("vertical_flip", True) and rng.random() < float(config.get("vertical_flip_probability", 0.5)):
            target = target.flip(-2)
        if config.get("transpose", False) and rng.random() < float(config.get("transpose_probability", 0.5)):
            target = target.transpose(-2, -1)
        if config.get("global_intensity_scale", True):
            lower, upper = config.get("intensity_scale_range", [0.9, 1.1])
            target = target * float(rng.uniform(float(lower), float(upper)))
        if config.get("spectral_perturbation", False):
            raise ValueError("禁止独立逐波段光谱扰动；请使用 smooth_illumination_augmentation")
        if config.get("smooth_illumination_augmentation", False):
            lower, upper = config.get("smooth_illumination_range", [0.95, 1.05])
            control = rng.uniform(float(lower), float(upper), size=8)
            wavelengths = np.linspace(0.0, 1.0, target.shape[0])
            control_axis = np.linspace(0.0, 1.0, len(control))
            curve = np.interp(wavelengths, control_axis, control).astype(np.float32)
            curve /= max(float(curve.mean()), 1e-6)
            target = target * torch.from_numpy(curve).to(target.dtype)[:, None, None]
        return target.contiguous()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | SystemMetadata | int | None | str]:
        scene_index, top, left, sensor_top, sensor_left = self._position(index)
        source = np.load(self.scene_paths[scene_index], mmap_mode="r")
        patch = np.asarray(
            source[top:top + self.patch_size, left:left + self.patch_size],
            dtype=np.float32,
        ).transpose(2, 0, 1).copy()
        target = self._augment_target(torch.from_numpy(patch / self.protocol.x_reference), index)
        response_np = np.asarray(
            self.calibration_release.response[:, sensor_top:sensor_top + self.patch_size, sensor_left:sensor_left + self.patch_size],
            dtype=np.float32,
        ).copy()
        uncertainty_np = np.asarray(
            self.calibration_release.uncertainty[:, sensor_top:sensor_top + self.patch_size, sensor_left:sensor_left + self.patch_size],
            dtype=np.float32,
        ).copy()
        calibrated = torch.from_numpy(response_np)
        uncertainty = torch.from_numpy(uncertainty_np)
        origin = torch.tensor([[sensor_top % 4, sensor_left % 4]], dtype=torch.long)
        filter_map = make_filter_index_map(1, self.patch_size, self.patch_size, origin)[0]
        metadata = SystemMetadata.from_config(
            self.protocol,
            "frozen_calibration_release",
            uncertainty[None],
            filter_index_map=filter_map[None],
            phase_origin_rc=origin,
            uncertainty_source="frozen_calibration_release",
            release_hash=self.release_hash,
        )
        clean_measurement = forward_operator(target[None], calibrated[None], metadata)[0]
        if self.fixed_noise_levels is not None:
            n_reference = self.fixed_noise_levels[index]
        else:
            n_reference = self.protocol.noise_levels[(self.epoch * self.sample_count + index) % len(self.protocol.noise_levels)] if self.training else None
        noise_seed = (
            int(self.fixed_noise_seeds[index])
            if self.fixed_noise_seeds is not None
            else _derived_seed(self.streams.measurement_noise, "measurement", self.epoch, index)
        )
        generator = torch.Generator().manual_seed(noise_seed)
        measurement = add_measurement_noise(clean_measurement, n_reference, generator, self.protocol.read_noise_electrons)
        return {
            "target": target,
            "measurement": measurement,
            "calibrated_response": calibrated,
            "metadata": metadata,
            "phase": int((sensor_top % 4) * 4 + sensor_left % 4),
            "n_reference": n_reference,
            "scene_index": scene_index,
            "sample_index": index,
            "response_mode": "frozen_calibration_release",
            "scene_top": top,
            "scene_left": left,
            "sensor_top": sensor_top,
            "sensor_left": sensor_left,
        }


def collate_k16(samples: list[dict]) -> dict:
    """合并同一协议的样本，并保留每个样本的相位图与不确定度来源。"""
    first: SystemMetadata = samples[0]["metadata"]
    if any(sample["metadata"].protocol_hash != first.protocol_hash for sample in samples):
        raise RuntimeError("同一 batch 中出现不同 protocol_hash")
    if any(sample["metadata"].release_hash != first.release_hash for sample in samples):
        raise RuntimeError("同一 batch 中出现不同 release_hash")
    uncertainty_maps = [sample["metadata"].calibration_uncertainty_map for sample in samples]
    if any(item is None for item in uncertainty_maps):
        uncertainty = None
        uncertainty_source = "none"
    else:
        uncertainty = torch.cat(uncertainty_maps, dim=0)
        sources = {sample["metadata"].uncertainty_source for sample in samples}
        uncertainty_source = sources.pop() if len(sources) == 1 else "mixed_declared_sources"
    metadata = SystemMetadata(
        wavelengths_nm=first.wavelengths_nm,
        filter_period=4,
        filter_side_pixels=1,
        detector_period=4,
        filter_index_map=torch.cat([sample["metadata"].filter_index_map for sample in samples], dim=0),
        phase_origin_rc=torch.cat([sample["metadata"].phase_origin_rc for sample in samples], dim=0),
        calibration_uncertainty_map=uncertainty,
        uncertainty_source=uncertainty_source,
        response_units=first.response_units,
        response_bounds=first.response_bounds,
        response_source=first.response_source,
        response_reference=first.response_reference,
        x_reference=first.x_reference,
        y_reference=first.y_reference,
        protocol_hash=first.protocol_hash,
        release_hash=first.release_hash,
    )
    result = {
        "metadata": metadata,
        "phase": [sample["phase"] for sample in samples],
        "n_reference": [sample["n_reference"] for sample in samples],
        "scene_index": [sample["scene_index"] for sample in samples],
        "sample_index": [sample["sample_index"] for sample in samples],
        "response_mode": [sample["response_mode"] for sample in samples],
        "scene_top": [sample["scene_top"] for sample in samples],
        "scene_left": [sample["scene_left"] for sample in samples],
        "sensor_top": [sample["sensor_top"] for sample in samples],
        "sensor_left": [sample["sensor_left"] for sample in samples],
    }
    for key in ("target", "measurement", "calibrated_response"):
        result[key] = torch.stack([sample[key] for sample in samples])
    return result


def collate_k16_evaluation(samples: list[dict]) -> dict:
    return collate_k16(samples)


# =============================================================================
# 5. 把一个 batch 连同物理元数据移动到 CPU 或 GPU
# =============================================================================


def move_metadata(metadata: SystemMetadata, device: torch.device) -> SystemMetadata:
    """相位图和标定不确定度必须与 measurement 位于同一设备。"""
    uncertainty = metadata.calibration_uncertainty_map
    return SystemMetadata(
        wavelengths_nm=metadata.wavelengths_nm,
        filter_period=metadata.filter_period,
        filter_side_pixels=metadata.filter_side_pixels,
        detector_period=metadata.detector_period,
        filter_index_map=metadata.filter_index_map.to(device),
        phase_origin_rc=metadata.phase_origin_rc.to(device),
        calibration_uncertainty_map=None if uncertainty is None else uncertainty.to(device),
        uncertainty_source=metadata.uncertainty_source,
        response_units=metadata.response_units,
        response_bounds=metadata.response_bounds,
        response_source=metadata.response_source,
        response_reference=metadata.response_reference,
        x_reference=metadata.x_reference,
        y_reference=metadata.y_reference,
        protocol_hash=metadata.protocol_hash,
        release_hash=metadata.release_hash,
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    """移动三个主张量，保留坐标、种子和文本记录。"""
    moved = dict(batch)
    for name in ("target", "measurement", "calibrated_response"):
        moved[name] = batch[name].to(device, non_blocking=True)
    moved["metadata"] = move_metadata(batch["metadata"], device)
    return moved


# =============================================================================
# 6. 实验随机状态：模型、采样、增强和测量噪声相互独立
# =============================================================================


def set_experiment_random_state(experiment_seed: int) -> ExperimentSeedStreams:
    """设置模型初始化种子，并返回空间、增强和噪声的独立随机流。"""
    streams = ExperimentSeedStreams.from_experiment_seed(experiment_seed)
    model_seed = streams.model_initialization
    random.seed(model_seed)
    np.random.seed(model_seed % (2**32))
    torch.manual_seed(model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return streams


def capture_rng_state(loader_generator: torch.Generator | None = None) -> dict[str, Any]:
    """保存 Python、NumPy、Torch 和 DataLoader 的随机状态。"""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "dataloader_generator": loader_generator.get_state() if loader_generator is not None else None,
    }


def restore_rng_state(state: dict[str, Any], loader_generator: torch.Generator | None = None) -> None:
    """严格恢复断点中的随机状态，保证下一批数据与不中断训练一致。"""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if loader_generator is not None and state.get("dataloader_generator") is not None:
        loader_generator.set_state(state["dataloader_generator"])
