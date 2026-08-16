"""从 ICVL 场景和唯一的256标定 release 生成可复现 batch。

顺序：场景划分 -> 动态抽场景坐标 -> 只增强场景 -> 读取完整固定响应 -> 前向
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
from torch.nn import functional as torch_functional
from torch.utils.data import Dataset

from .calibration import CalibrationRelease
from .models.common_blocks import (
    ImagingConfig,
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
    """把实验种子拆成不会互相改变序列的独立随机流。"""
    experiment: int
    model_initialization: int
    spatial_sampling: int
    augmentation: int
    spatial_scale: int
    intensity_scale: int
    measurement_noise: int

    @classmethod
    def from_experiment_seed(cls, seed: int) -> "ExperimentSeedStreams":
        return cls(
            experiment=int(seed),
            model_initialization=_derived_seed(seed, "model_initialization"),
            spatial_sampling=_derived_seed(seed, "spatial_sampling"),
            augmentation=_derived_seed(seed, "augmentation"),
            spatial_scale=_derived_seed(seed, "spatial_scale"),
            intensity_scale=_derived_seed(seed, "intensity_scale"),
            measurement_noise=_derived_seed(seed, "measurement_noise"),
        )


def split_cache_scenes(
    cache_directory: str | Path,
    include_test: bool = False,
):
    """返回训练、损失参考、验证和可选测试场景。"""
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
    return sgd, loss_reference, valid, [paths[i] for i in order[valid_start + VALID_SCENE_COUNT:]]


class K16PatchDataset(Dataset):
    """从真实 ICVL 场景和固定芯片位置按需生成训练或评估 patch。

    每个样本输出 target ``[121,P,P]``、measurement ``[1,P,P]``、响应
    ``[121,P,P]`` 及物理元数据。场景可增强，固定响应绝不随场景翻转；改动采样
    或增强会改变训练数据序列，固定位置模式则用于可重复验证和测试。
    """
    def __init__(
        self,
        scene_paths: list[Path],
        imaging_config: ImagingConfig,
        calibration_release: CalibrationRelease,
        sample_count: int,
        patch_size: int,
        seed: int,
        training: bool = True,
        fixed_positions: list[tuple[int, int, int]] | None = None,
        fixed_noise_levels: list[int | None] | None = None,
        fixed_noise_seeds: list[int] | None = None,
        augmentation_config: dict | None = None,
        sampling_profile: str = "v9_balanced_scene_dynamic",
    ):
        if not scene_paths:
            raise ValueError("scene_paths 不能为空")
        self.scene_paths = list(scene_paths)
        self.imaging_config = imaging_config
        self.sample_count = int(sample_count)
        self.patch_size = int(patch_size)
        self.seed = int(seed)
        self.streams = ExperimentSeedStreams.from_experiment_seed(seed)
        self.training = bool(training)
        self.fixed_positions = fixed_positions
        self.fixed_noise_levels = fixed_noise_levels
        self.fixed_noise_seeds = fixed_noise_seeds
        self.calibration_release = calibration_release
        self.sampling_profile = str(sampling_profile)
        if self.sampling_profile not in {
            "v9_balanced_scene_dynamic", "v9_fixed_scene_positions"
        }:
            raise ValueError("V9 sampling_profile身份错误")
        self.augmentation_config = dict(augmentation_config or {})
        if self.patch_size != 256:
            raise ValueError("V9数据集只允许patch_size=256")
        if self.calibration_release.response.shape != (121, 256, 256):
            raise ValueError("V9必须完整读取[121,256,256]单块标定")
        if fixed_positions is not None and len(fixed_positions) != sample_count:
            raise ValueError("fixed_positions 长度必须等于 sample_count")
        if fixed_noise_levels is not None and len(fixed_noise_levels) != sample_count:
            raise ValueError("固定噪声列表长度必须等于 sample_count")
        if fixed_noise_seeds is not None and len(fixed_noise_seeds) != sample_count:
            raise ValueError("固定噪声种子列表长度必须等于 sample_count")
        self._validate_spatial_scale_settings()
        self.epoch = 0

    def _validate_spatial_scale_settings(self) -> None:
        """检查场景缩放设置；固定验证集关闭增强后不会触发额外读取。"""

        config = self.augmentation_config
        if not self.training or not config.get("enabled", True):
            return
        probability = float(config.get("random_spatial_scale_probability", 0.5))
        if not 0.0 <= probability <= 1.0:
            raise ValueError("random_spatial_scale_probability 必须在 0 到 1 之间")
        lower, upper = (
            float(value)
            for value in config.get("spatial_scale_range", [0.9, 1.1])
        )
        if not 0 < lower <= upper:
            raise ValueError("spatial_scale_range 必须是正数且从小到大排列")
        if not config.get("random_spatial_scale", False):
            return

        # z 越小，所需的原始场景区域越大。这里在训练开始前一次性检查，
        # 避免运行到某个随机 batch 才发现源场景尺寸不足。
        maximum_source_size = max(1, int(round(self.patch_size / lower)))
        for scene_path in self.scene_paths:
            shape = np.load(scene_path, mmap_mode="r").shape
            if len(shape) != 3 or shape[2] != 121:
                raise ValueError(f"场景必须为 [H,W,121]：{scene_path}，实际为 {shape}")
            if min(shape[0], shape[1]) < maximum_source_size:
                raise ValueError(
                    "场景尺寸不足以执行空间缩放："
                    f"{scene_path} 的尺寸为 {shape[:2]}，至少需要 "
                    f"{maximum_source_size}x{maximum_source_size}。请修改 00_实验设置.py "
                    "中的 spatial_scale_range 或关闭 random_spatial_scale。"
                )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.sample_count

    def _spatial_scale(self, index: int) -> float:
        """返回当前样本的场景缩放倍率；独立随机流不会改变现有翻转序列。"""

        config = self.augmentation_config
        if (
            not self.training
            or not config.get("enabled", True)
            or not config.get("random_spatial_scale", False)
        ):
            return 1.0
        rng = np.random.default_rng(
            _derived_seed(self.streams.spatial_scale, "spatial_scale", self.epoch, index)
        )
        probability = float(config.get("random_spatial_scale_probability", 0.5))
        if rng.random() >= probability:
            return 1.0
        lower, upper = (
            float(value)
            for value in config.get("spatial_scale_range", [0.9, 1.1])
        )
        return float(rng.uniform(lower, upper))

    def _position(self, index: int, source_patch_size: int) -> tuple[int, int, int]:
        if self.fixed_positions is not None:
            return tuple(int(value) for value in self.fixed_positions[index])
        rng = np.random.default_rng(
            _derived_seed(self.streams.spatial_sampling, "patch", self.epoch, index)
        )
        if self.sampling_profile == "v9_balanced_scene_dynamic":
            scene_count = len(self.scene_paths)
            base_count, remainder = divmod(self.sample_count, scene_count)
            base_total = base_count * scene_count
            if index < base_total:
                # 先让每张图各取第1块，再各取第2块；一个 batch 尽量来自不同图。
                scene_index = index % scene_count
            else:
                extra_index = index - base_total
                extra_start = (self.epoch * remainder) % scene_count
                scene_index = (extra_start + extra_index) % scene_count
        else:
            scene_index = int(rng.integers(len(self.scene_paths)))
        cube = np.load(self.scene_paths[scene_index], mmap_mode="r")
        top = int(rng.integers(0, cube.shape[0] - source_patch_size + 1))
        left = int(rng.integers(0, cube.shape[1] - source_patch_size + 1))
        return scene_index, top, left

    def _training_noise_level(self, index: int) -> int | None:
        """均衡采样时让每张图的12个基础块按4/4/4分配三档噪声。"""

        levels = self.imaging_config.noise_levels
        if not levels:
            return None
        if self.sampling_profile != "v9_balanced_scene_dynamic" or len(levels) != 3:
            return levels[(self.epoch * self.sample_count + index) % len(levels)]

        scene_count = len(self.scene_paths)
        base_count, _ = divmod(self.sample_count, scene_count)
        base_total = base_count * scene_count
        if index < base_total:
            slot = index // scene_count
            scene_index = index % scene_count
            level_index = (slot + scene_index + self.epoch) % 3
        else:
            level_index = (index - base_total + self.epoch) % 3
        return levels[level_index]

    def _resize_scene_patch(self, target: torch.Tensor) -> torch.Tensor:
        """只在空间轴插值 ``[121,Q,Q]``，输出固定 ``[121,P,P]``。"""

        if target.shape[-2:] == (self.patch_size, self.patch_size):
            return target
        shrinking = target.shape[-2] > self.patch_size or target.shape[-1] > self.patch_size
        return torch_functional.interpolate(
            target[None],
            size=(self.patch_size, self.patch_size),
            mode="bilinear",
            align_corners=False,
            antialias=shrinking,
        )[0]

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
            intensity_rng = np.random.default_rng(
                _derived_seed(self.streams.intensity_scale, "intensity", self.epoch, index)
            )
            target = target * float(intensity_rng.uniform(float(lower), float(upper)))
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

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | SystemMetadata | float | int | None | str]:
        spatial_scale = self._spatial_scale(index)
        source_patch_size = max(1, int(round(self.patch_size / spatial_scale)))
        scene_index, top, left = self._position(index, source_patch_size)
        source = np.load(self.scene_paths[scene_index], mmap_mode="r")
        patch = np.asarray(
            source[top:top + source_patch_size, left:left + source_patch_size],
            dtype=np.float32,
        ).transpose(2, 0, 1).copy()
        if patch.shape != (121, source_patch_size, source_patch_size):
            raise ValueError(
                "场景裁块越界："
                f"{self.scene_paths[scene_index]} 从 ({top},{left}) 裁 {source_patch_size}x{source_patch_size}，"
                f"实际得到 {patch.shape}。请检查固定场景坐标或 spatial_scale_range。"
            )
        target = torch.from_numpy(patch / self.imaging_config.x_reference)
        target = self._resize_scene_patch(target)
        target = self._augment_target(target, index)
        response_np = np.asarray(self.calibration_release.response, dtype=np.float32).copy()
        uncertainty_np = np.asarray(self.calibration_release.uncertainty, dtype=np.float32).copy()
        calibrated = torch.from_numpy(response_np)
        uncertainty = torch.from_numpy(uncertainty_np)
        origin = torch.zeros((1, 2), dtype=torch.long)
        filter_map = make_filter_index_map(1, self.patch_size, self.patch_size, origin)[0]
        metadata = SystemMetadata.from_config(
            self.imaging_config,
            "fixed_calibration_release",
            uncertainty[None],
            filter_index_map=filter_map[None],
            phase_origin_rc=origin,
            uncertainty_source="fixed_calibration_release",
        )
        clean_measurement = forward_operator(target[None], calibrated[None], metadata)[0]
        if self.fixed_noise_levels is not None:
            n_reference = self.fixed_noise_levels[index]
        else:
            n_reference = self._training_noise_level(index) if self.training else None
        noise_seed = (
            int(self.fixed_noise_seeds[index])
            if self.fixed_noise_seeds is not None
            else _derived_seed(self.streams.measurement_noise, "measurement", self.epoch, index)
        )
        generator = torch.Generator().manual_seed(noise_seed)
        measurement = add_measurement_noise(clean_measurement, n_reference, generator, self.imaging_config.read_noise_electrons)
        return {
            "target": target,
            "measurement": measurement,
            "calibrated_response": calibrated,
            "metadata": metadata,
            "phase": 0,
            "n_reference": n_reference,
            "scene_index": scene_index,
            "sample_index": index,
            "response_mode": "fixed_calibration_release",
            "scene_top": top,
            "scene_left": left,
            "spatial_scale": spatial_scale,
            "source_patch_size": source_patch_size,
            "sampling_profile": self.sampling_profile,
        }


def collate_k16(samples: list[dict]) -> dict:
    """合并样本，并保留每个样本的相位图与不确定度来源。"""
    first: SystemMetadata = samples[0]["metadata"]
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
        "spatial_scale": [sample["spatial_scale"] for sample in samples],
        "source_patch_size": [sample["source_patch_size"] for sample in samples],
    }
    for key in ("target", "measurement", "calibrated_response"):
        result[key] = torch.stack([sample[key] for sample in samples])
    return result


def collate_k16_evaluation(samples: list[dict]) -> dict:
    """合并评估样本；当前与训练合并规则相同，保留独立名称以表达用途。"""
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
    """兼容恢复断点中的随机状态，保证下一批数据尽量与不中断训练一致。

    不同 PyTorch 版本或不同 ``torch.load`` 路径可能把随机状态表现为普通
    Tensor、列表或 numpy 数组；Torch 的恢复接口最终只接受连续的 uint8
    ``ByteTensor``，所以这里统一转换后再恢复。该转换只影响随机状态，不影响
    模型参数、优化器或学习率调度器。
    """

    def as_byte_tensor(value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().to(dtype=torch.uint8, device="cpu").contiguous()
        return torch.as_tensor(value, dtype=torch.uint8, device="cpu").contiguous()

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(as_byte_tensor(state["torch_cpu"]))
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all([as_byte_tensor(item) for item in state["torch_cuda"]])
    if loader_generator is not None and state.get("dataloader_generator") is not None:
        loader_generator.set_state(as_byte_tensor(state["dataloader_generator"]))

