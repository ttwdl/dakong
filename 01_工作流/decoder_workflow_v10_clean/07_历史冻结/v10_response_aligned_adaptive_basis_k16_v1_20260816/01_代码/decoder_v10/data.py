"""V10 独立 ICVL 数据流：只增强场景，固定传感器 Phi 不跟随增强。"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .calibration import CalibrationRelease
from .contracts import SEED, SPLIT_SEED, WAVELENGTHS, X_REFERENCE
from .physics import SystemMetadata, forward_operator


def _seed(base: int, stream: str, epoch: int, index: int) -> int:
    payload = f"{base}|{stream}|{epoch}|{index}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") % (2**63 - 1)


def split_scenes(cache_directory, include_test: bool = True):
    cache = Path(cache_directory)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest.get("expected_scene_count") != 202:
        raise RuntimeError("ICVL 缓存必须是完整的 202 场景、121 波段缓存")
    paths = [cache / item["cache_file"] for _, item in sorted(manifest["scenes"].items())]
    if len(paths) != 202 or not all(path.is_file() for path in paths):
        raise RuntimeError("ICVL manifest 与实际缓存文件不一致")
    order = np.random.default_rng(SPLIT_SEED).permutation(202)
    train = [paths[index] for index in order[:162]]
    validation = [paths[index] for index in order[162:182]]
    test = [paths[index] for index in order[182:202]]
    return (train, validation, test) if include_test else (train, validation)


def _filter_map(batch: int, height: int, width: int, origin: torch.Tensor) -> torch.Tensor:
    rows = torch.arange(height)[None, :, None]
    columns = torch.arange(width)[None, None, :]
    return ((rows + origin[:, 0, None, None]) % 4) * 4 + ((columns + origin[:, 1, None, None]) % 4)


def make_release_metadata(release: CalibrationRelease, batch: int) -> SystemMetadata:
    origin_values = release.geometry.get("phase_origin_rc", [0, 0])
    origin = torch.tensor(origin_values, dtype=torch.long).repeat(batch, 1)
    uncertainty = torch.from_numpy(np.asarray(release.uncertainty, dtype=np.float32).copy())
    uncertainty = uncertainty.unsqueeze(0).expand(batch, -1, -1, -1).clone()
    return SystemMetadata(
        wavelengths_nm=tuple(400.0 + 5.0 * index for index in range(WAVELENGTHS)),
        filter_index_map=_filter_map(batch, 256, 256, origin),
        phase_origin_rc=origin,
        calibration_uncertainty_map=uncertainty,
        uncertainty_source="fixed_calibration_release_metadata_only",
        response_source=release.manifest["release_id"],
    )


class ICVLPatchDataset(Dataset):
    """按需读取 256x256 patch，并由 raw Phi 现场生成 measurement。"""
    def __init__(self, scene_paths, calibration_release: CalibrationRelease, sample_count: int,
                 training: bool, seed: int = SEED, fixed_center: bool = False):
        self.scene_paths = [Path(path) for path in scene_paths]
        self.release = calibration_release
        self.sample_count = int(sample_count)
        self.training = bool(training)
        self.seed = int(seed)
        self.fixed_center = bool(fixed_center)
        self.epoch = 0
        if not self.scene_paths:
            raise ValueError("scene_paths 不能为空")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.sample_count

    def _sample(self, index: int) -> tuple[int, int, int, float]:
        scene_index = index % len(self.scene_paths)
        shape = np.load(self.scene_paths[scene_index], mmap_mode="r").shape
        if self.fixed_center:
            return scene_index, (shape[0] - 256) // 2, (shape[1] - 256) // 2, 1.0
        rng = np.random.default_rng(_seed(self.seed, "position", self.epoch, index))
        spatial_scale = float(rng.uniform(0.9, 1.1))
        source_size = int(round(256 / spatial_scale))
        top = int(rng.integers(0, shape[0] - source_size + 1))
        left = int(rng.integers(0, shape[1] - source_size + 1))
        return scene_index, top, left, spatial_scale

    def __getitem__(self, index: int) -> dict:
        scene_index, top, left, spatial_scale = self._sample(index)
        source_size = int(round(256 / spatial_scale))
        source = np.load(self.scene_paths[scene_index], mmap_mode="r")
        patch = np.asarray(source[top:top + source_size, left:left + source_size], dtype=np.float32)
        target = torch.from_numpy(patch.transpose(2, 0, 1).copy() / X_REFERENCE)
        if source_size != 256:
            target = F.interpolate(target[None], size=(256, 256), mode="bilinear",
                                   align_corners=False, antialias=source_size > 256)[0]
        if self.training:
            rng = np.random.default_rng(_seed(self.seed, "augmentation", self.epoch, index))
            if rng.random() < 0.5: target = target.flip(-1)
            if rng.random() < 0.5: target = target.flip(-2)
            if rng.random() < 0.5: target = target.transpose(-2, -1)
            target = target * float(rng.uniform(0.9, 1.1))
        raw_phi = torch.from_numpy(np.asarray(self.release.response, dtype=np.float32).copy())
        metadata = make_release_metadata(self.release, 1)
        measurement = forward_operator(target[None], raw_phi[None], metadata)[0]
        return {"target": target.contiguous(), "measurement": measurement,
                "calibrated_response": raw_phi, "metadata": metadata,
                "scene_path": str(self.scene_paths[scene_index]), "top": top, "left": left,
                "spatial_scale": spatial_scale}


def collate_v10(samples: list[dict]) -> dict:
    first = samples[0]["metadata"]
    uncertainty = torch.cat([item["metadata"].calibration_uncertainty_map for item in samples], dim=0)
    metadata = SystemMetadata(
        first.wavelengths_nm,
        torch.cat([item["metadata"].filter_index_map for item in samples], dim=0),
        torch.cat([item["metadata"].phase_origin_rc for item in samples], dim=0),
        uncertainty, first.uncertainty_source, first.response_source, first.response_units,
        first.response_bounds, first.filter_side_pixels, first.response_reference,
        first.x_reference, first.y_reference, first.detector_period)
    result = {"metadata": metadata}
    for key in ("target", "measurement", "calibrated_response"):
        result[key] = torch.stack([item[key] for item in samples])
    for key in ("scene_path", "top", "left", "spatial_scale"):
        result[key] = [item[key] for item in samples]
    return result


def move_batch(batch: dict, device: torch.device) -> dict:
    moved = dict(batch)
    for key in ("target", "measurement", "calibrated_response"):
        moved[key] = batch[key].to(device, non_blocking=True)
    moved["metadata"] = batch["metadata"].to(device)
    return moved
