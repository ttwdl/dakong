"""只读加载固定 512x512 标定 release。

先验证 shape、dtype、掩膜、范围和 payload 哈希，再用 mmap 返回响应与不确定度。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .protocol import sha256_file


@dataclass(frozen=True)
class CalibrationRelease:
    response: np.ndarray
    uncertainty: np.ndarray
    valid_pixel_mask: np.ndarray
    bad_pixel_mask: np.ndarray
    manifest: dict
    release_hash: str


def _load_array(path: Path, expected_shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"固定标定发布物缺少文件：{path}")
    array = np.load(path, mmap_mode="r")
    if array.shape != expected_shape:
        raise ValueError(f"{path.name} 形状应为 {expected_shape}，实际为 {array.shape}")
    if array.dtype != dtype:
        raise ValueError(f"{path.name} 类型应为 {dtype}，实际为 {array.dtype}")
    return array


def load_calibration_release(directory: str | Path) -> CalibrationRelease:
    """加载一块 512x512、121 波段的只读固定标定矩阵。"""
    root = Path(directory).resolve()
    manifest_path = root / "calibration_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少标定清单：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {"bands": 121, "height": 512, "width": 512}
    observed = {name: int(manifest.get(name, -1)) for name in expected}
    if observed != expected:
        raise ValueError(f"标定清单尺寸不正确：expected={expected}, observed={observed}")

    response = _load_array(root / "phi_calibrated.npy", (121, 512, 512), np.dtype("float32"))
    uncertainty = _load_array(root / "calibration_uncertainty.npy", (121, 512, 512), np.dtype("float32"))
    valid = _load_array(root / "valid_pixel_mask.npy", (512, 512), np.dtype("bool"))
    bad = _load_array(root / "bad_pixel_mask.npy", (512, 512), np.dtype("bool"))
    if np.any(valid == bad):
        raise ValueError("valid_pixel_mask 与 bad_pixel_mask 必须严格互补")
    lower, upper = manifest.get("response_bounds", [0.0, 1.0])
    if float(response.min()) < float(lower) or float(response.max()) > float(upper):
        raise ValueError("phi_calibrated 超出清单声明的响应范围")

    file_hashes = manifest.get("files", {})
    for name in (
        "phi_calibrated.npy",
        "calibration_uncertainty.npy",
        "valid_pixel_mask.npy",
        "bad_pixel_mask.npy",
        "chip_geometry.json",
    ):
        observed_hash = sha256_file(root / name)
        if file_hashes.get(name) != observed_hash:
            raise ValueError(f"标定文件哈希不匹配：{name}")
    return CalibrationRelease(response, uncertainty, valid, bad, manifest, sha256_file(manifest_path))
