"""加载V9独立保存的原生256单块标定 release。

检查文件存在、尺寸、dtype、掩膜和响应范围。
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

@dataclass(frozen=True)
class CalibrationRelease:
    """一块固定芯片的完整标定数据。

    ``response`` 与 ``uncertainty`` 均为 ``[121,H,W]``。数组使用只读 memmap，
    每个样本完整使用同一份 ``[121,256,256]`` 响应。
    """
    response: np.ndarray
    uncertainty: np.ndarray
    valid_pixel_mask: np.ndarray
    bad_pixel_mask: np.ndarray
    manifest: dict
    release_id: str


def _load_array(path: Path, expected_shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"固定标定发布物缺少文件：{path}")
    array = np.load(path, mmap_mode="r")
    if array.shape != expected_shape:
        raise ValueError(f"{path.name} 形状应为 {expected_shape}，实际为 {array.shape}")
    if array.dtype != dtype:
        raise ValueError(f"{path.name} 类型应为 {dtype}，实际为 {array.dtype}")
    return array


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_calibration_release(directory: str | Path) -> CalibrationRelease:
    """加载并检查一块121波段的只读完整画幅标定矩阵。

    输入是包含 manifest 和四个 NPY 的目录；输出为 ``CalibrationRelease``。
    此处检查形状、dtype、掩膜互补和响应范围，修改检查或文件会直接改变训练、
    验证和推理共同使用的物理输入。
    """
    root = Path(directory).resolve()
    manifest_path = root / "calibration_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少标定清单：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {"bands": 121, "height": 256, "width": 256}
    observed = {name: int(manifest.get(name, -1)) for name in expected}
    if observed != expected:
        raise ValueError(f"标定清单尺寸不正确：expected={expected}, observed={observed}")

    response = _load_array(root / "phi_calibrated.npy", (121, 256, 256), np.dtype("float32"))
    uncertainty = _load_array(root / "calibration_uncertainty.npy", (121, 256, 256), np.dtype("float32"))
    valid = _load_array(root / "valid_pixel_mask.npy", (256, 256), np.dtype("bool"))
    bad = _load_array(root / "bad_pixel_mask.npy", (256, 256), np.dtype("bool"))
    if np.any(valid == bad):
        raise ValueError("valid_pixel_mask 与 bad_pixel_mask 必须严格互补")
    lower, upper = manifest.get("response_bounds", [0.0, 1.0])
    if float(response.min()) < float(lower) or float(response.max()) > float(upper):
        raise ValueError("phi_calibrated 超出清单声明的响应范围")
    if manifest.get("calibration_kind") != "simulation":
        raise ValueError("V9当前发布必须明确标记calibration_kind=simulation")
    if manifest.get("formal_training_allowed") is not False:
        raise ValueError("V9仿真标定必须标记formal_training_allowed=false")
    for name, expected_hash in manifest.get("files", {}).items():
        path = root / name
        if _sha256(path) != expected_hash:
            raise ValueError(f"标定发布哈希不匹配：{name}")

    release_id = str(manifest.get("release_id", root.name))
    return CalibrationRelease(response, uncertainty, valid, bad, manifest, release_id)

