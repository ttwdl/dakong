"""加载当前版本的 512x512 标定 release。

检查文件存在、尺寸、dtype、掩膜和响应范围。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

@dataclass(frozen=True)
class CalibrationRelease:
    """一块固定芯片的完整标定数据。

    ``response`` 与 ``uncertainty`` 均为 ``[121,512,512]``，两个像素掩膜为
    ``[512,512]``。对象只负责把已标定数组交给数据集，不参与梯度更新。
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


def load_calibration_release(directory: str | Path) -> CalibrationRelease:
    """加载并检查一块 512x512、121 波段的只读固定标定矩阵。

    输入是包含 manifest 和四个 NPY 的目录；输出为 ``CalibrationRelease``。
    此处检查形状、dtype、掩膜互补和响应范围，修改检查或文件会直接改变训练、
    验证和推理共同使用的物理输入。
    """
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

    release_id = str(manifest.get("release_id", root.name))
    return CalibrationRelease(response, uncertainty, valid, bad, manifest, release_id)
