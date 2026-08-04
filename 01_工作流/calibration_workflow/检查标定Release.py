"""只读检查固定芯片标定 release。

使用方法：
1. 直接打开本文件阅读。
2. 如果要检查其他 release，只修改 标定设置.py 中的 RELEASE_TO_CHECK。
3. 在安装了 numpy 的 Python 编辑器中点击“运行”。

本脚本不会生成、删除或覆盖任何标定文件。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


WORKFLOW_ROOT = Path(__file__).resolve().parent
from 标定设置 import OUTPUT_ROOT, RELEASE_TO_CHECK

RELEASE_DIRECTORY = (OUTPUT_ROOT / RELEASE_TO_CHECK).resolve()
V3_SETTINGS = WORKFLOW_ROOT.parent / "decoder_workflow_v3_clean" / "00_实验设置.py"


def v3_calibration_directory() -> Path:
    """按固定路径加载 V3 中文设置，不依赖中文模块导入名。"""
    specification = importlib.util.spec_from_file_location("v3_clean_user_settings", V3_SETTINGS)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"无法加载 V3 设置：{V3_SETTINGS}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module.validate_user_settings()
    return Path(module.CALIBRATION_RELEASE).resolve()


def sha256_file(path: Path) -> str:
    """分块计算文件 SHA-256，避免一次把 121x512x512 数组读入内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    """条件不成立时，用容易看懂的中文停止检查。"""
    if not condition:
        raise RuntimeError(message)


def load_array(name: str, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """以只读内存映射加载数组，并检查最基本的文件合同。"""
    path = RELEASE_DIRECTORY / name
    require(path.is_file(), f"缺少文件：{path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    require(array.shape == shape, f"{name} 形状应为 {shape}，实际为 {array.shape}")
    require(array.dtype == dtype, f"{name} 类型应为 {dtype}，实际为 {array.dtype}")
    return array


def main() -> None:
    print("[1/7] 检查六个 release 文件")
    required_names = (
        "phi_calibrated.npy",
        "calibration_uncertainty.npy",
        "valid_pixel_mask.npy",
        "bad_pixel_mask.npy",
        "chip_geometry.json",
        "calibration_manifest.json",
    )
    for name in required_names:
        require((RELEASE_DIRECTORY / name).is_file(), f"缺少文件：{name}")

    print("[2/7] 检查数组 shape、dtype 和有限数值")
    response = load_array("phi_calibrated.npy", (121, 512, 512), np.dtype("float32"))
    uncertainty = load_array("calibration_uncertainty.npy", (121, 512, 512), np.dtype("float32"))
    valid = load_array("valid_pixel_mask.npy", (512, 512), np.dtype("bool"))
    bad = load_array("bad_pixel_mask.npy", (512, 512), np.dtype("bool"))
    require(bool(np.isfinite(response).all()), "phi_calibrated.npy 含 NaN 或 Inf")
    require(bool(np.isfinite(uncertainty).all()), "calibration_uncertainty.npy 含 NaN 或 Inf")
    require(float(uncertainty.min()) >= 0.0, "标定不确定度不能为负数")

    print("[3/7] 检查 manifest、响应范围和点数")
    manifest_path = RELEASE_DIRECTORY / "calibration_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_size = {"bands": 121, "height": 512, "width": 512}
    observed_size = {key: int(manifest.get(key, -1)) for key in expected_size}
    require(observed_size == expected_size, f"manifest 尺寸错误：{observed_size}")
    lower, upper = (float(value) for value in manifest.get("response_bounds", [0.0, 1.0]))
    require(float(response.min()) >= lower, "响应小于 manifest 声明的下界")
    require(float(response.max()) <= upper, "响应大于 manifest 声明的上界")
    require(int(valid.sum()) == int(manifest.get("valid_pixel_count", -1)), "有效像素数量与 manifest 不一致")
    require(int(bad.sum()) == int(manifest.get("bad_pixel_count", -1)), "坏点数量与 manifest 不一致")

    print("[4/7] 检查有效点、坏点和坏点数值合同")
    require(bool(np.all(valid == np.logical_not(bad))), "valid_pixel_mask 与 bad_pixel_mask 必须严格互补")
    require(bool(np.all(response[:, bad] == 0.0)), "当前合同要求坏点位置的响应为零")
    require(bool(np.all(uncertainty[:, bad] == 0.0)), "当前合同要求坏点位置的不确定度为零")

    print("[5/7] 检查芯片几何")
    geometry = json.loads((RELEASE_DIRECTORY / "chip_geometry.json").read_text(encoding="utf-8"))
    expected_geometry = {
        "height": 512,
        "width": 512,
        "origin": "top_left",
        "row_direction": "down",
        "column_direction": "right",
        "filter_period": 4,
        "phase_origin_rc": [0, 0],
    }
    for key, expected in expected_geometry.items():
        require(geometry.get(key) == expected, f"chip_geometry.json 的 {key} 应为 {expected}，实际为 {geometry.get(key)}")

    print("[6/7] 检查五个 payload 的 SHA-256")
    for name, expected_hash in manifest.get("files", {}).items():
        path = RELEASE_DIRECTORY / name
        require(path.is_file(), f"manifest 引用了不存在的文件：{name}")
        observed_hash = sha256_file(path)
        require(observed_hash == expected_hash, f"{name} 哈希不匹配\n期望：{expected_hash}\n实际：{observed_hash}")

    print("[7/7] 检查 V3 Clean 是否引用同一 release")
    require(V3_SETTINGS.is_file(), f"找不到 V3 设置：{V3_SETTINGS}")
    configured = v3_calibration_directory()
    require(configured == RELEASE_DIRECTORY.resolve(), f"V3 配置指向其他 release：{configured}")

    release_hash = sha256_file(manifest_path)
    print("\n标定 release 检查通过。")
    print(f"release 目录：{RELEASE_DIRECTORY}")
    print(f"manifest SHA-256：{release_hash}")
    print(f"有效像素：{int(valid.sum())}，坏点：{int(bad.sum())}")
    print("注意：文件自洽不等于标定仪器准确，也不等于重建模型已经收敛。")


if __name__ == "__main__":
    main()
