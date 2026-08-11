"""检查 V6 仿真标定；Git 克隆后缺少大数组时按冻结参数原生重建。

直接运行即可。已有文件先做 SHA-256 校验，任何不一致都会停止，绝不覆盖。
重建只读取 V6 自带的小型 K16 光谱响应输入，不依赖 decoder_v5。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "03_资源" / "标定" / "生成输入"
OUTPUT = ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1"
MANIFEST_PATH = OUTPUT / "calibration_manifest.json"
HEIGHT = WIDTH = 256
BANDS = 121
SEED = 20260804
GENERATION_NUMPY_VERSION = "2.2.6"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def smooth_field(rng: np.random.Generator) -> np.ndarray:
    coarse = rng.normal(size=(9, 9)).astype(np.float32)
    source_axis = np.linspace(0.0, 1.0, 9)
    rows = np.linspace(0.0, 1.0, HEIGHT)
    columns = np.linspace(0.0, 1.0, WIDTH)
    vertical = np.stack(
        [np.interp(rows, source_axis, coarse[:, column]) for column in range(9)],
        axis=1,
    )
    field = np.stack(
        [np.interp(columns, source_axis, vertical[row]) for row in range(HEIGHT)],
        axis=0,
    ).astype(np.float32)
    return (field - field.mean()) / max(float(field.std()), 1e-6)


def load_layout_response() -> tuple[np.ndarray, np.ndarray]:
    required = (
        SOURCE / "response_matrices.npz",
        SOURCE / "selection_reconstruction_aware_exchange_K16.csv",
        SOURCE / "K16_4x4_1px_layout.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少 V6 冻结标定生成输入：{missing}")

    archive = np.load(required[0], allow_pickle=False)
    with required[1].open("r", encoding="utf-8-sig", newline="") as handle:
        selected = [int(row["case_id"]) for row in csv.DictReader(handle)]
    wavelengths = np.arange(400.0, 1000.1, 5.0)
    responses = []
    for case_id in selected:
        matches = np.flatnonzero(archive["case_ids"].astype(int) == case_id)
        if len(matches) != 1:
            raise RuntimeError(f"case_id={case_id} 在响应库中不是唯一项")
        responses.append(
            np.interp(
                wavelengths,
                archive["wavelengths_nm"],
                archive["phi"][int(matches[0])],
            )
        )
    layout = json.loads(required[2].read_text(encoding="utf-8"))
    arranged = np.asarray(responses, dtype=np.float32)[
        np.asarray(layout["selection_indices"], dtype=np.int64)
    ]
    if arranged.shape != (4, 4, BANDS):
        raise RuntimeError(f"K16 布局响应尺寸错误：{arranged.shape}")
    return wavelengths, arranged


def generate_arrays() -> dict[str, np.ndarray]:
    _wavelengths, layout_response = load_layout_response()
    rng = np.random.default_rng(SEED)
    phase_std, smooth_std, pixel_std = 0.02, 0.005, 0.001
    phase_gain = rng.normal(0.0, phase_std, size=(4, 4)).astype(np.float32)
    rows = np.arange(HEIGHT)[:, None] % 4
    columns = np.arange(WIDTH)[None, :] % 4
    nominal = layout_response[rows, columns].transpose(2, 0, 1)
    gain = (
        phase_gain[rows, columns]
        + smooth_field(rng) * smooth_std
        + rng.normal(0.0, pixel_std, size=(HEIGHT, WIDTH)).astype(np.float32)
    )
    response = np.clip(nominal * (1.0 + gain[None]), 0.0, 1.0).astype(np.float32)
    uncertainty_scale = float(np.sqrt(phase_std**2 + smooth_std**2 + pixel_std**2))
    uncertainty = (np.abs(response) * uncertainty_scale).astype(np.float32)
    bad = rng.random((HEIGHT, WIDTH)) < 0.001
    valid = ~bad
    response[:, bad] = 0.0
    uncertainty[:, bad] = 0.0
    return {
        "phi_calibrated.npy": response,
        "calibration_uncertainty.npy": uncertainty,
        "valid_pixel_mask.npy": valid.astype(bool),
        "bad_pixel_mask.npy": bad.astype(bool),
    }


def save_missing_array(path: Path, value: np.ndarray, expected_hash: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(temporary, value, allow_pickle=False)
    observed = sha256(temporary)
    if observed != expected_hash:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"重建数组哈希不符，禁止发布：{path.name}，"
            f"expected={expected_hash}, observed={observed}"
        )
    os.replace(temporary, path)


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"缺少冻结 manifest：{MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("seed") != SEED or manifest.get("calibration_kind") != "simulation":
        raise RuntimeError("冻结 manifest 的 seed 或科研身份与 V6 合同不一致")

    expected_files = manifest["files"]
    missing_arrays = []
    for name, expected in expected_files.items():
        path = OUTPUT / name
        if path.is_file():
            observed = sha256(path)
            if observed != expected:
                raise RuntimeError(
                    f"已有标定文件哈希不符，禁止覆盖：{path}，"
                    f"expected={expected}, observed={observed}"
                )
        elif name.endswith(".npy"):
            missing_arrays.append(name)
        else:
            raise FileNotFoundError(f"缺少不能自动重建的冻结文件：{path}")

    if missing_arrays:
        if np.__version__ != GENERATION_NUMPY_VERSION:
            raise RuntimeError(
                "为了逐字节复现冻结 Phi，重建时 NumPy 必须为 "
                f"{GENERATION_NUMPY_VERSION}，当前为 {np.__version__}。"
                "请按 requirements.txt 建立环境后重试；已有标定的正常读取不受影响。"
            )
        arrays = generate_arrays()
        for name in missing_arrays:
            save_missing_array(OUTPUT / name, arrays[name], expected_files[name])
            print(f"已按冻结参数重建：{name}")

    # 重建后再做一次完整检查。
    for name, expected in expected_files.items():
        observed = sha256(OUTPUT / name)
        if observed != expected:
            raise RuntimeError(f"最终标定哈希检查失败：{name}")
    print("V6 仿真标定完整，全部 SHA-256 与冻结 manifest 一致。")
    print("科研身份：simulation；formal_training_allowed=false。")


if __name__ == "__main__":
    main()
