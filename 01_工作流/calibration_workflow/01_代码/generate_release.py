"""模拟标定的九步核心流程。

用户不直接运行本文件；根目录的 ``生成模拟标定Release.py`` 负责读取中文设置。
本模块只接收已经检查的配置和输出目录，因此没有命令行参数。
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


WORKFLOW_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = WORKFLOW_ROOT / "02_标定输入"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def smooth_field(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    coarse = rng.normal(size=(9, 9)).astype(np.float32)
    row_source = np.linspace(0.0, 1.0, coarse.shape[0])
    row_target = np.linspace(0.0, 1.0, height)
    column_source = np.linspace(0.0, 1.0, coarse.shape[1])
    column_target = np.linspace(0.0, 1.0, width)
    vertical = np.stack([np.interp(row_target, row_source, coarse[:, column]) for column in range(9)], axis=1)
    field = np.stack([np.interp(column_target, column_source, vertical[row]) for row in range(height)], axis=0)
    field = (field - field.mean()) / max(float(field.std()), 1e-6)
    return field.astype(np.float32)


def load_k16_response() -> tuple[np.ndarray, np.ndarray]:
    """步骤 1：读取 16 条基础响应并插值到 400--1000 nm、5 nm 间隔。"""
    archive = np.load(INPUT_ROOT / "response_matrices.npz", allow_pickle=False)
    with (INPUT_ROOT / "selection_reconstruction_aware_exchange_K16.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        selected = [int(row["case_id"]) for row in csv.DictReader(handle)]
    wavelengths = np.arange(400.0, 1000.1, 5.0)
    rows = []
    for case_id in selected:
        source_index = int(np.flatnonzero(archive["case_ids"].astype(int) == case_id)[0])
        rows.append(np.interp(wavelengths, archive["wavelengths_nm"], archive["phi"][source_index]))
    return wavelengths, np.asarray(rows, dtype=np.float32)


def periodic_response_map(layout_responses: np.ndarray, height: int, width: int) -> np.ndarray:
    """步骤 2：按照 4x4 K16 布局扩展为 [121,H,W] 理想周期响应。"""
    rows = np.arange(height)[:, None] % 4
    columns = np.arange(width)[None, :] % 4
    return layout_responses[rows, columns].transpose(2, 0, 1).copy()


def generate_release(config: dict, output_directory: str | Path) -> Path:
    """生成一份不可覆盖的模拟标定 release，并返回输出目录。"""
    output = Path(output_directory).resolve()
    if output.exists():
        raise RuntimeError(f"标定 release 已存在，禁止覆盖：{output}")
    output.mkdir(parents=True)

    wavelengths, responses = load_k16_response()
    layout = json.loads((INPUT_ROOT / "K16_4x4_1px_layout.json").read_text(encoding="utf-8"))
    layout_responses = responses[np.asarray(layout["selection_indices"], dtype=np.int64)]
    nominal = periodic_response_map(layout_responses, config["height"], config["width"])

    # 步骤 3--5：相位共有变化、平滑空间变化和逐像素变化。
    rng = np.random.default_rng(int(config["seed"]))
    phase_gain = rng.normal(0.0, config["phase_gain_std"], size=(4, 4)).astype(np.float32)
    rows = np.arange(config["height"])[:, None] % 4
    columns = np.arange(config["width"])[None, :] % 4
    gain_map = phase_gain[rows, columns]
    smooth = smooth_field(rng, config["height"], config["width"]) * float(config["smooth_spatial_std"])
    pixel = rng.normal(0.0, config["pixel_gain_std"], size=(config["height"], config["width"])).astype(np.float32)
    response = nominal * (1.0 + gain_map[None] + smooth[None] + pixel[None])
    response = np.clip(response, *config["response_bounds"]).astype(np.float32)
    uncertainty = (
        np.abs(response)
        * np.sqrt(config["phase_gain_std"] ** 2 + config["smooth_spatial_std"] ** 2 + config["pixel_gain_std"] ** 2)
    ).astype(np.float32)

    # 步骤 6：生成固定坏点；坏点响应和不确定度都按合同置零。
    bad = rng.random((config["height"], config["width"])) < float(config["bad_pixel_fraction"])
    valid = ~bad
    response[:, bad] = 0.0
    uncertainty[:, bad] = 0.0

    # 步骤 7：先写五个 payload，最后才写 manifest。
    np.save(output / "phi_calibrated.npy", response, allow_pickle=False)
    np.save(output / "calibration_uncertainty.npy", uncertainty, allow_pickle=False)
    np.save(output / "valid_pixel_mask.npy", valid.astype(bool), allow_pickle=False)
    np.save(output / "bad_pixel_mask.npy", bad.astype(bool), allow_pickle=False)
    geometry = {
        "height": config["height"],
        "width": config["width"],
        "origin": "top_left",
        "row_direction": "down",
        "column_direction": "right",
        "filter_period": config["filter_period"],
        "phase_origin_rc": [0, 0],
    }
    (output / "chip_geometry.json").write_text(json.dumps(geometry, ensure_ascii=False, indent=2), encoding="utf-8")
    # 步骤 8：逐个记录 payload SHA-256。
    files = {
        name: sha256(output / name)
        for name in (
            "phi_calibrated.npy",
            "calibration_uncertainty.npy",
            "valid_pixel_mask.npy",
            "bad_pixel_mask.npy",
            "chip_geometry.json",
        )
    }
    # 步骤 9：manifest 最后写入；它的 SHA-256 就是 release 身份。
    manifest = {
        "schema_version": 1,
        "source": "fixed_simulated_calibration",
        "seed": config["seed"],
        "bands": config["bands"],
        "height": config["height"],
        "width": config["width"],
        "wavelength_start_nm": config["wavelength_start_nm"],
        "wavelength_step_nm": config["wavelength_step_nm"],
        "wavelength_end_nm": float(wavelengths[-1]),
        "response_units": "transmittance",
        "response_bounds": config["response_bounds"],
        "generation_parameters": config,
        "valid_pixel_count": int(valid.sum()),
        "bad_pixel_count": int(bad.sum()),
        "files": files,
    }
    (output / "calibration_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8"
    )
    print(f"固定标定 release 已生成：{output}")
    print(f"有效像素：{valid.sum()}，坏点：{bad.sum()}")
    return output
