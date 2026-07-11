# -*- coding: utf-8 -*-
"""
07_单点光谱重建.py

用选出的 25 条 Phi 曲线做单点光谱重建演示。

公式：
    y = Phi * x

其中：
    x 是真实光谱；
    Phi 是 25 个滤波器的响应矩阵；
    y 是相机得到的 25 个灰度值。

这里用最小二乘做第一版线性重建。
这是硬件质量判断的入门基线，不是最终深度学习算法。
"""

import csv
from pathlib import Path
import numpy as np

from rcwa_common import load_params
from rcwa_common import make_output_dirs


ROOT = Path(__file__).resolve().parent


def gaussian(wavelengths, center, width, height):
    return height * np.exp(-0.5 * ((wavelengths - center) / width) ** 2)


def make_true_spectrum(wavelengths):
    x = (
        gaussian(wavelengths, 760.0, 12.0, 1.0)
        + gaussian(wavelengths, 845.0, 22.0, 0.65)
        + 0.06
    )
    return x / np.max(x)


def save_svg(filename, wavelengths, true_x, recon_x):
    width, height = 900, 520
    left, right, top, bottom = 70, 30, 45, 60
    plot_w = width - left - right
    plot_h = height - top - bottom
    wl_min, wl_max = float(wavelengths[0]), float(wavelengths[-1])

    def x_to_px(wl):
        return left + (wl - wl_min) / (wl_max - wl_min) * plot_w

    def y_to_px(v):
        return top + (1.0 - v) * plot_h

    def points(curve):
        return " ".join(f"{x_to_px(wl):.1f},{y_to_px(v):.1f}" for wl, v in zip(wavelengths, curve))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="25" text-anchor="middle" font-size="18">single point spectrum reconstruction</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="black"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="black"/>',
        f'<polyline points="{points(true_x)}" fill="none" stroke="#1f77b4" stroke-width="3"/>',
        f'<polyline points="{points(recon_x)}" fill="none" stroke="#d62728" stroke-width="2"/>',
        '<text x="95" y="70" font-size="14" fill="#1f77b4">true spectrum</text>',
        '<text x="95" y="92" font-size="14" fill="#d62728">least squares reconstruction</text>',
        "</svg>",
    ]
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = load_params()
    make_output_dirs()
    selected_file = ROOT / p["SELECTED_CSV"]
    if not selected_file.exists():
        raise FileNotFoundError("缺少 selected_25_filters.csv，请先运行 06_评价Phi库并选25个滤波器.py")

    # 从 selected_25_filters.csv 里读 25 条 Phi。
    rows = []
    with open(selected_file, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            rows.append(row)

    header_index = None
    for i, row in enumerate(rows):
        if row and row[0] == "filter_index":
            header_index = i
            break
    if header_index is None:
        raise RuntimeError("selected_25_filters.csv 格式不对，找不到 filter_index 表头。")

    header = rows[header_index]
    wavelength_labels = header[3:]
    wavelengths = np.array([float(label.replace("phi_", "").replace("nm", "")) for label in wavelength_labels])
    phi_rows = []
    for row in rows[header_index + 1:]:
        if row:
            phi_rows.append([float(x) for x in row[3:]])
    phi = np.array(phi_rows, dtype=float)

    true_x = make_true_spectrum(wavelengths)
    y = phi @ true_x
    recon_x, *_ = np.linalg.lstsq(phi, y, rcond=None)
    recon_x = np.clip(recon_x, 0.0, None)
    if np.max(recon_x) > 0:
        recon_x = recon_x / np.max(recon_x)

    rmse = float(np.sqrt(np.mean((true_x - recon_x) ** 2)))

    with open(ROOT / p["RECON_CSV"], "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["status", "SYNTHETIC_DEMO_NOT_A_HARDWARE_PASS_FAIL"])
        writer.writerow(["input_spectrum", "two_gaussians_plus_constant_background"])
        writer.writerow(["noise_model", "none"])
        writer.writerow(["solver", "unregularized_minimum_norm_least_squares_then_clip"])
        writer.writerow(["metric", "value"])
        writer.writerow(["rmse", f"{rmse:.8f}"])
        writer.writerow([])
        writer.writerow(["wavelength_nm", "true_x", "reconstructed_x"])
        for wl, t, r in zip(wavelengths, true_x, recon_x):
            writer.writerow([f"{wl:.1f}", f"{t:.8f}", f"{r:.8f}"])

    save_svg(ROOT / p["RECON_SVG"], wavelengths, true_x, recon_x)
    print("=== 07 单点光谱重建 ===")
    print("状态：合成无噪声演示，不作为硬件 Go/No-Go 判据。")
    print(f"RMSE = {rmse:.4f}")
    print(f"已生成：{p['RECON_CSV']}")
    print(f"已生成：{p['RECON_SVG']}")


if __name__ == "__main__":
    main()
