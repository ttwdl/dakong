# -*- coding: utf-8 -*-
"""
06_评价Phi库并选25个滤波器.py

读取完整 Phi 库，从全部候选曲线中选 25 条。

评价指标：
    mean|r|      平均相关性，越低越好
    erank        有效秩，越高越好
    mean(Phi)    平均亮度，不能太暗
    Δλ_0.5       平均光谱自相关降到 0.5 的波长间隔
"""

import csv
from pathlib import Path
import numpy as np

from rcwa_common import load_params
from rcwa_common import make_output_dirs
from diagnostics_common import matrix_metrics


ROOT = Path(__file__).resolve().parent


def mean_abs_pearson(phi_matrix):
    corr = np.corrcoef(phi_matrix)
    values = []
    for i in range(phi_matrix.shape[0]):
        for j in range(i + 1, phi_matrix.shape[0]):
            if np.isfinite(corr[i, j]):
                values.append(abs(corr[i, j]))
    return float(np.mean(values))


def effective_rank(phi_matrix):
    singular_values = np.linalg.svd(phi_matrix, compute_uv=False)
    total = float(np.sum(singular_values))
    if total <= 0:
        return 0.0
    p = singular_values / total
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def spectral_delta_05(wavelengths, phi_matrix):
    step = float(np.median(np.diff(wavelengths)))
    for shift in range(1, len(wavelengths) // 2):
        corr_values = []
        for curve in phi_matrix:
            a = curve[:-shift]
            b = curve[shift:]
            if np.std(a) > 0 and np.std(b) > 0:
                corr_values.append(float(np.corrcoef(a, b)[0, 1]))
        if corr_values and float(np.mean(corr_values)) <= 0.5:
            return shift * step
    return float("nan")


def greedy_select(codes, phi, count=25, min_mean_phi=0.15):
    mean_each = np.mean(phi, axis=1)
    candidates = np.where(mean_each >= min_mean_phi)[0].tolist()
    if len(candidates) < count:
        raise RuntimeError("平均亮度达标的候选少于 25 个，无法选片。")

    first = max(candidates, key=lambda idx: mean_each[idx])
    selected = [first]
    candidates.remove(first)

    while len(selected) < count:
        best_idx = None
        best_score = None
        for idx in candidates:
            curve = phi[idx]
            worst_corr = 0.0
            for chosen in selected:
                ref = phi[chosen]
                if np.std(curve) == 0 or np.std(ref) == 0:
                    corr = 1.0
                else:
                    corr = abs(float(np.corrcoef(curve, ref)[0, 1]))
                worst_corr = max(worst_corr, corr)
            score = (worst_corr, -mean_each[idx])
            if best_score is None or score < best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)
        candidates.remove(best_idx)
    return np.array(selected, dtype=int)


def save_svg(filename, wavelengths, selected_phi, selected_codes):
    width, height = 1000, 560
    left, right, top, bottom = 70, 30, 45, 60
    plot_w = width - left - right
    plot_h = height - top - bottom
    y_max = max(1.0, float(np.max(selected_phi)) * 1.05)
    wl_min, wl_max = float(wavelengths[0]), float(wavelengths[-1])

    def x_to_px(wl):
        return left + (wl - wl_min) / (wl_max - wl_min) * plot_w

    def y_to_px(v):
        return top + (y_max - v) / y_max * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="500" y="25" text-anchor="middle" font-size="18">selected {len(selected_codes)} Phi curves</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="black"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="black"/>',
    ]
    for i, curve in enumerate(selected_phi):
        hue = int(360 * i / len(selected_phi))
        points = " ".join(f"{x_to_px(wl):.1f},{y_to_px(v):.1f}" for wl, v in zip(wavelengths, curve))
        lines.append(f'<polyline points="{points}" fill="none" stroke="hsl({hue},70%,40%)" stroke-width="1.5" opacity="0.85"/>')
    lines.append(f'<text x="90" y="70" font-size="13">first codes: {", ".join(str(int(c)) for c in selected_codes[:8])}</text>')
    lines.append("</svg>")
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = load_params()
    make_output_dirs()
    phi_file = ROOT / p["PHI_NPZ"]
    if not phi_file.exists():
        raise FileNotFoundError("缺少完整 Phi 库，请先运行：python 05_ToRCWA建立0级Phi库.py full")

    data = np.load(phi_file)
    codes = data["codes"]
    wavelengths = data["wavelengths_nm"]
    phi = data["Phi"]
    t00 = data["T00_into_substrate"]
    completed = int(data.get("completed_code_count", 0))
    expected_code_count = int(p["PATTERN_COUNT"])
    if completed < expected_code_count or phi.shape[0] < expected_code_count:
        raise RuntimeError(f"Phi 库不是完整 {expected_code_count} 个 code，不能正式选片。")

    selected_idx = greedy_select(codes, phi, count=int(p["SELECTED_FILTER_COUNT"]))
    selected_codes = codes[selected_idx]
    selected_phi = phi[selected_idx]
    selected_t00 = t00[selected_idx]

    phi_metrics = matrix_metrics(selected_phi)
    t00_metrics = matrix_metrics(selected_t00)
    mean_r = phi_metrics["mean_abs_r"]
    erank = phi_metrics["effective_rank"]
    mean_phi = float(np.mean(selected_phi))
    delta_05 = spectral_delta_05(wavelengths, selected_phi)
    passed = mean_r <= 0.30 and erank >= 12.0 and mean_phi > 0.15

    with open(ROOT / p["SELECTED_CSV"], "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["mean_abs_r", f"{mean_r:.6f}"])
        writer.writerow(["erank", f"{erank:.6f}"])
        writer.writerow(["centered_erank", f"{phi_metrics['centered_effective_rank']:.6f}"])
        writer.writerow(["condition_number", f"{phi_metrics['condition_number']:.6f}"])
        writer.writerow(["T00_mean_abs_r", f"{t00_metrics['mean_abs_r']:.6f}"])
        writer.writerow(["T00_erank", f"{t00_metrics['effective_rank']:.6f}"])
        writer.writerow(["T00_centered_erank", f"{t00_metrics['centered_effective_rank']:.6f}"])
        writer.writerow(["mean_phi", f"{mean_phi:.6f}"])
        writer.writerow(["delta_lambda_0.5_nm", f"{delta_05:.6f}"])
        writer.writerow(["pass_basic_thresholds", passed])
        writer.writerow([])
        writer.writerow(["filter_index", "code", "mean_phi"] + [f"phi_{wl:.1f}nm" for wl in wavelengths])
        for i, code in enumerate(selected_codes):
            writer.writerow([i + 1, int(code), f"{np.mean(selected_phi[i]):.8f}"] + list(selected_phi[i]))

    save_svg(ROOT / p["SELECTED_SVG"], wavelengths, selected_phi, selected_codes)

    print("=== 06 评价 Phi 库并选 25 个滤波器 ===")
    print("选出的 code：")
    print(", ".join(str(int(x)) for x in selected_codes))
    print(f"mean|r| = {mean_r:.3f}")
    print(f"erank = {erank:.2f}")
    print(f"centered erank = {phi_metrics['centered_effective_rank']:.2f}")
    print(f"T00 mean|r| = {t00_metrics['mean_abs_r']:.3f}")
    print(f"mean(Phi) = {mean_phi:.3f}")
    print(f"Δλ_0.5 = {delta_05:.1f} nm")
    print("结论：", "初步达标" if passed else "不达标，不硬说成功")
    print(f"已生成：{p['SELECTED_CSV']}")
    print(f"已生成：{p['SELECTED_SVG']}")


if __name__ == "__main__":
    main()
