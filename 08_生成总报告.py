# -*- coding: utf-8 -*-
"""
08_生成总报告.py

把完整流程的关键结果汇总成 Markdown 报告。
"""

from pathlib import Path
import csv
import runpy
import numpy as np

from rcwa_common import load_params
from rcwa_common import make_output_dirs


ROOT = Path(__file__).resolve().parent


def read_selected_metrics(filename):
    metrics = {}
    if not filename.exists():
        return metrics
    with open(filename, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2 and row[0] in ["mean_abs_r", "erank", "mean_phi", "delta_lambda_0.5_nm", "pass_basic_thresholds"]:
                metrics[row[0]] = row[1]
    return metrics


def read_recon_rmse(filename):
    if not filename.exists():
        return None
    with open(filename, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2 and row[0] == "rmse":
                return row[1]
    return None


def main():
    p = load_params()
    make_output_dirs()
    d = p["derived_params"]()

    selected_metrics = read_selected_metrics(ROOT / p["SELECTED_CSV"])
    recon_rmse = read_recon_rmse(ROOT / p["RECON_CSV"])

    phi_exists = (ROOT / p["PHI_NPZ"]).exists()
    geometry_exists = (ROOT / p["GEOMETRY_NPZ"]).exists()
    smoke_exists = (ROOT / p["SMOKE_CSV"]).exists()
    convergence_exists = (ROOT / p["CONVERGENCE_CSV"]).exists()
    individual_full_exists = (ROOT / p["INDIVIDUAL_FULL_DIR"] / "index.csv").exists()
    individual_selected_exists = (ROOT / p["INDIVIDUAL_SELECTED_DIR"] / "index.csv").exists()

    lines = []
    lines.append("# 最终流程报告")
    lines.append("")
    lines.append("## 重要说明")
    lines.append("")
    lines.append("- 当前材料和 QE 使用默认估算数据，状态为 `ASSUMED`。")
    lines.append("- 当前结果只说明流程跑通，不是最终器件实测结论。")
    lines.append("- RCWA 透过率口径：0 级透射，算到半无限 SiO2 衬底侧。")
    lines.append("- 当前几何模型：锥形盲孔；RCWA 用多层薄片近似连续锥形。")
    lines.append("- `Phi = T00_into_substrate * backside_factor * camera_QE`。")
    lines.append("")
    lines.append("## 固定参数")
    lines.append("")
    lines.append(f"- geometry_model = {p['GEOMETRY_MODEL']}")
    lines.append(f"- D_top = {p['HOLE_TOP_DIAMETER_NM']} nm")
    lines.append(f"- D_bottom = {p['HOLE_BOTTOM_DIAMETER_NM']} nm")
    lines.append(f"- h = {p['HOLE_DEPTH_NM']} nm")
    lines.append(f"- taper_slice_count = {p['TAPER_SLICE_COUNT']}，层边界孔径从 {p['HOLE_TOP_DIAMETER_NM']} nm 线性变到 {p['HOLE_BOTTOM_DIAMETER_NM']} nm")
    lines.append(f"- a = {p['CENTER_DISTANCE_NM']} nm")
    lines.append(f"- gap = {d['gap_nm']} nm")
    lines.append(f"- P = {d['period_nm']} nm")
    lines.append(f"- NA = {p['OBJECTIVE_NA']}")
    lines.append(f"- backside_factor = {p['BACKSIDE_FACTOR']}")
    lines.append(f"- RCWA 名义采样波段 = {p['WAVELENGTH_START_NM']}–{p['WAVELENGTH_STOP_NM']} nm, step = {p['WAVELENGTH_STEP_NM']} nm")
    lines.append(f"- 精确 Rayleigh/Wood 奇点会在 RCWA 内部偏移 {p['RAYLEIGH_NUDGE_NM']} nm 计算；CSV/NPZ 同时记录名义波长和实际 RCWA 波长。")
    lines.append(f"- quick RCWA = order {p['RCWA_ORDER_QUICK']}, grid {p['GEOMETRY_GRID_QUICK']}×{p['GEOMETRY_GRID_QUICK']}")
    lines.append(f"- full RCWA = order {p['RCWA_ORDER_FULL']}, grid {p['GEOMETRY_GRID_FULL']}×{p['GEOMETRY_GRID_FULL']}")
    lines.append("")
    lines.append("## G0")
    lines.append("")
    lines.append(f"- P * NA = {d['p_times_na_nm']:.1f} nm")
    lines.append(f"- λ_min = {p['LAMBDA_MIN_NM']:.1f} nm")
    lines.append(f"- G0 = {'PASS' if d['p_times_na_nm'] < p['LAMBDA_MIN_NM'] else 'FAIL'}")
    lines.append("")
    lines.append("## 文件状态")
    lines.append("")
    lines.append(f"- 几何库：{'存在' if geometry_exists else '缺失'}")
    lines.append(f"- RCWA 冒烟测试：{'存在' if smoke_exists else '缺失'}")
    lines.append(f"- RCWA 收敛测试：{'存在' if convergence_exists else '缺失'}")
    lines.append(f"- Phi 完整库：{'存在' if phi_exists else '缺失'}")
    lines.append("")

    lines.append("## 数据和结构保存位置")
    lines.append("")
    lines.append(f"- 全部结构总库：`{p['GEOMETRY_NPZ']}` 和 `{p['GEOMETRY_CSV']}`")
    lines.append(f"- 全部谱线总库：`{p['PHI_NPZ']}` 和 `{p['PHI_CSV']}`")
    lines.append(f"- 全库单条谱线和结构图目录：`{p['INDIVIDUAL_FULL_DIR']}`，状态：{'存在' if individual_full_exists else '尚未生成'}")
    lines.append(f"- 入选 25 条单独谱线和结构图目录：`{p['INDIVIDUAL_SELECTED_DIR']}`，状态：{'存在' if individual_selected_exists else '尚未生成'}")
    lines.append("- 单条文件用 code 对应，例如 `code_0681_spectrum.png`、`code_0681_structure.png`、`code_0681_spectrum.csv` 是同一个图案。")
    lines.append("")

    if selected_metrics:
        lines.append("## 选片指标")
        lines.append("")
        for key, value in selected_metrics.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    else:
        lines.append("## 选片指标")
        lines.append("")
        lines.append("- 尚未生成 selected_25_filters.csv。")
        lines.append("")

    lines.append("## 单点重建")
    lines.append("")
    lines.append(f"- RMSE: {recon_rmse if recon_rmse is not None else '尚未生成'}")
    lines.append("")

    with open(ROOT / p["REPORT_MD"], "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("=== 08 生成总报告 ===")
    print(f"已生成：{p['REPORT_MD']}")


if __name__ == "__main__":
    main()
