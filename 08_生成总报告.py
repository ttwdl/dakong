# -*- coding: utf-8 -*-
"""
08_生成总报告.py

把完整流程的关键结果汇总成 Markdown 报告。
"""

from pathlib import Path
import csv
import json
import runpy
import numpy as np
from diagnostics_common import model_signature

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
            if len(row) >= 2 and row[0] in [
                "mean_abs_r", "erank", "centered_erank", "condition_number",
                "T00_mean_abs_r", "T00_erank", "T00_centered_erank",
                "mean_phi", "delta_lambda_0.5_nm", "pass_basic_thresholds",
            ]:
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
    phi_order = None
    phi_grid = None
    if phi_exists:
        with np.load(ROOT / p["PHI_NPZ"]) as phi_data:
            if "rcwa_order" in phi_data.files:
                phi_order = [int(value) for value in phi_data["rcwa_order"]]
            if "geometry_grid" in phi_data.files:
                phi_grid = int(phi_data["geometry_grid"])
    geometry_exists = (ROOT / p["GEOMETRY_NPZ"]).exists()
    smoke_exists = (ROOT / p["SMOKE_CSV"]).exists()
    convergence_exists = (ROOT / p["CONVERGENCE_CSV"]).exists()
    individual_full_exists = (ROOT / p["INDIVIDUAL_FULL_DIR"] / "index.csv").exists()
    individual_selected_exists = (ROOT / p["INDIVIDUAL_SELECTED_DIR"] / "index.csv").exists()
    numerical_decision_file = ROOT / "results/08_diagnostics/numerical_decision.json"
    commercial_status_file = ROOT / "results/08_diagnostics/cross_solver/validation_status.json"
    geometry_decision_file = ROOT / "results/08_diagnostics/geometry/geometry_decision.json"
    numerical_decision = json.loads(numerical_decision_file.read_text(encoding="utf-8")) if numerical_decision_file.exists() else {}
    commercial_status = json.loads(commercial_status_file.read_text(encoding="utf-8")) if commercial_status_file.exists() else {}
    geometry_decision = json.loads(geometry_decision_file.read_text(encoding="utf-8")) if geometry_decision_file.exists() else {}

    lines = []
    lines.append("# 最终流程报告")
    lines.append("")
    lines.append("## 重要说明")
    lines.append("")
    lines.append(f"- 材料平台：{p.get('MATERIAL_PLATFORM', '未标记')}，器件层 {p.get('DEVICE_LAYER_MATERIAL', '未知')} {p.get('SILICON_ORIENTATION', '')}，衬底 {p.get('SUBSTRATE_MATERIAL', '未知')}。")
    lines.append(f"- 当前材料和 QE 为筛选暂定数据；衬底模型：`{p.get('SUBSTRATE_OPTICAL_MODEL', '未知')}`。")
    lines.append("- 当前结果只说明流程跑通，不是最终器件实测结论。")
    lines.append(f"- RCWA 透过率口径：0 级透射，算到半无限 {p.get('SUBSTRATE_MATERIAL', '衬底')} 侧。")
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

    lines.append("## 数值可信度状态")
    lines.append("")
    decision_matches_model = numerical_decision.get("model_signature") == model_signature(p)
    if numerical_decision and decision_matches_model:
        production_order = numerical_decision.get("production_order", "尚未裁决")
        production_grid = numerical_decision.get("production_grid", "尚未裁决")
        production_step = numerical_decision.get("production_wavelength_step_nm", "尚未裁决")
        lines.append(f"- 差分收敛建议：order = {production_order}，geometry grid = {production_grid}，波长步长 = {production_step} nm。")
        lines.append(f"- order 状态：{numerical_decision.get('production_order_status', '未知')}；grid 状态：{numerical_decision.get('production_grid_status', '未知')}。")
        full_matches = phi_order == [production_order, production_order] and phi_grid == production_grid
        lines.append(f"- 当前完整库实际设置：order = {phi_order if phi_order is not None else '未知'}，geometry grid = {phi_grid if phi_grid is not None else '未知'}。")
        lines.append(f"- 当前完整库是否使用已裁决设置：{'是' if full_matches else '否'}。")
        if not full_matches:
            lines.append("- 当前选片指标仅为历史基线；在已裁决设置重算前，不作为最终设计结论。")
    else:
        lines.append("- 当前 SOS 材料/几何尚未完成对应的 order/grid/波长采样裁决；旧模型结果不沿用。")
    lines.append(f"- COMSOL + Lumerical 双求解器验证：{'完成并通过' if commercial_status.get('passed') else '尚未完成或未通过'}。")
    lines.append(f"- SOS几何完整64库授权：{'是' if geometry_decision.get('full_64_library_authorized') else '否'}。")
    lines.append("")

    lines.append("## 数据和结构保存位置")
    lines.append("")
    lines.append(f"- 全部结构总库：`{p['GEOMETRY_NPZ']}` 和 `{p['GEOMETRY_CSV']}`")
    lines.append(f"- 全部谱线总库：`{p['PHI_NPZ']}` 和 `{p['PHI_CSV']}`")
    lines.append(f"- 全库单条谱线和结构图目录：`{p['INDIVIDUAL_FULL_DIR']}`，状态：{'存在' if individual_full_exists else '尚未生成'}")
    lines.append(f"- 入选 25 条单独谱线和结构图目录：`{p['INDIVIDUAL_SELECTED_DIR']}`，状态：{'存在' if individual_selected_exists else '尚未生成'}")
    lines.append("- 单条文件用 code 对应，例如 `code_####_spectrum.png`、`code_####_structure.png`、`code_####_spectrum.csv` 是同一个图案。")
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

    lines.append("## 单点重建演示（非硬件判据）")
    lines.append("")
    lines.append("- 当前输入为代码生成的双高斯无噪声合成光谱，求解器为无正则最小二乘。")
    lines.append("- 该 RMSE 只用于检查数据流，不进入任何 Go/No-Go 判决。")
    lines.append(f"- 演示 RMSE: {recon_rmse if recon_rmse is not None else '尚未生成'}")
    lines.append("")

    with open(ROOT / p["REPORT_MD"], "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("=== 08 生成总报告 ===")
    print(f"已生成：{p['REPORT_MD']}")


if __name__ == "__main__":
    main()
