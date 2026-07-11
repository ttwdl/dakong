# -*- coding: utf-8 -*-
"""
04_ToRCWA单图案测试.py

用少量 code 和少量波长测试 torcwa 是否能算出 0 级透射。

这个脚本的目的不是选片，而是确认：
    1. RCWA 后端能跑；
    2. T00_s 和 T00_p 在 0~1 之间；
    3. 法向入射下 T00_s 和 T00_p 接近；
    4. 输出口径写清楚：算到半无限衬底侧。
"""

import csv
import time
from pathlib import Path
import numpy as np

from rcwa_common import load_params, load_geometry_library, load_material_table, calculate_t00_for_one_case, make_output_dirs, rcwa_wavelength_nm


ROOT = Path(__file__).resolve().parent


def main():
    p = load_params()
    make_output_dirs()
    geometry = load_geometry_library()
    material_table = load_material_table()

    codes = p["SMOKE_CODES"]
    wavelengths = p["SMOKE_WAVELENGTHS_NM"]
    order = p["RCWA_ORDER_SMOKE"]
    grid_n = p["GEOMETRY_GRID_SMOKE"]

    rows = []
    print("=== 04 ToRCWA 单图案测试 ===")
    print(f"透过率口径：0 级透射，算到半无限 {p['SUBSTRATE_MATERIAL']} 衬底侧。")
    print(f"几何模型：{p['GEOMETRY_MODEL']}")
    print(f"D_top={p['HOLE_TOP_DIAMETER_NM']:.1f} nm, D_bottom={p['HOLE_BOTTOM_DIAMETER_NM']:.1f} nm, 分层数={p['TAPER_SLICE_COUNT']}")
    print(f"RCWA smoke order = {order}, geometry grid = {grid_n}×{grid_n}")

    # ===== 先做一个代表点的收敛测试 =====
    convergence_rows = []
    conv_code = int(p["CONVERGENCE_CODE"])
    conv_wl = float(p["CONVERGENCE_WAVELENGTH_NM"])
    conv_positions = geometry["hole_positions_nm"][conv_code]
    conv_hole_count = int(geometry["hole_counts"][conv_code])
    conv_material = material_table[conv_wl]

    print()
    print(f"代表点收敛测试：code={conv_code}, wl={conv_wl:.0f} nm")
    previous_t = None
    for level_name, level_order, level_grid in p["CONVERGENCE_LEVELS"]:
        t0 = time.time()
        t_s, t_p = calculate_t00_for_one_case(
            code=conv_code,
            wavelength_nm=conv_wl,
            material_row=conv_material,
            positions_nm=conv_positions,
            hole_count=conv_hole_count,
            rcwa_order=level_order,
            grid_n=level_grid,
        )
        elapsed = time.time() - t0
        t_mean = 0.5 * (t_s + t_p)
        change = "" if previous_t is None else abs(t_mean - previous_t)
        previous_t = t_mean
        convergence_rows.append([
            level_name,
            level_order,
            level_grid,
            conv_wl,
            rcwa_wavelength_nm(conv_wl),
            t_s,
            t_p,
            t_mean,
            change,
            elapsed,
        ])
        if change == "":
            print(f"{level_name}: T00={t_mean:.6f}, time={elapsed:.2f}s")
        else:
            print(f"{level_name}: T00={t_mean:.6f}, 相邻变化={change:.6f}, time={elapsed:.2f}s")

    with open(ROOT / p["CONVERGENCE_CSV"], "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "level_name",
            "rcwa_order",
            "geometry_grid",
            "nominal_wavelength_nm",
            "actual_rcwa_wavelength_nm",
            "T00_s_into_substrate",
            "T00_p_into_substrate",
            "T00_mean",
            "change_from_previous",
            "elapsed_seconds",
        ])
        writer.writerows(convergence_rows)

    print()
    print("高精度冒烟测试：")
    for code in codes:
        positions = geometry["hole_positions_nm"][code]
        hole_count = int(geometry["hole_counts"][code])
        for wl in wavelengths:
            material = material_table[float(wl)]
            t_s, t_p = calculate_t00_for_one_case(
                code=int(code),
                wavelength_nm=float(wl),
                material_row=material,
                positions_nm=positions,
                hole_count=hole_count,
                rcwa_order=order,
                grid_n=grid_n,
            )
            diff = abs(t_s - t_p)
            ok = (0.0 <= t_s <= 1.0) and (0.0 <= t_p <= 1.0) and diff < 0.02
            rows.append([int(code), float(wl), hole_count, t_s, t_p, diff, ok])
            actual_wl = rcwa_wavelength_nm(float(wl))
            if actual_wl != float(wl):
                wl_text = f"{wl:.0f} nm(实际算 {actual_wl:.1f} nm)"
            else:
                wl_text = f"{wl:.0f} nm"
            print(f"code={int(code):4d}, wl={wl_text}, T00_s={t_s:.4f}, T00_p={t_p:.4f}, |diff|={diff:.4f}, {'PASS' if ok else 'CHECK'}")

    with open(ROOT / p["SMOKE_CSV"], "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "code",
            "wavelength_nm",
            "actual_rcwa_wavelength_nm",
            "hole_count",
            "T00_s_into_substrate",
            "T00_p_into_substrate",
            "abs_s_minus_p",
            "pass_basic_check",
        ])
        for row in rows:
            code, wl, hole_count, t_s, t_p, diff, ok = row
            writer.writerow([code, wl, rcwa_wavelength_nm(wl), hole_count, t_s, t_p, diff, ok])

    if not all(row[-1] for row in rows):
        raise RuntimeError("RCWA 冒烟测试有项目未通过，请先检查数值参数。")

    print(f"已生成：{p['SMOKE_CSV']}")
    print(f"已生成：{p['CONVERGENCE_CSV']}")


if __name__ == "__main__":
    main()
