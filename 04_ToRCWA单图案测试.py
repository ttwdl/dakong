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
from pathlib import Path
import numpy as np

from rcwa_common import load_params, load_geometry_library, load_material_table, calculate_t00_for_one_case, make_output_dirs


ROOT = Path(__file__).resolve().parent


def main():
    p = load_params()
    make_output_dirs()
    geometry = load_geometry_library()
    material_table = load_material_table()

    codes = p["SMOKE_CODES"]
    wavelengths = p["SMOKE_WAVELENGTHS_NM"]
    order = p["RCWA_ORDER_QUICK"]
    grid_n = p["GEOMETRY_GRID_QUICK"]

    rows = []
    print("=== 04 ToRCWA 单图案测试 ===")
    print("透过率口径：0 级透射，算到半无限 SiO2 衬底侧。")
    print(f"RCWA quick order = {order}, geometry grid = {grid_n}×{grid_n}")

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
            print(f"code={int(code):4d}, wl={wl:.0f} nm, T00_s={t_s:.4f}, T00_p={t_p:.4f}, |diff|={diff:.4f}, {'PASS' if ok else 'CHECK'}")

    with open(ROOT / p["SMOKE_CSV"], "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "code",
            "wavelength_nm",
            "hole_count",
            "T00_s_into_substrate",
            "T00_p_into_substrate",
            "abs_s_minus_p",
            "pass_basic_check",
        ])
        writer.writerows(rows)

    if not all(row[-1] for row in rows):
        raise RuntimeError("RCWA 冒烟测试有项目未通过，请先检查数值参数。")

    print(f"已生成：{p['SMOKE_CSV']}")


if __name__ == "__main__":
    main()
