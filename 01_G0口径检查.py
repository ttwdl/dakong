# -*- coding: utf-8 -*-
"""
01_G0口径检查.py

检查 MD 里的 G0：
    P * NA < λ_min

如果这个条件成立，物镜收集口径内的透射就可以等同于 0 级透射。
"""

import runpy
from pathlib import Path


def main():
    p = runpy.run_path(str(Path(__file__).with_name("00_参数总表.py")))
    d = p["derived_params"]()

    print("=== 01 G0 口径检查 ===")
    print(f"材料平台 = {p['MATERIAL_PLATFORM']}：Si{p['SILICON_ORIENTATION']} / {p['SUBSTRATE_MATERIAL']}")
    print(f"几何模型 = {p['GEOMETRY_MODEL']}")
    print(f"D_top 锥形孔上口直径 = {p['HOLE_TOP_DIAMETER_NM']:.1f} nm")
    print(f"D_bottom 锥形孔底部直径 = {p['HOLE_BOTTOM_DIAMETER_NM']:.1f} nm")
    print(f"h 孔深 = {p['HOLE_DEPTH_NM']:.1f} nm")
    print(f"锥形孔分层数 = {p['TAPER_SLICE_COUNT']}")
    print(f"a 网格中心距 = {p['CENTER_DISTANCE_NM']:.1f} nm")
    print(f"d 膜总厚 = {p['FILM_THICKNESS_NM']:.1f} nm")
    print(f"M 网格数 = {p['GRID_SIZE']}")
    print()
    print(f"gap = a - max(D_top, D_bottom) = {d['gap_nm']:.1f} nm")
    print(f"g = gap / max(D_top, D_bottom) = {d['g_ratio']:.3f}")
    print(f"P = M * a = {d['period_nm']:.1f} nm")
    print(f"NA_max = λ_min / P = {d['na_max']:.4f}")
    print(f"P * NA = {d['p_times_na_nm']:.1f} nm")
    print(f"λ_min = {p['LAMBDA_MIN_NM']:.1f} nm")
    print()

    g0_ok = d["gap_nm"] > 0 and d["p_times_na_nm"] < p["LAMBDA_MIN_NM"]
    residual_ok = d["residual_silicon_nm"] >= 150.0

    print("G0 口径条件：", "PASS" if g0_ok else "FAIL")
    print(f"d - h = {d['residual_silicon_nm']:.1f} nm")
    print("残余硅板厚度：", "PASS" if residual_ok else "FAIL")

    if not (g0_ok and residual_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
