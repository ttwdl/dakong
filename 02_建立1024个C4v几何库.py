# -*- coding: utf-8 -*-
"""
02_建立1024个C4v几何库.py

建立 C4v 二值图案的几何库。

1 表示该网格位置打孔。
0 表示该网格位置不打孔。

不留固定外圈孔；全部格点都参与编码。
"""

import csv
import json
import math
import runpy
from pathlib import Path
import numpy as np
from rcwa_common import make_output_dirs


ROOT = Path(__file__).resolve().parent


def wedge_cells(grid_size):
    half_size = grid_size // 2
    return [(x, y) for x in range(half_size + 1) for y in range(x + 1)]


def all_c4v_points(x, y):
    points = set()
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            points.add((sx * x, sy * y))
            points.add((sx * y, sy * x))
    return points


def code_to_grid(code, grid_size):
    center = grid_size // 2
    grid = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for bit_index, (x, y) in enumerate(wedge_cells(grid_size)):
        if (code >> bit_index) & 1:
            for px, py in all_c4v_points(x, y):
                grid[center - py, px + center] = 1
    return grid


def grid_to_positions_nm(grid, center_distance_nm):
    grid_size = grid.shape[0]
    center = grid_size // 2
    positions = np.full((grid_size * grid_size, 2), np.nan, dtype=float)
    index = 0
    for row in range(grid_size):
        for col in range(grid_size):
            if grid[row, col] == 1:
                x_nm = (col - center) * center_distance_nm
                y_nm = (center - row) * center_distance_nm
                positions[index] = [x_nm, y_nm]
                index += 1
    return positions


def positions_to_text(positions, count):
    text_items = []
    for x_nm, y_nm in positions[:count]:
        text_items.append(f"({x_nm:.1f},{y_nm:.1f})")
    return ";".join(text_items)


def main():
    p = runpy.run_path(str(ROOT / "00_参数总表.py"))
    make_output_dirs()
    d = p["derived_params"]()

    grid_size = int(p["GRID_SIZE"])
    orbit_count = len(wedge_cells(grid_size))
    pattern_count = 1 << orbit_count
    if orbit_count != int(p["C4V_ORBIT_COUNT"]) or pattern_count != int(p["PATTERN_COUNT"]):
        raise RuntimeError("C4v pattern-count parameters are inconsistent")

    codes = np.arange(pattern_count, dtype=np.int32)
    grids = np.zeros((pattern_count, grid_size, grid_size), dtype=np.uint8)
    hole_counts = np.zeros(pattern_count, dtype=np.int32)
    air_fill_ratios = np.zeros(pattern_count, dtype=float)
    hole_positions_nm = np.full((pattern_count, grid_size * grid_size, 2), np.nan, dtype=float)

    # 锥形孔的“空气占比”不能只看上口面积。
    # 这里用锥台体积公式换算平均横截面积：
    #
    #     A_top = π * (D_top / 2)^2
    #     A_bottom = π * (D_bottom / 2)^2
    #     A_average = (A_top + sqrt(A_top * A_bottom) + A_bottom) / 3
    #
    # 如果 D_top = D_bottom，这个公式会自动退化成圆柱孔面积。
    top_area_nm2 = math.pi * (p["HOLE_TOP_DIAMETER_NM"] / 2.0) ** 2
    bottom_area_nm2 = math.pi * (p["HOLE_BOTTOM_DIAMETER_NM"] / 2.0) ** 2
    one_hole_area_nm2 = (top_area_nm2 + math.sqrt(top_area_nm2 * bottom_area_nm2) + bottom_area_nm2) / 3.0
    cell_area_nm2 = d["period_nm"] ** 2

    for code in codes:
        grid = code_to_grid(int(code), grid_size)
        count = int(grid.sum())
        positions = grid_to_positions_nm(grid, p["CENTER_DISTANCE_NM"])

        if not np.array_equal(grid, np.rot90(grid)):
            raise RuntimeError(f"code={code} 旋转 90 度检查失败")
        if not np.array_equal(grid, np.fliplr(grid)):
            raise RuntimeError(f"code={code} 镜像检查失败")

        grids[code] = grid
        hole_counts[code] = count
        air_fill_ratios[code] = count * one_hole_area_nm2 / cell_area_nm2
        hole_positions_nm[code] = positions

    if hole_counts[0] != 0:
        raise RuntimeError("code=0 应该没有孔")
    last_code = pattern_count - 1
    if hole_counts[last_code] != grid_size * grid_size:
        raise RuntimeError(f"code={last_code} should fill the complete grid")

    meta = {
        "说明": "C4v 锥形盲孔图案几何库；不含光学结果",
        "material_platform": p["MATERIAL_PLATFORM"],
        "device_layer_material": p["DEVICE_LAYER_MATERIAL"],
        "silicon_orientation": p["SILICON_ORIENTATION"],
        "substrate_material": p["SUBSTRATE_MATERIAL"],
        "sapphire_cut": p["SAPPHIRE_CUT"],
        "geometry_model": p["GEOMETRY_MODEL"],
        "D_top_nm": p["HOLE_TOP_DIAMETER_NM"],
        "D_bottom_nm": p["HOLE_BOTTOM_DIAMETER_NM"],
        "h_nm": p["HOLE_DEPTH_NM"],
        "taper_slice_count": p["TAPER_SLICE_COUNT"],
        "a_nm": p["CENTER_DISTANCE_NM"],
        "gap_nm": d["gap_nm"],
        "P_nm": d["period_nm"],
        "grid_size": grid_size,
        "c4v_orbit_count": orbit_count,
        "pattern_count": pattern_count,
        "fixed_outer_ring": False,
    }

    np.savez(
        ROOT / p["GEOMETRY_NPZ"],
        codes=codes,
        grids=grids,
        hole_counts=hole_counts,
        air_fill_ratios=air_fill_ratios,
        hole_positions_nm=hole_positions_nm,
        meta_json=json.dumps(meta, ensure_ascii=False),
    )

    with open(ROOT / p["GEOMETRY_CSV"], "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "binary_10bit", "hole_count", "air_fill_ratio", "hole_positions_nm"])
        for code in codes:
            writer.writerow([
                int(code),
                format(int(code), "010b"),
                int(hole_counts[code]),
                f"{air_fill_ratios[code]:.8f}",
                positions_to_text(hole_positions_nm[code], hole_counts[code]),
            ])

    print(f"=== 02 建立 {pattern_count} 个 C4v 几何库 ===")
    print(f"材料平台 = {p['MATERIAL_PLATFORM']}：Si{p['SILICON_ORIENTATION']} / {p['SUBSTRATE_MATERIAL']}")
    print(f"几何模型 = {p['GEOMETRY_MODEL']}")
    print(f"D_top = {p['HOLE_TOP_DIAMETER_NM']:.1f} nm, D_bottom = {p['HOLE_BOTTOM_DIAMETER_NM']:.1f} nm")
    print(f"已生成：{p['GEOMETRY_NPZ']}")
    print(f"已生成：{p['GEOMETRY_CSV']}")
    print(f"网格 = {grid_size}x{grid_size}, C4v 自由轨道数 = {orbit_count}")
    print(f"总图案数 = {pattern_count}")
    print(f"code=0 孔数 = {hole_counts[0]}")
    print(f"code={last_code} 孔数 = {hole_counts[last_code]}")
    print("全部图案通过旋转和镜像检查。")


if __name__ == "__main__":
    main()
