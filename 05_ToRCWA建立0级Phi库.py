# -*- coding: utf-8 -*-
"""
05_ToRCWA建立0级Phi库.py

建立 0 级响应库。

保存的量：
    T00_s_into_substrate
    T00_p_into_substrate
    T00_into_substrate = (T00_s + T00_p) / 2
    T00_after_back = T00_into_substrate * backside_factor
    Phi = T00_after_back * camera_QE

注意：
    这里的 T00 不是总透射。
    它是透射到半无限衬底侧的 0 级。
    当前几何是锥形盲孔，用多层薄片近似。

用法：
    python 05_ToRCWA建立0级Phi库.py quick
    python 05_ToRCWA建立0级Phi库.py preview
    python 05_ToRCWA建立0级Phi库.py full
"""

import csv
import sys
from pathlib import Path
import numpy as np

from rcwa_common import load_params, load_geometry_library, load_material_table, calculate_t00_for_one_case, make_output_dirs


ROOT = Path(__file__).resolve().parent


def save_csv(filename, codes, wavelengths, actual_wavelengths, t_s, t_p, t00, t_back, phi):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "code",
            "wavelength_nm",
            "actual_rcwa_wavelength_nm",
            "T00_s_into_substrate",
            "T00_p_into_substrate",
            "T00_into_substrate",
            "T00_after_back",
            "Phi",
        ])
        for i, code in enumerate(codes):
            for j, wl in enumerate(wavelengths):
                writer.writerow([
                    int(code),
                    f"{wl:.1f}",
                    f"{actual_wavelengths[j]:.4f}",
                    f"{t_s[i, j]:.8f}",
                    f"{t_p[i, j]:.8f}",
                    f"{t00[i, j]:.8f}",
                    f"{t_back[i, j]:.8f}",
                    f"{phi[i, j]:.8f}",
                ])


def save_phi_svg(filename, codes, wavelengths, phi, title):
    """
    把 Phi 谱线画成 SVG。

    quick 模式只有 4 条线，full 模式 1024 条全画会太密；
    full 模式只抽样画一部分，让你能先看到谱线形状。
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    if len(codes) <= 40:
        draw_indices = list(range(len(codes)))
    else:
        draw_indices = np.linspace(0, len(codes) - 1, 60, dtype=int).tolist()

    width, height = 1000, 560
    left, right, top, bottom = 70, 30, 45, 60
    plot_w = width - left - right
    plot_h = height - top - bottom
    wl_min, wl_max = float(wavelengths[0]), float(wavelengths[-1])
    y_max = max(0.01, float(np.nanmax(phi[draw_indices])) * 1.08)

    def x_to_px(wl):
        return left + (wl - wl_min) / (wl_max - wl_min) * plot_w

    def y_to_px(v):
        return top + (y_max - v) / y_max * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="25" text-anchor="middle" font-size="18">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="black"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="black"/>',
        f'<text x="{width/2}" y="{height-15}" text-anchor="middle" font-size="14">wavelength (nm)</text>',
        f'<text x="18" y="{height/2}" text-anchor="middle" font-size="14" transform="rotate(-90 18 {height/2})">Phi</text>',
    ]

    for tick in [700, 750, 800, 850, 900, 950]:
        x = x_to_px(tick)
        lines.append(f'<text x="{x:.1f}" y="{top+plot_h+22}" text-anchor="middle" font-size="12">{tick}</text>')

    for k, idx in enumerate(draw_indices):
        curve = phi[idx]
        hue = int(360 * k / max(1, len(draw_indices)))
        points = " ".join(f"{x_to_px(wl):.1f},{y_to_px(v):.1f}" for wl, v in zip(wavelengths, curve))
        lines.append(f'<polyline points="{points}" fill="none" stroke="hsl({hue},70%,40%)" stroke-width="1.5" opacity="0.75"/>')

    lines.append(f'<text x="90" y="70" font-size="13">drawn curves: {len(draw_indices)} / {len(codes)}</text>')
    lines.append("</svg>")
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    p = load_params()
    make_output_dirs()
    geometry = load_geometry_library()
    material_table = load_material_table()

    mode = "full"
    if len(sys.argv) >= 2:
        mode = sys.argv[1].strip().lower()
    if mode not in ["quick", "preview", "full"]:
        raise RuntimeError("模式只能是 quick、preview 或 full")

    if mode == "quick":
        codes = p["SMOKE_CODES"]
        wavelengths = p["SMOKE_WAVELENGTHS_NM"]
        order = p["RCWA_ORDER_QUICK"]
        grid_n = p["GEOMETRY_GRID_QUICK"]
        npz_name = p["PHI_QUICK_NPZ"]
        csv_name = p["PHI_QUICK_CSV"]
        svg_name = p["PHI_QUICK_SVG"]
    elif mode == "preview":
        codes = p["PREVIEW_CODES"]
        wavelengths = p["WAVELENGTHS_NM"]
        order = p["RCWA_ORDER_QUICK"]
        grid_n = p["GEOMETRY_GRID_QUICK"]
        npz_name = p["PHI_PREVIEW_NPZ"]
        csv_name = p["PHI_PREVIEW_CSV"]
        svg_name = p["PHI_PREVIEW_SVG"]
    else:
        codes = geometry["codes"]
        wavelengths = p["WAVELENGTHS_NM"]
        order = p["RCWA_ORDER_FULL"]
        grid_n = p["GEOMETRY_GRID_FULL"]
        npz_name = p["PHI_NPZ"]
        csv_name = p["PHI_CSV"]
        svg_name = p["PHI_FULL_SVG"]

    code_count = len(codes)
    wl_count = len(wavelengths)
    from rcwa_common import rcwa_wavelength_nm
    actual_wavelengths = np.array([rcwa_wavelength_nm(float(wl)) for wl in wavelengths], dtype=float)
    t_s = np.zeros((code_count, wl_count), dtype=float)
    t_p = np.zeros((code_count, wl_count), dtype=float)
    t00 = np.zeros((code_count, wl_count), dtype=float)
    t_back = np.zeros((code_count, wl_count), dtype=float)
    phi = np.zeros((code_count, wl_count), dtype=float)
    slice_index = np.arange(int(p["TAPER_SLICE_COUNT"]), dtype=float)
    z_fraction = (slice_index + 0.5) / float(p["TAPER_SLICE_COUNT"])
    taper_slice_diameters_nm = p["HOLE_TOP_DIAMETER_NM"] + (
        p["HOLE_BOTTOM_DIAMETER_NM"] - p["HOLE_TOP_DIAMETER_NM"]
    ) * z_fraction

    print("=== 05 ToRCWA 建立 0 级 Phi 库 ===")
    print(f"模式 = {mode}")
    print(f"code 数量 = {code_count}")
    print(f"波长点数 = {wl_count}")
    print(f"RCWA order = {order}, geometry grid = {grid_n}×{grid_n}")
    print("透过率口径：0 级透射，算到半无限衬底侧。")
    print(f"几何模型：{p['GEOMETRY_MODEL']}")
    print(f"D_top={p['HOLE_TOP_DIAMETER_NM']:.1f} nm, D_bottom={p['HOLE_BOTTOM_DIAMETER_NM']:.1f} nm, 分层数={p['TAPER_SLICE_COUNT']}")

    for i, code in enumerate(codes):
        code_int = int(code)
        positions = geometry["hole_positions_nm"][code_int]
        hole_count = int(geometry["hole_counts"][code_int])
        print(f"[{i+1}/{code_count}] code={code_int}, 孔数={hole_count}")

        for j, wl in enumerate(wavelengths):
            material = material_table[float(wl)]
            one_s, one_p = calculate_t00_for_one_case(
                code=code_int,
                wavelength_nm=float(wl),
                material_row=material,
                positions_nm=positions,
                hole_count=hole_count,
                rcwa_order=order,
                grid_n=grid_n,
            )
            t_s[i, j] = one_s
            t_p[i, j] = one_p
            t00[i, j] = 0.5 * (one_s + one_p)
            t_back[i, j] = t00[i, j] * p["BACKSIDE_FACTOR"]
            phi[i, j] = t_back[i, j] * material["camera_QE"]

        # 每跑完一个 code 就保存一次，长时间运行中断后至少有最近结果。
        np.savez(
            ROOT / npz_name,
            codes=np.array(codes, dtype=int),
            wavelengths_nm=np.array(wavelengths, dtype=float),
            actual_rcwa_wavelengths_nm=actual_wavelengths,
            T00_s_into_substrate=t_s,
            T00_p_into_substrate=t_p,
            T00_into_substrate=t00,
            T00_after_back=t_back,
            Phi=phi,
            completed_code_count=i + 1,
            material_status="ASSUMED",
            geometry_model=p["GEOMETRY_MODEL"],
            hole_top_diameter_nm=p["HOLE_TOP_DIAMETER_NM"],
            hole_bottom_diameter_nm=p["HOLE_BOTTOM_DIAMETER_NM"],
            taper_slice_count=p["TAPER_SLICE_COUNT"],
            taper_slice_diameters_nm=taper_slice_diameters_nm,
            backside_factor=p["BACKSIDE_FACTOR"],
            rcwa_order=np.array(order, dtype=int),
            geometry_grid=grid_n,
        )

    if np.any(~np.isfinite(phi)) or np.any(phi < 0):
        raise RuntimeError("Phi 库里出现 NaN 或负数。")

    save_csv(ROOT / csv_name, codes, wavelengths, actual_wavelengths, t_s, t_p, t00, t_back, phi)
    save_phi_svg(ROOT / svg_name, codes, wavelengths, phi, f"Phi spectra ({mode})")
    print(f"已生成：{npz_name}")
    print(f"已生成：{csv_name}")
    print(f"已生成：{svg_name}")


if __name__ == "__main__":
    main()
