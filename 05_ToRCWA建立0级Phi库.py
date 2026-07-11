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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rcwa_common import load_params, load_geometry_library, load_material_table, calculate_t00_for_one_case, make_output_dirs


ROOT = Path(__file__).resolve().parent

# 后台运行时，stdout 常常会缓冲。
# 打开行缓冲后，日志文件能更快看到“正在算第几个 code”。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def save_csv(filename, codes, wavelengths, actual_wavelengths, t_s, t_p, t00, t_back, phi, stabilized_mask):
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
            "numerically_stabilized",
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
                    bool(stabilized_mask[i, j]),
                ])


def save_phi_svg(filename, codes, wavelengths, phi, title):
    """
    把 Phi 谱线画成 SVG。

    quick 模式只有 4 条线，full 模式全库曲线会太密；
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


def individual_dir_for_mode(p, mode):
    """根据运行模式选择“单条谱线 PNG”输出目录。"""
    if mode == "quick":
        return ROOT / p["INDIVIDUAL_QUICK_DIR"]
    if mode == "preview":
        return ROOT / p["INDIVIDUAL_PREVIEW_DIR"]
    if mode == "full":
        return ROOT / p["INDIVIDUAL_FULL_DIR"]
    raise RuntimeError("未知模式")


def clean_individual_dir_if_starting_over(folder, resume_from):
    """
    如果是从头跑，就清空旧的单条 PNG/CSV。

    如果是断点续跑，就不清空，因为前面已经算完的 code 图片还要保留。
    """
    folder.mkdir(parents=True, exist_ok=True)
    if resume_from > 0:
        return
    for pattern in ["*.png", "*.svg", "*.csv", "index.html", "index.csv"]:
        for item in folder.glob(pattern):
            item.unlink()


def save_one_running_spectrum_png(filename, wavelengths, phi_curve, title):
    """边跑边保存一条 Phi 谱线 PNG。"""
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=160)
    ax.plot(wavelengths, phi_curve, color="#1f77b4", linewidth=2.0)
    ax.set_title(title)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("Phi")
    ax.grid(True, alpha=0.28)
    ax.set_xlim(float(wavelengths[0]), float(wavelengths[-1]))
    ax.set_ylim(0, max(0.01, float(np.max(phi_curve)) * 1.08))
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def save_one_running_structure_png(filename, grid, title):
    """
    边跑边保存结构 PNG。

    蓝色表示这个格点打孔，白色表示不打孔。
    """
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=160)
    grid_size = grid.shape[0]
    center = grid_size // 2
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xticks(range(grid_size))
    ax.set_yticks(range(grid_size))
    ax.set_xticklabels(range(-center, center + 1))
    ax.set_yticklabels(range(center, -center - 1, -1))
    ax.set_xlabel("x grid")
    ax.set_ylabel("y grid")
    ax.grid(which="major", color="black", linewidth=0.6, alpha=0.35)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def save_one_running_spectrum_csv(filename, wavelengths, phi_curve):
    """边跑边保存一条谱线数据 CSV。"""
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["wavelength_nm", "Phi"])
        for wl, value in zip(wavelengths, phi_curve):
            writer.writerow([f"{wl:.1f}", f"{value:.10f}"])


def write_running_index(folder, entries, title):
    """
    更新 index.csv 和 index.html。

    index.csv 用来建立对应关系：
        code -> 谱线 PNG -> 结构 PNG -> 谱线 CSV
    """
    with open(folder / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "spectrum_png", "structure_png", "spectrum_csv"])
        for item in entries:
            writer.writerow([item["code"], item["spectrum_png"], item["structure_png"], item["spectrum_csv"]])

    lines = [
        "<!doctype html>",
        '<meta charset="utf-8">',
        f"<title>{title}</title>",
        f"<h1>{title}</h1>",
        "<ul>",
    ]
    for item in entries:
        lines.append(
            f'<li>code {item["code"]}: '
            f'<a href="{item["spectrum_png"]}">spectrum png</a> | '
            f'<a href="{item["structure_png"]}">structure png</a> | '
            f'<a href="{item["spectrum_csv"]}">data csv</a></li>'
        )
    lines.extend(["</ul>"])
    with open(folder / "index.html", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_one_running_output(folder, mode, code_int, wavelengths, phi_curve, grid):
    """每完成一个 code，就立刻输出这一条的 PNG、结构图和 CSV。"""
    spectrum_png = f"code_{code_int:04d}_spectrum.png"
    structure_png = f"code_{code_int:04d}_structure.png"
    spectrum_csv = f"code_{code_int:04d}_spectrum.csv"

    save_one_running_spectrum_png(
        folder / spectrum_png,
        wavelengths,
        phi_curve,
        f"{mode} Phi spectrum, code={code_int}",
    )
    save_one_running_structure_png(
        folder / structure_png,
        grid,
        f"C4v tapered structure, code={code_int}",
    )
    save_one_running_spectrum_csv(folder / spectrum_csv, wavelengths, phi_curve)

    return {
        "code": code_int,
        "spectrum_png": spectrum_png,
        "structure_png": structure_png,
        "spectrum_csv": spectrum_csv,
    }


def load_resume_if_possible(filename, mode, codes, wavelengths, order, grid_n, p):
    """
    尝试读取 full 模式的断点文件。

    为什么只给 full 做断点续跑：
        quick/preview 很快，重跑成本低；
        full 是全库 code × 61 个波长，锥形孔又有多层，重跑成本很高。

    只有当关键参数完全一致时才续跑：
        code 顺序一致；
        波长一致；
        锥形孔上口/底部直径一致；
        锥形孔分层数一致；
        RCWA 阶数和网格一致。
    """
    if mode != "full":
        return None
    if not filename.exists():
        return None

    data = np.load(filename)
    try:
        required_keys = [
            "codes",
            "wavelengths_nm",
            "T00_s_into_substrate",
            "T00_p_into_substrate",
            "T00_into_substrate",
            "T00_after_back",
            "Phi",
            "completed_code_count",
            "geometry_model",
            "hole_top_diameter_nm",
            "hole_bottom_diameter_nm",
            "taper_slice_count",
            "rcwa_order",
            "geometry_grid",
            "grid_size",
            "center_distance_nm",
            "period_nm",
        ]
        if not all(key in data.files for key in required_keys):
            print("已有 full npz 缺少新版本元数据，不续跑，重新计算。")
            return None

        same_codes = np.array_equal(data["codes"], np.array(codes, dtype=int))
        same_wavelengths = np.allclose(data["wavelengths_nm"], np.array(wavelengths, dtype=float))
        same_model = str(data["geometry_model"]) == p["GEOMETRY_MODEL"]
        same_top = abs(float(data["hole_top_diameter_nm"]) - p["HOLE_TOP_DIAMETER_NM"]) < 1e-9
        same_bottom = abs(float(data["hole_bottom_diameter_nm"]) - p["HOLE_BOTTOM_DIAMETER_NM"]) < 1e-9
        same_slice = int(data["taper_slice_count"]) == int(p["TAPER_SLICE_COUNT"])
        same_order = np.array_equal(data["rcwa_order"], np.array(order, dtype=int))
        same_grid = int(data["geometry_grid"]) == int(grid_n)
        same_grid_size = int(data["grid_size"]) == int(p["GRID_SIZE"])
        same_spacing = abs(float(data["center_distance_nm"]) - p["CENTER_DISTANCE_NM"]) < 1e-9
        same_period = abs(float(data["period_nm"]) - p["derived_params"]()["period_nm"]) < 1e-9

        if not all([
            same_codes,
            same_wavelengths,
            same_model,
            same_top,
            same_bottom,
            same_slice,
            same_order,
            same_grid,
            same_grid_size,
            same_spacing,
            same_period,
        ]):
            print("已有 full npz 的参数和当前参数不一致，不续跑，重新计算。")
            return None

        completed = int(data["completed_code_count"])
        completed = max(0, min(completed, len(codes)))
        if completed <= 0:
            return None

        return {
            "completed": completed,
            "T00_s_into_substrate": data["T00_s_into_substrate"].copy(),
            "T00_p_into_substrate": data["T00_p_into_substrate"].copy(),
            "T00_into_substrate": data["T00_into_substrate"].copy(),
            "T00_after_back": data["T00_after_back"].copy(),
            "Phi": data["Phi"].copy(),
            "stabilized_mask": (
                data["stabilized_mask"].copy()
                if "stabilized_mask" in data.files
                else np.zeros_like(data["Phi"], dtype=bool)
            ),
        }
    finally:
        data.close()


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
    stabilized_mask = np.zeros((code_count, wl_count), dtype=bool)
    slice_index = np.arange(int(p["TAPER_SLICE_COUNT"]), dtype=float)
    z_fraction = (slice_index + 0.5) / float(p["TAPER_SLICE_COUNT"])
    taper_slice_diameters_nm = p["HOLE_TOP_DIAMETER_NM"] + (
        p["HOLE_BOTTOM_DIAMETER_NM"] - p["HOLE_TOP_DIAMETER_NM"]
    ) * z_fraction
    resume_from = 0

    resume_data = load_resume_if_possible(ROOT / npz_name, mode, codes, wavelengths, order, grid_n, p)
    if resume_data is not None:
        resume_from = int(resume_data["completed"])
        t_s = resume_data["T00_s_into_substrate"]
        t_p = resume_data["T00_p_into_substrate"]
        t00 = resume_data["T00_into_substrate"]
        t_back = resume_data["T00_after_back"]
        phi = resume_data["Phi"]
        stabilized_mask = resume_data["stabilized_mask"]
    individual_dir = individual_dir_for_mode(p, mode)
    clean_individual_dir_if_starting_over(individual_dir, resume_from)
    individual_entries = []
    if resume_from > 0:
        for old_i in range(resume_from):
            old_code = int(codes[old_i])
            entry = save_one_running_output(
                individual_dir,
                mode,
                old_code,
                wavelengths,
                phi[old_i],
                geometry["grids"][old_code],
            )
            individual_entries.append(entry)
        write_running_index(individual_dir, individual_entries, f"{mode} individual Phi spectra")

    print("=== 05 ToRCWA 建立 0 级 Phi 库 ===")
    print(f"模式 = {mode}")
    print(f"code 数量 = {code_count}")
    print(f"波长点数 = {wl_count}")
    print(f"RCWA order = {order}, geometry grid = {grid_n}×{grid_n}")
    print("透过率口径：0 级透射，算到半无限衬底侧。")
    print(f"几何模型：{p['GEOMETRY_MODEL']}")
    print(f"D_top={p['HOLE_TOP_DIAMETER_NM']:.1f} nm, D_bottom={p['HOLE_BOTTOM_DIAMETER_NM']:.1f} nm, 分层数={p['TAPER_SLICE_COUNT']}")
    print(f"单条 PNG 边跑边输出到：{individual_dir}")
    if resume_from > 0:
        print(f"检测到同参数断点文件，已完成 {resume_from}/{code_count}，从下一个 code 继续。")

    for i in range(resume_from, code_count):
        code = codes[i]
        code_int = int(code)
        positions = geometry["hole_positions_nm"][code_int]
        hole_count = int(geometry["hole_counts"][code_int])
        print(f"[{i+1}/{code_count}] code={code_int}, 孔数={hole_count}")

        for j, wl in enumerate(wavelengths):
            material = material_table[float(wl)]
            details = calculate_t00_for_one_case(
                code=code_int,
                wavelength_nm=float(wl),
                material_row=material,
                positions_nm=positions,
                hole_count=hole_count,
                rcwa_order=order,
                grid_n=grid_n,
                return_details=True,
            )
            one_s, one_p = details["T_s"], details["T_p"]
            stabilized_mask[i, j] = bool(details["stabilized"])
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
            stabilized_mask=stabilized_mask,
            completed_code_count=i + 1,
            material_status=str(material["data_status"]),
            geometry_model=p["GEOMETRY_MODEL"],
            hole_top_diameter_nm=p["HOLE_TOP_DIAMETER_NM"],
            hole_bottom_diameter_nm=p["HOLE_BOTTOM_DIAMETER_NM"],
            taper_slice_count=p["TAPER_SLICE_COUNT"],
            taper_slice_diameters_nm=taper_slice_diameters_nm,
            backside_factor=p["BACKSIDE_FACTOR"],
            rcwa_order=np.array(order, dtype=int),
            geometry_grid=grid_n,
            grid_size=int(p["GRID_SIZE"]),
            center_distance_nm=p["CENTER_DISTANCE_NM"],
            period_nm=p["derived_params"]()["period_nm"],
        )
        entry = save_one_running_output(
            individual_dir,
            mode,
            code_int,
            wavelengths,
            phi[i],
            geometry["grids"][code_int],
        )
        if i < len(individual_entries):
            individual_entries[i] = entry
        else:
            individual_entries.append(entry)
        write_running_index(individual_dir, individual_entries, f"{mode} individual Phi spectra")
        print(f"已输出单条 PNG：{individual_dir / entry['spectrum_png']}")

    if np.any(~np.isfinite(phi)) or np.any(phi < 0):
        raise RuntimeError("Phi 库里出现 NaN 或负数。")

    save_csv(ROOT / csv_name, codes, wavelengths, actual_wavelengths, t_s, t_p, t00, t_back, phi, stabilized_mask)
    save_phi_svg(ROOT / svg_name, codes, wavelengths, phi, f"Phi spectra ({mode})")
    print(f"已生成：{npz_name}")
    print(f"已生成：{csv_name}")
    print(f"已生成：{svg_name}")
    print(f"数值稳定化点数：{int(np.count_nonzero(stabilized_mask))}")


if __name__ == "__main__":
    main()
