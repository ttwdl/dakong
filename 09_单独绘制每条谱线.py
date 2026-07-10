# -*- coding: utf-8 -*-
"""
09_单独绘制每条谱线.py

把 Phi 谱线“一条一张图”画出来。

用法：
    python 09_单独绘制每条谱线.py quick
    python 09_单独绘制每条谱线.py preview
    python 09_单独绘制每条谱线.py full
    python 09_单独绘制每条谱线.py selected

说明：
    quick/preview/full 从对应的 npz 里读取 Phi。
    selected 从 selected_25_filters.csv 里读取已经选出的 25 条 Phi。
"""

import csv
import sys
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rcwa_common import load_params, make_output_dirs, load_geometry_library


ROOT = Path(__file__).resolve().parent


def clean_output_dir(folder):
    """
    清理旧图片和索引。

    只删除目标文件夹里的本脚本输出，不动别的目录。
    """
    folder.mkdir(parents=True, exist_ok=True)
    for pattern in ["*.svg", "*.png", "*.csv", "index.html", "index.csv"]:
        for item in folder.glob(pattern):
            item.unlink()


def save_one_svg(filename, wavelengths, phi_curve, title):
    """保存单条谱线 SVG。"""
    width, height = 900, 520
    left, right, top, bottom = 70, 30, 45, 60
    plot_w = width - left - right
    plot_h = height - top - bottom
    wl_min, wl_max = float(wavelengths[0]), float(wavelengths[-1])
    y_max = max(0.01, float(np.max(phi_curve)) * 1.08)

    def x_to_px(wl):
        return left + (wl - wl_min) / (wl_max - wl_min) * plot_w

    def y_to_px(value):
        return top + (y_max - value) / y_max * plot_h

    points = " ".join(f"{x_to_px(wl):.1f},{y_to_px(v):.1f}" for wl, v in zip(wavelengths, phi_curve))
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="25" text-anchor="middle" font-size="18">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="black"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="black"/>',
        f'<text x="{width/2}" y="{height-15}" text-anchor="middle" font-size="14">wavelength (nm)</text>',
        f'<text x="18" y="{height/2}" text-anchor="middle" font-size="14" transform="rotate(-90 18 {height/2})">Phi</text>',
    ]

    for tick in [700, 750, 800, 850, 900, 950, 1000]:
        if wl_min <= tick <= wl_max:
            x = x_to_px(tick)
            lines.append(f'<text x="{x:.1f}" y="{top+plot_h+22}" text-anchor="middle" font-size="12">{tick}</text>')

    for value in np.linspace(0, y_max, 5):
        y = y_to_px(value)
        lines.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-size="12">{value:.2f}</text>')

    lines.append(f'<polyline points="{points}" fill="none" stroke="#1f77b4" stroke-width="2.5"/>')
    lines.append("</svg>")
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_one_png(filename, wavelengths, phi_curve, title):
    """保存单条谱线 PNG。"""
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


def save_structure_png(filename, grid, title):
    """
    保存结构图。

    白色表示不打孔；蓝色表示打孔。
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


def save_spectrum_csv(filename, wavelengths, phi_curve):
    """保存单条谱线数据 CSV。"""
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["wavelength_nm", "Phi"])
        for wl, value in zip(wavelengths, phi_curve):
            writer.writerow([f"{wl:.1f}", f"{value:.10f}"])


def write_index(folder, entries, title):
    """生成一个 index.html，方便浏览每张谱线图。"""
    lines = [
        "<!doctype html>",
        '<meta charset="utf-8">',
        f"<title>{title}</title>",
        f"<h1>{title}</h1>",
        "<ul>",
    ]
    for item in entries:
        lines.append(
            f'<li>{item["label"]}: '
            f'<a href="{item["spectrum_png"]}">spectrum png</a> | '
            f'<a href="{item["spectrum_svg"]}">svg</a> | '
            f'<a href="{item["structure_png"]}">structure</a> | '
            f'<a href="{item["spectrum_csv"]}">data csv</a></li>'
        )
    lines.extend(["</ul>"])
    with open(folder / "index.html", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    with open(folder / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "spectrum_png", "spectrum_svg", "structure_png", "spectrum_csv"])
        for item in entries:
            writer.writerow([
                item["code"],
                item["spectrum_png"],
                item["spectrum_svg"],
                item["structure_png"],
                item["spectrum_csv"],
            ])


def load_phi_from_npz(mode):
    p = load_params()
    if mode == "quick":
        filename = ROOT / p["PHI_QUICK_NPZ"]
        out_dir = ROOT / p["INDIVIDUAL_QUICK_DIR"]
    elif mode == "preview":
        filename = ROOT / p["PHI_PREVIEW_NPZ"]
        out_dir = ROOT / p["INDIVIDUAL_PREVIEW_DIR"]
    elif mode == "full":
        filename = ROOT / p["PHI_NPZ"]
        out_dir = ROOT / p["INDIVIDUAL_FULL_DIR"]
    else:
        raise RuntimeError("load_phi_from_npz 只支持 quick/preview/full")

    if not filename.exists():
        raise FileNotFoundError(f"缺少 {filename}")

    data = np.load(filename)
    codes = data["codes"]
    wavelengths = data["wavelengths_nm"]
    phi = data["Phi"]
    completed = int(data.get("completed_code_count", len(codes)))
    completed = min(completed, len(codes))

    return codes[:completed], wavelengths, phi[:completed], out_dir


def load_phi_from_selected():
    p = load_params()
    filename = ROOT / p["SELECTED_CSV"]
    if not filename.exists():
        raise FileNotFoundError("缺少 selected_25_filters.csv，请先完成选片。")

    rows = []
    with open(filename, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            rows.append(row)

    header_index = None
    for i, row in enumerate(rows):
        if row and row[0] == "filter_index":
            header_index = i
            break
    if header_index is None:
        raise RuntimeError("selected_25_filters.csv 格式不对。")

    header = rows[header_index]
    wavelengths = np.array([float(x.replace("phi_", "").replace("nm", "")) for x in header[3:]], dtype=float)
    codes = []
    curves = []
    for row in rows[header_index + 1:]:
        if not row:
            continue
        codes.append(int(row[1]))
        curves.append([float(x) for x in row[3:]])

    return np.array(codes, dtype=int), wavelengths, np.array(curves, dtype=float), ROOT / p["INDIVIDUAL_SELECTED_DIR"]


def main():
    make_output_dirs()
    mode = "preview"
    if len(sys.argv) >= 2:
        mode = sys.argv[1].strip().lower()

    if mode in ["quick", "preview", "full"]:
        codes, wavelengths, phi, out_dir = load_phi_from_npz(mode)
    elif mode == "selected":
        codes, wavelengths, phi, out_dir = load_phi_from_selected()
    else:
        raise RuntimeError("模式只能是 quick、preview、full 或 selected")

    clean_output_dir(out_dir)
    geometry = load_geometry_library()
    grids = geometry["grids"]

    entries = []
    for i, code in enumerate(codes):
        code_int = int(code)
        spectrum_svg = f"code_{code_int:04d}_spectrum.svg"
        spectrum_png = f"code_{code_int:04d}_spectrum.png"
        structure_png = f"code_{code_int:04d}_structure.png"
        spectrum_csv = f"code_{code_int:04d}_spectrum.csv"

        title = f"{mode} Phi spectrum, code={int(code)}"
        save_one_svg(out_dir / spectrum_svg, wavelengths, phi[i], title)
        save_one_png(out_dir / spectrum_png, wavelengths, phi[i], title)
        save_structure_png(out_dir / structure_png, grids[code_int], f"C4v structure, code={code_int}")
        save_spectrum_csv(out_dir / spectrum_csv, wavelengths, phi[i])
        entries.append({
            "label": f"code {code_int}",
            "code": code_int,
            "spectrum_png": spectrum_png,
            "spectrum_svg": spectrum_svg,
            "structure_png": structure_png,
            "spectrum_csv": spectrum_csv,
        })

    write_index(out_dir, entries, f"{mode} individual Phi spectra")

    print("=== 09 单独绘制每条谱线 ===")
    print(f"模式 = {mode}")
    print(f"输出目录：{out_dir}")
    print(f"谱线数量：{len(codes)}")
    print("已生成 index.html，可打开浏览。")


if __name__ == "__main__":
    main()
