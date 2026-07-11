# -*- coding: utf-8 -*-
"""
随机抽取少量 7x7 C4v 图案，完整计算 700-1000 nm 光谱。

这个脚本不修改 00_参数总表.py，也不覆盖 5x5 结果。默认使用可复现的
分层随机抽样，让抽到的图案覆盖从少孔到多孔的范围。每完成一个图案就保存
一次 NPZ，可以在中断后用同一参数继续运行。
"""

import argparse
import csv
import json
import math
import runpy
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rcwa_common import (
    calculate_t00_for_one_case,
    load_material_table,
    load_params,
    make_output_dirs,
    rcwa_wavelength_nm,
)


ROOT = Path(__file__).resolve().parent
GRID_SIZE = 7


def parse_args():
    parser = argparse.ArgumentParser(description="7x7 C4v random full-wavelength preview")
    parser.add_argument("--count", type=int, default=8, help="number of sampled patterns")
    parser.add_argument("--seed", type=int, default=20260710, help="reproducible random seed")
    parser.add_argument("--order", type=int, default=7, help="RCWA order in each direction")
    parser.add_argument("--geometry-grid", type=int, default=160, help="RCWA geometry raster size")
    parser.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    return parser.parse_args()


def load_geometry_helpers():
    candidates = sorted(ROOT.glob("02_*.py"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one 02_ geometry script, found: {candidates}")
    module = runpy.run_path(str(candidates[0]))
    return module["code_to_grid"], module["grid_to_positions_nm"]


def build_geometry_library(center_distance_nm):
    code_to_grid, grid_to_positions_nm = load_geometry_helpers()
    orbit_count = (GRID_SIZE + 1) * (GRID_SIZE + 3) // 8
    pattern_count = 1 << orbit_count
    grids = np.zeros((pattern_count, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    hole_counts = np.zeros(pattern_count, dtype=np.int32)
    positions = np.full((pattern_count, GRID_SIZE * GRID_SIZE, 2), np.nan, dtype=float)

    for code in range(pattern_count):
        grid = code_to_grid(code, GRID_SIZE)
        grids[code] = grid
        hole_counts[code] = int(grid.sum())
        positions[code] = grid_to_positions_nm(grid, center_distance_nm)
    return grids, hole_counts, positions


def stratified_random_codes(hole_counts, count, seed):
    if count < 2 or count > len(hole_counts):
        raise ValueError(f"count must be between 2 and {len(hole_counts)}")
    rng = np.random.default_rng(seed)
    ordered = np.argsort(hole_counts, kind="stable")
    groups = np.array_split(ordered, count)
    sampled = [int(rng.choice(group)) for group in groups]
    sampled.sort(key=lambda code: (int(hole_counts[code]), code))
    return np.array(sampled, dtype=int)


def effective_rank(matrix):
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    total = float(np.sum(singular_values))
    if total <= 0:
        return 0.0
    weights = singular_values / total
    weights = weights[weights > 0]
    return float(np.exp(-np.sum(weights * np.log(weights))))


def correlation_metrics(phi):
    corr = np.corrcoef(phi)
    upper = np.abs(corr[np.triu_indices(phi.shape[0], 1)])
    centered = phi - np.mean(phi, axis=1, keepdims=True)
    return {
        "mean_abs_r": float(np.mean(upper)),
        "median_abs_r": float(np.median(upper)),
        "max_abs_r": float(np.max(upper)),
        "effective_rank": effective_rank(phi),
        "centered_effective_rank": effective_rank(centered),
    }, corr


def save_checkpoint(filename, codes, wavelengths, actual_wavelengths, arrays, completed, metadata):
    np.savez(
        filename,
        codes=codes,
        wavelengths_nm=wavelengths,
        actual_rcwa_wavelengths_nm=actual_wavelengths,
        T00_s_into_substrate=arrays["t_s"],
        T00_p_into_substrate=arrays["t_p"],
        T00_into_substrate=arrays["t00"],
        T00_after_back=arrays["t_back"],
        Phi=arrays["phi"],
        completed_code_count=completed,
        metadata_json=json.dumps(metadata, ensure_ascii=False),
    )


def load_checkpoint(filename, codes, wavelengths, metadata):
    if not filename.exists():
        return None
    with np.load(filename) as data:
        if "metadata_json" not in data.files:
            return None
        old_meta = json.loads(str(data["metadata_json"]))
        if old_meta != metadata:
            return None
        if not np.array_equal(data["codes"], codes):
            return None
        if not np.array_equal(data["wavelengths_nm"], wavelengths):
            return None
        return {
            "completed": int(data["completed_code_count"]),
            "t_s": data["T00_s_into_substrate"].copy(),
            "t_p": data["T00_p_into_substrate"].copy(),
            "t00": data["T00_into_substrate"].copy(),
            "t_back": data["T00_after_back"].copy(),
            "phi": data["Phi"].copy(),
        }


def save_combined_plot(filename, wavelengths, curves, codes, hole_counts, normalized):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=170)
    for i, code in enumerate(codes):
        curve = curves[i]
        if normalized:
            curve = curve / max(float(np.mean(curve)), 1e-12)
        ax.plot(wavelengths, curve, linewidth=1.8, label=f"code {code}, holes {hole_counts[code]}")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("Phi / mean(Phi)" if normalized else "Phi")
    ax.set_title("7x7 stratified-random full-wavelength preview")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def save_correlation_plot(filename, corr, codes):
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=170)
    image = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    ax.set_xticks(range(len(codes)), labels=[str(code) for code in codes], rotation=45, ha="right")
    ax.set_yticks(range(len(codes)), labels=[str(code) for code in codes])
    ax.set_xlabel("code")
    ax.set_ylabel("code")
    ax.set_title("Pearson correlation of Phi curves")
    if len(codes) <= 12:
        for row in range(len(codes)):
            for col in range(len(codes)):
                color = "white" if abs(corr[row, col]) > 0.55 else "black"
                ax.text(col, row, f"{corr[row, col]:.2f}", ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(image, ax=ax, label="Pearson r")
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def save_structure_gallery(filename, grids, codes, hole_counts):
    cols = min(4, len(codes))
    rows = math.ceil(len(codes) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.0 * rows), dpi=170, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, code in zip(axes.flat, codes):
        ax.axis("on")
        ax.imshow(grids[code], cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"code {code}, holes {hole_counts[code]}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("7x7 sampled C4v structures")
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def save_metrics(filename, metrics, codes, hole_counts, phi):
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, f"{value:.8f}"])
        writer.writerow([])
        writer.writerow(["code", "hole_count", "mean_phi", "min_phi", "max_phi", "peak_to_peak", "visibility"])
        for code, curve in zip(codes, phi):
            curve_min = float(np.min(curve))
            curve_max = float(np.max(curve))
            visibility = (curve_max - curve_min) / max(curve_max + curve_min, 1e-12)
            writer.writerow([
                int(code),
                int(hole_counts[code]),
                f"{np.mean(curve):.8f}",
                f"{curve_min:.8f}",
                f"{curve_max:.8f}",
                f"{curve_max - curve_min:.8f}",
                f"{visibility:.8f}",
            ])


def save_long_csv(filename, codes, wavelengths, actual_wavelengths, hole_counts, arrays):
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "code", "hole_count", "wavelength_nm", "actual_rcwa_wavelength_nm",
            "T00_s", "T00_p", "T00_mean", "T00_after_back", "Phi",
        ])
        for i, code in enumerate(codes):
            for j, wavelength in enumerate(wavelengths):
                writer.writerow([
                    int(code), int(hole_counts[code]), float(wavelength), float(actual_wavelengths[j]),
                    arrays["t_s"][i, j], arrays["t_p"][i, j], arrays["t00"][i, j],
                    arrays["t_back"][i, j], arrays["phi"][i, j],
                ])


def main():
    args = parse_args()
    p = load_params()
    make_output_dirs()
    material_table = load_material_table()
    grids, hole_counts, positions = build_geometry_library(p["CENTER_DISTANCE_NM"])
    codes = stratified_random_codes(hole_counts, args.count, args.seed)
    wavelengths = np.asarray(p["WAVELENGTHS_NM"], dtype=float)
    period_nm = GRID_SIZE * float(p["CENTER_DISTANCE_NM"])
    actual_wavelengths = np.array([
        rcwa_wavelength_nm(wavelength, period_nm=period_nm) for wavelength in wavelengths
    ])
    order = [args.order, args.order]
    tag = f"7x7_random_n{args.count:02d}_seed{args.seed}_order{args.order}_grid{args.geometry_grid}"
    out_dir = ROOT / "results" / "03_rcwa" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = out_dir / "preview_checkpoint.npz"
    metadata = {
        "grid_size": GRID_SIZE,
        "period_nm": period_nm,
        "center_distance_nm": float(p["CENTER_DISTANCE_NM"]),
        "hole_top_diameter_nm": float(p["HOLE_TOP_DIAMETER_NM"]),
        "hole_bottom_diameter_nm": float(p["HOLE_BOTTOM_DIAMETER_NM"]),
        "hole_depth_nm": float(p["HOLE_DEPTH_NM"]),
        "film_thickness_nm": float(p["FILM_THICKNESS_NM"]),
        "taper_slice_count": int(p["TAPER_SLICE_COUNT"]),
        "backside_factor": float(p["BACKSIDE_FACTOR"]),
        "seed": int(args.seed),
        "count": int(args.count),
        "rcwa_order": order,
        "geometry_grid": int(args.geometry_grid),
    }

    shape = (len(codes), len(wavelengths))
    arrays = {name: np.full(shape, np.nan, dtype=float) for name in ["t_s", "t_p", "t00", "t_back", "phi"]}
    resume_from = 0
    if not args.fresh:
        checkpoint = load_checkpoint(checkpoint_file, codes, wavelengths, metadata)
        if checkpoint is not None:
            resume_from = max(0, min(int(checkpoint.pop("completed")), len(codes)))
            arrays.update(checkpoint)

    print("=== 7x7 random full-wavelength preview ===")
    print(f"codes = {codes.tolist()}")
    print(f"hole counts = {[int(hole_counts[code]) for code in codes]}")
    print(f"period = {period_nm:.1f} nm, wavelengths = {len(wavelengths)} points")
    print(f"RCWA order = {order}, geometry grid = {args.geometry_grid}x{args.geometry_grid}")
    print(f"output = {out_dir}")
    if resume_from:
        print(f"resume from {resume_from}/{len(codes)} completed patterns")

    start = time.time()
    for i in range(resume_from, len(codes)):
        code = int(codes[i])
        one_start = time.time()
        print(f"[{i + 1}/{len(codes)}] code={code}, holes={int(hole_counts[code])}")
        for j, wavelength in enumerate(wavelengths):
            t_s, t_p = calculate_t00_for_one_case(
                code=code,
                wavelength_nm=float(wavelength),
                material_row=material_table[float(wavelength)],
                positions_nm=positions[code],
                hole_count=int(hole_counts[code]),
                rcwa_order=order,
                grid_n=args.geometry_grid,
                period_nm=period_nm,
            )
            arrays["t_s"][i, j] = t_s
            arrays["t_p"][i, j] = t_p
            arrays["t00"][i, j] = 0.5 * (t_s + t_p)
            arrays["t_back"][i, j] = arrays["t00"][i, j] * p["BACKSIDE_FACTOR"]
            arrays["phi"][i, j] = arrays["t_back"][i, j] * material_table[float(wavelength)]["camera_QE"]
        save_checkpoint(checkpoint_file, codes, wavelengths, actual_wavelengths, arrays, i + 1, metadata)
        print(f"completed in {time.time() - one_start:.1f} s")

    if not all(np.all(np.isfinite(array)) for array in arrays.values()):
        raise RuntimeError("Preview contains unfinished or non-finite values")

    metrics, corr = correlation_metrics(arrays["phi"])
    cross_code_cv = np.std(arrays["phi"], axis=0) / np.maximum(np.mean(arrays["phi"], axis=0), 1e-12)
    metrics["median_cross_code_cv"] = float(np.median(cross_code_cv))
    metrics["max_cross_code_cv"] = float(np.max(cross_code_cv))
    metrics["mean_phi"] = float(np.mean(arrays["phi"]))

    save_long_csv(out_dir / "preview_spectra.csv", codes, wavelengths, actual_wavelengths, hole_counts, arrays)
    save_metrics(out_dir / "preview_metrics.csv", metrics, codes, hole_counts, arrays["phi"])
    save_combined_plot(out_dir / "phi_absolute.png", wavelengths, arrays["phi"], codes, hole_counts, normalized=False)
    save_combined_plot(out_dir / "phi_normalized.png", wavelengths, arrays["phi"], codes, hole_counts, normalized=True)
    save_correlation_plot(out_dir / "phi_correlation.png", corr, codes)
    save_structure_gallery(out_dir / "structures.png", grids, codes, hole_counts)

    print("metrics:")
    for key, value in metrics.items():
        print(f"  {key} = {value:.6f}")
    print(f"total elapsed = {time.time() - start:.1f} s")
    print(f"open: {out_dir / 'phi_absolute.png'}")
    print(f"open: {out_dir / 'phi_normalized.png'}")
    print(f"open: {out_dir / 'phi_correlation.png'}")


if __name__ == "__main__":
    main()
