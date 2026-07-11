# -*- coding: utf-8 -*-
"""Screen four 5x5 SOS geometries after RCWA numerical settings are decided."""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from diagnostics_common import (
    DIAGNOSTICS_ROOT,
    ROOT,
    d_optimal_residual_codes,
    ensure_diagnostics_dir,
    geometry_positions,
    hole_count_regression,
    load_current_library,
    matrix_metrics,
    provisional_sos_material_row,
    read_json,
    write_json,
    write_rows,
)
from rcwa_common import calculate_t00_for_one_case, rcwa_wavelength_nm


DECISION_FILE = DIAGNOSTICS_ROOT / "numerical_decision.json"

GEOMETRIES = [
    {"name": "baseline", "pitch_nm": 300.0, "top_diameter_nm": 200.0, "tau": 0.0, "depth_nm": 300.0, "film_nm": 600.0},
    {"name": "tau06", "pitch_nm": 300.0, "top_diameter_nm": 200.0, "tau": 0.6, "depth_nm": 300.0, "film_nm": 600.0},
    {"name": "manufacturable", "pitch_nm": 500.0, "top_diameter_nm": 300.0, "tau": 0.6, "depth_nm": 300.0, "film_nm": 600.0},
    {"name": "deep", "pitch_nm": 500.0, "top_diameter_nm": 300.0, "tau": 0.6, "depth_nm": 450.0, "film_nm": 600.0},
]


def parse_args():
    parser = argparse.ArgumentParser(description="5x5 provisional SOS geometry screen")
    parser.add_argument("--fresh", action="store_true", help="ignore geometry checkpoints")
    parser.add_argument("--max-codes", type=int, default=8, help="D-optimal representative code count")
    parser.add_argument(
        "--allow-unvalidated-screen",
        action="store_true",
        help="run provisionally even when COMSOL/Lumerical validation has not passed",
    )
    return parser.parse_args()


def checkpoint_matches(data, codes, wavelengths, metadata):
    if "metadata_json" not in data.files:
        return False
    return (
        json.loads(str(data["metadata_json"])) == metadata
        and np.array_equal(data["codes"], codes)
        and np.array_equal(data["wavelengths_nm"], wavelengths)
    )


def run_one_geometry(config, codes, grids, hole_counts, wavelengths, order, grid_n, backside_factor, fresh):
    out_dir = ensure_diagnostics_dir("geometry", config["name"])
    checkpoint = out_dir / "screen_checkpoint.npz"
    period_nm = 5.0 * config["pitch_nm"]
    bottom_diameter_nm = config["top_diameter_nm"] * config["tau"]
    metadata = {
        **config,
        "bottom_diameter_nm": bottom_diameter_nm,
        "period_nm": period_nm,
        "order": order,
        "geometry_grid": grid_n,
        "material": "PROVISIONAL_SOS_ISOTROPIC_SCREEN",
        "sapphire_model": "ordinary_index_scalar; tensor validation deferred to COMSOL/FDTD",
    }
    shape = (len(codes), len(wavelengths))
    arrays = {name: np.full(shape, np.nan, dtype=float) for name in ["t_s", "t_p", "t00", "phi"]}
    completed = 0
    if checkpoint.exists() and not fresh:
        with np.load(checkpoint) as data:
            if checkpoint_matches(data, codes, wavelengths, metadata):
                completed = int(data["completed_code_count"])
                for name in arrays:
                    arrays[name] = data[name].copy()
    positions = {int(code): geometry_positions(grids[code], config["pitch_nm"]) for code in codes}
    actual_wavelengths = np.array([rcwa_wavelength_nm(wavelength, period_nm=period_nm) for wavelength in wavelengths])

    print(f"geometry={config['name']} period={period_nm:.1f} nm resume={completed}/{len(codes)}")
    for i in range(completed, len(codes)):
        code = int(codes[i])
        started = time.time()
        for j, wavelength in enumerate(wavelengths):
            material = provisional_sos_material_row(wavelength)
            t_s, t_p = calculate_t00_for_one_case(
                code=code,
                wavelength_nm=float(wavelength),
                material_row=material,
                positions_nm=positions[code],
                hole_count=int(hole_counts[code]),
                rcwa_order=[order, order],
                grid_n=grid_n,
                period_nm=period_nm,
                hole_top_diameter_nm=config["top_diameter_nm"],
                hole_bottom_diameter_nm=bottom_diameter_nm,
                hole_depth_nm=config["depth_nm"],
                film_thickness_nm=config["film_nm"],
            )
            arrays["t_s"][i, j] = t_s
            arrays["t_p"][i, j] = t_p
            arrays["t00"][i, j] = 0.5 * (t_s + t_p)
            arrays["phi"][i, j] = arrays["t00"][i, j] * backside_factor * material["camera_QE"]
        np.savez(
            checkpoint,
            codes=codes,
            wavelengths_nm=wavelengths,
            actual_rcwa_wavelengths_nm=actual_wavelengths,
            completed_code_count=i + 1,
            metadata_json=json.dumps(metadata, ensure_ascii=False),
            **arrays,
        )
        print(f"  code={code} holes={int(hole_counts[code])} completed in {time.time() - started:.1f}s")

    regression, residual, *_ = hole_count_regression(arrays["t00"], hole_counts[codes])
    flat_input_noise = np.sqrt(np.maximum(np.mean(arrays["phi"], axis=1, keepdims=True), 1e-8))
    noise_weighted_phi = arrays["phi"] / flat_input_noise
    metrics = {
        "name": config["name"],
        "mean_phi": float(np.mean(arrays["phi"])),
        "T00": matrix_metrics(arrays["t00"]),
        "Phi": matrix_metrics(arrays["phi"]),
        "noise_weighted_Phi": matrix_metrics(noise_weighted_phi),
        "hole_count_regression": regression,
        "period_nm": period_nm,
        "gap_nm": config["pitch_nm"] - config["top_diameter_nm"],
        "p_times_na_nm": period_nm * 0.25,
        "metadata": metadata,
    }
    write_json(out_dir / "screen_metrics.json", metrics)

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=170)
    for code, curve in zip(codes, arrays["phi"]):
        ax.plot(wavelengths, curve, linewidth=1.5, label=f"code {int(code)}")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("provisional SOS Phi")
    ax.set_title(f"SOS geometry screen: {config['name']}")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "phi_curves.png")
    plt.close(fig)
    return metrics


def main():
    args = parse_args()
    commercial_status_file = DIAGNOSTICS_ROOT / "cross_solver" / "validation_status.json"
    commercial_status = read_json(commercial_status_file, {})
    if not commercial_status.get("passed") and not args.allow_unvalidated_screen:
        print(
            "BLOCKED: "
            "SOS geometry screening is gated by COMSOL + Lumerical validation. "
            "Configure both solvers and run the cross-solver stage first, or use "
            "--allow-unvalidated-screen for an explicitly provisional run."
        )
        return 2
    decision = read_json(DECISION_FILE, {})
    order = int(decision.get("production_order", 15))
    grid_n = int(decision.get("production_grid", 240))
    wavelength_step = float(decision.get("production_wavelength_step_nm", 5.0))
    wavelengths = np.arange(700.0, 1000.0 + 0.01, wavelength_step)
    p, phi_data, geometry = load_current_library()[:3]
    current_codes = np.asarray(phi_data["codes"], dtype=int)
    current_t = np.asarray(phi_data["T00_into_substrate"], dtype=float)
    grids = np.asarray(geometry["grids"], dtype=np.uint8)
    hole_counts = np.asarray(geometry["hole_counts"], dtype=int)
    _, residual, *_ = hole_count_regression(current_t, hole_counts[current_codes])
    codes = d_optimal_residual_codes(current_codes, residual, count=args.max_codes)

    out_dir = ensure_diagnostics_dir("geometry")
    write_json(out_dir / "screen_manifest.json", {
        "codes": [int(code) for code in codes],
        "order": order,
        "grid": grid_n,
        "wavelength_step_nm": wavelength_step,
        "material_status": "PROVISIONAL SOS; replace with purchased-lot ellipsometry",
        "geometries": GEOMETRIES,
    })
    results = [
        run_one_geometry(config, codes, grids, hole_counts, wavelengths, order, grid_n, p["BACKSIDE_FACTOR"], args.fresh)
        for config in GEOMETRIES
    ]
    baseline = results[0]
    baseline_residual = baseline["hole_count_regression"]["residual_rms"]
    baseline_erank = baseline["noise_weighted_Phi"]["effective_rank"]
    summary_rows = []
    for result in results:
        residual_ratio = result["hole_count_regression"]["residual_rms"] / max(baseline_residual, 1e-12)
        erank_ratio = result["noise_weighted_Phi"]["effective_rank"] / max(baseline_erank, 1e-12)
        passed = (
            result["mean_phi"] > 0.15
            and residual_ratio >= 2.0
            and erank_ratio >= 1.5
            and result["p_times_na_nm"] < 700.0
            and result["gap_nm"] >= 200.0
        )
        summary_rows.append({
            "name": result["name"], "mean_phi": result["mean_phi"],
            "residual_rms": result["hole_count_regression"]["residual_rms"],
            "residual_ratio": residual_ratio,
            "noise_weighted_erank": result["noise_weighted_Phi"]["effective_rank"],
            "erank_ratio": erank_ratio, "mean_abs_r": result["Phi"]["mean_abs_r"],
            "gap_nm": result["gap_nm"], "p_times_na_nm": result["p_times_na_nm"], "passed": passed,
        })
    write_rows(out_dir / "geometry_summary.csv", list(summary_rows[0]), summary_rows)
    eligible = [row for row in summary_rows if row["passed"]]
    winner = max(eligible, key=lambda row: (row["noise_weighted_erank"], row["residual_rms"])) if eligible else None
    write_json(out_dir / "geometry_decision.json", {
        "winner": winner,
        "full_64_library_authorized": winner is not None,
        "rows": summary_rows,
        "warning": "Screen uses provisional isotropic SOS constants; commercial-solver tensor validation remains mandatory.",
    })
    print(json.dumps({"winner": winner, "rows": summary_rows}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
