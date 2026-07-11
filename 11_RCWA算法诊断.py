# -*- coding: utf-8 -*-
"""Unified RCWA diagnostics: metrics, order, grid, spectrum, solvers, geometry."""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from diagnostics_common import (
    DIAGNOSTICS_ROOT,
    ROOT,
    choose_diagnostic_pairs,
    current_material_row,
    effective_rank,
    ensure_diagnostics_dir,
    hole_count_regression,
    load_current_library,
    matrix_metrics,
    model_signature,
    normal_incidence_tmm_transmission,
    read_json,
    read_rows,
    write_json,
    write_rows,
)
from rcwa_common import calculate_t00_for_one_case, load_params


ORDER_VALUES = [7, 9, 11, 13, 15]
GRID_VALUES = [160, 200, 240]
TEST_WAVELENGTHS_NM = [740.0, 825.0, 850.0, 870.0, 950.0]
UPPER_ORDER_VALUES = [13, 15, 17]
UPPER_GRID_VALUES = [200, 240, 280]
UPPER_TEST_WAVELENGTHS_NM = [740.0, 825.0, 850.0, 865.0, 870.0, 950.0]
DECISION_FILE = DIAGNOSTICS_ROOT / "numerical_decision.json"

SCAN_FIELDS = [
    "scan_type", "setting", "code", "hole_count", "wavelength_nm",
    "actual_wavelength_nm", "T_s", "T_p", "T_mean", "s_amp_real", "s_amp_imag",
    "p_amp_real", "p_amp_imag", "tmm_T", "tmm_abs_error", "elapsed_seconds",
    "numerically_stabilized",
]


def parse_args():
    parser = argparse.ArgumentParser(description="RCWA numerical and physical diagnostic pipeline")
    parser.add_argument(
        "stage",
        nargs="?",
        default="upper",
        choices=["metrics", "order", "grid", "upper", "spectral", "cross-solver", "geometry", "all"],
        help="diagnostic stage to run; direct execution defaults to upper",
    )
    parser.add_argument("--fresh", action="store_true", help="discard checkpoints for the selected stage")
    parser.add_argument("--skip-commercial-run", action="store_true", help="prepare manifests without launching commercial solvers")
    return parser.parse_args()


def library_context():
    p, phi_data, geometry = load_current_library()
    codes = np.asarray(phi_data["codes"], dtype=int)
    grids = np.asarray(geometry["grids"], dtype=np.uint8)
    counts = np.asarray(geometry["hole_counts"], dtype=int)[codes]
    t00 = np.asarray(phi_data["T00_into_substrate"], dtype=float)
    phi = np.asarray(phi_data["Phi"], dtype=float)
    return p, phi_data, geometry, codes, grids, counts, t00, phi


def run_metrics():
    out_dir = ensure_diagnostics_dir("metrics")
    p, phi_data, geometry, codes, grids, counts, t00, phi = library_context()
    t_regression, t_residual, *_ = hole_count_regression(t00, counts)
    phi_regression, phi_residual, *_ = hole_count_regression(phi, counts)

    flat_input_noise = np.sqrt(np.maximum(np.mean(phi, axis=1, keepdims=True), 1e-8))
    noise_weighted_phi = phi / flat_input_noise
    payload = {
        "source": str(p["PHI_NPZ"]),
        "code_count": int(len(codes)),
        "wavelength_count": int(phi.shape[1]),
        "T00": matrix_metrics(t00),
        "Phi": matrix_metrics(phi),
        "Phi_flat_input_shot_noise_weighted": matrix_metrics(noise_weighted_phi),
        "T00_hole_count_regression": t_regression,
        "Phi_hole_count_regression": phi_regression,
    }
    write_json(out_dir / "library_metrics.json", payload)

    rows = []
    for group, metrics in payload.items():
        if isinstance(metrics, dict):
            for key, value in metrics.items():
                rows.append({"group": group, "metric": key, "value": value})
    write_rows(out_dir / "library_metrics.csv", ["group", "metric", "value"], rows)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=170)
    for label, matrix in [
        ("T00", t00),
        ("T00 after hole-count regression", t_residual),
        ("Phi", phi),
        ("Phi after hole-count regression", phi_residual),
    ]:
        singular = np.linalg.svd(matrix, compute_uv=False)
        ax.semilogy(range(1, len(singular) + 1), singular / singular[0], marker="o", markersize=3, label=label)
    ax.set_xlabel("singular-value index")
    ax.set_ylabel("normalized singular value")
    ax.set_title("Current 5x5 library singular values")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "singular_values.png")
    plt.close(fig)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def scan_rows_index(rows, setting_name):
    result = {}
    for row in rows:
        result[(int(row[setting_name]), float(row["wavelength_nm"]), int(row["code"]))] = row
    return result


def calculate_scan_case(p, geometry, code, wavelength_nm, order, grid_n, device_name=None):
    start = time.time()
    material = current_material_row(wavelength_nm)
    details = calculate_t00_for_one_case(
        code=int(code),
        wavelength_nm=float(wavelength_nm),
        material_row=material,
        positions_nm=geometry["hole_positions_nm"][code],
        hole_count=int(geometry["hole_counts"][code]),
        rcwa_order=[int(order), int(order)],
        grid_n=int(grid_n),
        return_details=True,
        device_name=device_name,
    )
    t_mean = 0.5 * (details["T_s"] + details["T_p"])
    tmm_t = ""
    tmm_error = ""
    if int(code) == 0:
        _, tmm_t = normal_incidence_tmm_transmission(
            wavelength_nm,
            complex(material["si_n"], material["si_k"]),
            p["FILM_THICKNESS_NM"],
            material["substrate_n"],
        )
        tmm_error = abs(t_mean - tmm_t)
    return details, t_mean, tmm_t, tmm_error, time.time() - start


def choose_converged_setting(rows, pairs, setting_name, settings):
    reference = max(settings)
    index = scan_rows_index(rows, setting_name)
    wavelengths = sorted({float(row["wavelength_nm"]) for row in rows})
    codes = sorted({int(row["code"]) for row in rows})
    summaries = []
    selected = reference
    for candidate in settings:
        max_absolute_relative_error = 0.0
        max_pair_error = 0.0
        passed = True
        for wavelength in wavelengths:
            for code in codes:
                candidate_t = float(index[(candidate, wavelength, code)]["T_mean"])
                reference_t = float(index[(reference, wavelength, code)]["T_mean"])
                relative = abs(candidate_t - reference_t) / max(abs(reference_t), 1e-12)
                max_absolute_relative_error = max(max_absolute_relative_error, relative)
                if relative >= 0.005:
                    passed = False
            for pair in pairs:
                a = int(pair["code_a"])
                b = int(pair["code_b"])
                delta_candidate = float(index[(candidate, wavelength, a)]["T_mean"]) - float(index[(candidate, wavelength, b)]["T_mean"])
                delta_reference = float(index[(reference, wavelength, a)]["T_mean"]) - float(index[(reference, wavelength, b)]["T_mean"])
                error = abs(delta_candidate - delta_reference)
                tolerance = max(0.1 * abs(delta_reference), 2e-4)
                max_pair_error = max(max_pair_error, error)
                if error >= tolerance:
                    passed = False
        summaries.append({
            setting_name: candidate,
            "reference": reference,
            "max_absolute_relative_error": max_absolute_relative_error,
            "max_pair_difference_error": max_pair_error,
            "passed": passed,
        })
        if passed:
            selected = candidate
            break
    return selected, summaries


def adjacent_transition(rows, pairs, lower, upper):
    index = scan_rows_index(rows, "setting")
    wavelengths = sorted({float(row["wavelength_nm"]) for row in rows})
    codes = sorted({int(row["code"]) for row in rows})
    max_relative = 0.0
    max_pair_error = 0.0
    passed = True
    for wavelength in wavelengths:
        for code in codes:
            low_t = float(index[(lower, wavelength, code)]["T_mean"])
            high_t = float(index[(upper, wavelength, code)]["T_mean"])
            relative = abs(low_t - high_t) / max(abs(high_t), 1e-12)
            max_relative = max(max_relative, relative)
            passed &= relative < 0.005
        for pair in pairs:
            a = int(pair["code_a"])
            b = int(pair["code_b"])
            low_delta = float(index[(lower, wavelength, a)]["T_mean"]) - float(index[(lower, wavelength, b)]["T_mean"])
            high_delta = float(index[(upper, wavelength, a)]["T_mean"]) - float(index[(upper, wavelength, b)]["T_mean"])
            error = abs(low_delta - high_delta)
            max_pair_error = max(max_pair_error, error)
            tolerance = max(0.1 * abs(high_delta), 2e-4)
            same_sign = low_delta == 0 or high_delta == 0 or np.sign(low_delta) == np.sign(high_delta)
            passed &= bool(same_sign and error < tolerance)
    return {
        "lower": lower,
        "upper": upper,
        "max_absolute_relative_error": max_relative,
        "max_pair_difference_error": max_pair_error,
        "passed": bool(passed),
    }


def consecutive_plateau(rows, pairs, settings):
    transitions = [adjacent_transition(rows, pairs, lower, upper) for lower, upper in zip(settings[:-1], settings[1:])]
    for index in range(len(transitions) - 1):
        if transitions[index]["passed"] and transitions[index + 1]["passed"]:
            return settings[index], transitions, True
    return settings[-1], transitions, False


def targeted_transition(rows, pair_cases, lower, upper):
    index = scan_rows_index(rows, "setting")
    case_keys = sorted({(float(row["wavelength_nm"]), int(row["code"])) for row in rows})
    max_relative = 0.0
    max_pair_error = 0.0
    passed = True
    for wavelength, code in case_keys:
        low_t = float(index[(lower, wavelength, code)]["T_mean"])
        high_t = float(index[(upper, wavelength, code)]["T_mean"])
        relative = abs(low_t - high_t) / max(abs(high_t), 1e-12)
        max_relative = max(max_relative, relative)
        passed &= relative < 0.005
    for wavelength, a, b in pair_cases:
        low_delta = float(index[(lower, wavelength, a)]["T_mean"]) - float(index[(lower, wavelength, b)]["T_mean"])
        high_delta = float(index[(upper, wavelength, a)]["T_mean"]) - float(index[(upper, wavelength, b)]["T_mean"])
        error = abs(low_delta - high_delta)
        max_pair_error = max(max_pair_error, error)
        tolerance = max(0.1 * abs(high_delta), 2e-4)
        same_sign = low_delta == 0 or high_delta == 0 or np.sign(low_delta) == np.sign(high_delta)
        passed &= bool(same_sign and error < tolerance)
    return {
        "lower": lower,
        "upper": upper,
        "max_absolute_relative_error": max_relative,
        "max_pair_difference_error": max_pair_error,
        "passed": bool(passed),
    }


def targeted_plateau(rows, pair_cases, settings):
    transitions = [targeted_transition(rows, pair_cases, lower, upper) for lower, upper in zip(settings[:-1], settings[1:])]
    for index in range(len(transitions) - 1):
        if transitions[index]["passed"] and transitions[index + 1]["passed"]:
            return settings[index], transitions, True
    return settings[-1], transitions, False


def run_upper(fresh=False):
    p = load_params()
    signature = model_signature(p)
    out_dir = ensure_diagnostics_dir("upper", signature)
    geometry_path = ROOT / p["GEOMETRY_NPZ"]
    if not geometry_path.exists():
        raise FileNotFoundError("缺少当前几何库，请先直接运行 02_建立1024个C4v几何库.py")
    geometry = np.load(geometry_path)
    target_cases = [(63, 870.0), (63, 950.0), (14, 870.0), (48, 870.0),
                    (18, 870.0), (38, 870.0), (14, 850.0), (48, 850.0)]
    pair_cases = [(870.0, 14, 48), (870.0, 18, 38), (850.0, 14, 48)]

    def run_scan(output, scan_type, settings, fixed_order=None, fixed_grid=None):
        if fresh and output.exists():
            output.unlink()
        rows = read_rows(output)
        done = {(int(row["setting"]), float(row["wavelength_nm"]), int(row["code"])) for row in rows}
        for setting in settings:
            order = setting if fixed_order is None else fixed_order
            grid_n = setting if fixed_grid is None else fixed_grid
            for code, wavelength in target_cases:
                key = (setting, wavelength, code)
                if key in done:
                    continue
                details, t_mean, tmm_t, tmm_error, elapsed = calculate_scan_case(
                    p, geometry, code, wavelength, order, grid_n,
                    device_name="cpu" if order >= 19 else None,
                )
                rows.append({
                    "scan_type": scan_type, "setting": setting, "code": code,
                    "hole_count": int(geometry["hole_counts"][code]), "wavelength_nm": wavelength,
                    "actual_wavelength_nm": details["actual_wavelength_nm"], "T_s": details["T_s"],
                    "T_p": details["T_p"], "T_mean": t_mean,
                    "s_amp_real": details["s_amplitude"].real, "s_amp_imag": details["s_amplitude"].imag,
                    "p_amp_real": details["p_amplitude"].real, "p_amp_imag": details["p_amplitude"].imag,
                    "tmm_T": tmm_t, "tmm_abs_error": tmm_error, "elapsed_seconds": elapsed,
                    "numerically_stabilized": bool(details.get("stabilized", False)),
                })
                write_rows(output, SCAN_FIELDS, rows)
                print(f"{scan_type}={setting} wl={wavelength:.1f} code={code} T={t_mean:.8f} time={elapsed:.1f}s")
        return rows

    order_file = out_dir / "order_upper_targeted.csv"
    order_settings = list(UPPER_ORDER_VALUES)
    order_rows = run_scan(order_file, "upper_order", order_settings, fixed_grid=320)
    selected_order, order_transitions, order_converged = targeted_plateau(order_rows, pair_cases, order_settings)

    grid_file = out_dir / "grid_upper_targeted.csv"
    grid_settings = list(UPPER_GRID_VALUES)
    grid_rows = run_scan(grid_file, "upper_grid", grid_settings, fixed_order=selected_order)
    selected_grid, grid_transitions, grid_converged = targeted_plateau(grid_rows, pair_cases, grid_settings)
    for upper_grid in [320, 360]:
        if grid_converged:
            break
        grid_settings.append(upper_grid)
        grid_rows = run_scan(grid_file, "upper_grid", grid_settings, fixed_order=selected_order)
        selected_grid, grid_transitions, grid_converged = targeted_plateau(grid_rows, pair_cases, grid_settings)

    summary = {
        "model_signature": signature,
        "material_platform": p["MATERIAL_PLATFORM"],
        "geometry": {
            "grid_size": p["GRID_SIZE"], "pitch_nm": p["CENTER_DISTANCE_NM"],
            "top_diameter_nm": p["HOLE_TOP_DIAMETER_NM"], "tau": p["HOLE_TAPER_RATIO"],
            "depth_nm": p["HOLE_DEPTH_NM"], "film_thickness_nm": p["FILM_THICKNESS_NM"],
        },
        "target_cases": [{"code": code, "wavelength_nm": wavelength} for code, wavelength in target_cases],
        "pair_cases": [{"wavelength_nm": wavelength, "code_a": a, "code_b": b} for wavelength, a, b in pair_cases],
        "order_fixed_grid": 320,
        "order_settings": order_settings,
        "order_transitions": order_transitions,
        "production_order": selected_order,
        "production_order_status": "independently_converged" if order_converged else "hardware_limited_at_order_17",
        "order_19_failure": "CUDA memory exhaustion; CPU fallback exited with native access violation 3221225477",
        "grid_fixed_order": selected_order,
        "grid_settings": grid_settings,
        "grid_transitions": grid_transitions,
        "production_grid": selected_grid,
        "production_grid_status": "independently_converged" if grid_converged else "upper_bound_not_independently_converged",
    }
    write_json(out_dir / "upper_convergence_summary.json", summary)
    decision = read_json(DECISION_FILE, {})
    decision.update({key: value for key, value in summary.items() if key.startswith("production_")})
    decision["upper_convergence"] = summary
    decision["model_signature"] = signature
    write_json(DECISION_FILE, decision)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def save_convergence_plot(filename, rows, pairs, x_label):
    settings = sorted({int(row["setting"]) for row in rows})
    index = scan_rows_index(rows, "setting")
    codes = sorted({int(row["code"]) for row in rows})
    wavelength = 850.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=170)
    for code in codes:
        values = [float(index[(setting, wavelength, code)]["T_mean"]) for setting in settings]
        axes[0].plot(settings, values, marker="o", label=f"code {code}")
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel("T00 mean at 850 nm")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=7, ncol=2)
    for pair in pairs:
        values = []
        for setting in settings:
            a = float(index[(setting, wavelength, int(pair["code_a"]))]["T_mean"])
            b = float(index[(setting, wavelength, int(pair["code_b"]))]["T_mean"])
            values.append(a - b)
        axes[1].plot(settings, values, marker="o", label=pair["name"])
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel("pair T00 difference at 850 nm")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def run_order(fresh=False):
    out_dir = ensure_diagnostics_dir("order")
    output = out_dir / "order_scan.csv"
    if fresh and output.exists():
        output.unlink()
    p, phi_data, geometry, codes, grids, counts, t00, phi = library_context()
    pairs = choose_diagnostic_pairs(codes, grids, counts, t00)
    test_codes = sorted({code for pair in pairs for code in [pair["code_a"], pair["code_b"]]})
    rows = read_rows(output)
    done = {(int(row["setting"]), float(row["wavelength_nm"]), int(row["code"])) for row in rows}

    print(f"order pairs: {pairs}")
    for order in ORDER_VALUES:
        for wavelength in TEST_WAVELENGTHS_NM:
            for code in test_codes:
                key = (order, wavelength, code)
                if key in done:
                    continue
                details, t_mean, tmm_t, tmm_error, elapsed = calculate_scan_case(p, geometry, code, wavelength, order, 160)
                rows.append({
                    "scan_type": "order", "setting": order, "code": code,
                    "hole_count": int(geometry["hole_counts"][code]), "wavelength_nm": wavelength,
                    "actual_wavelength_nm": details["actual_wavelength_nm"], "T_s": details["T_s"],
                    "T_p": details["T_p"], "T_mean": t_mean,
                    "s_amp_real": details["s_amplitude"].real, "s_amp_imag": details["s_amplitude"].imag,
                    "p_amp_real": details["p_amplitude"].real, "p_amp_imag": details["p_amplitude"].imag,
                    "tmm_T": tmm_t, "tmm_abs_error": tmm_error, "elapsed_seconds": elapsed,
                    "numerically_stabilized": bool(details.get("stabilized", False)),
                })
                write_rows(output, SCAN_FIELDS, rows)
                print(f"order={order} wl={wavelength:.1f} code={code} T={t_mean:.8f} time={elapsed:.1f}s")

    selected, summaries = choose_converged_setting(rows, pairs, "setting", ORDER_VALUES)
    order_status = "converged_against_reference" if selected < max(ORDER_VALUES) else "upper_bound_not_independently_converged"
    decision = read_json(DECISION_FILE, {})
    decision.update({"production_order": selected, "production_order_status": order_status,
                     "order_reference": 15, "order_summaries": summaries, "diagnostic_pairs": pairs})
    write_json(DECISION_FILE, decision)
    write_json(out_dir / "order_summary.json", decision)
    save_convergence_plot(out_dir / "order_convergence.png", rows, pairs, "Fourier order")
    print(f"selected production order = {selected}")
    return selected


def run_grid(fresh=False):
    decision = read_json(DECISION_FILE, {})
    order = int(decision.get("production_order", 15))
    out_dir = ensure_diagnostics_dir("grid")
    output = out_dir / "grid_scan.csv"
    if fresh and output.exists():
        output.unlink()
    p, phi_data, geometry, codes, grids, counts, t00, phi = library_context()
    pairs = choose_diagnostic_pairs(codes, grids, counts, t00)
    test_codes = sorted({code for pair in pairs for code in [pair["code_a"], pair["code_b"]]})
    rows = read_rows(output)
    done = {(int(row["setting"]), float(row["wavelength_nm"]), int(row["code"])) for row in rows}
    for grid_n in GRID_VALUES:
        for wavelength in TEST_WAVELENGTHS_NM:
            for code in test_codes:
                key = (grid_n, wavelength, code)
                if key in done:
                    continue
                details, t_mean, tmm_t, tmm_error, elapsed = calculate_scan_case(p, geometry, code, wavelength, order, grid_n)
                rows.append({
                    "scan_type": "grid", "setting": grid_n, "code": code,
                    "hole_count": int(geometry["hole_counts"][code]), "wavelength_nm": wavelength,
                    "actual_wavelength_nm": details["actual_wavelength_nm"], "T_s": details["T_s"],
                    "T_p": details["T_p"], "T_mean": t_mean,
                    "s_amp_real": details["s_amplitude"].real, "s_amp_imag": details["s_amplitude"].imag,
                    "p_amp_real": details["p_amplitude"].real, "p_amp_imag": details["p_amplitude"].imag,
                    "tmm_T": tmm_t, "tmm_abs_error": tmm_error, "elapsed_seconds": elapsed,
                    "numerically_stabilized": bool(details.get("stabilized", False)),
                })
                write_rows(output, SCAN_FIELDS, rows)
                print(f"grid={grid_n} wl={wavelength:.1f} code={code} T={t_mean:.8f} time={elapsed:.1f}s")
    selected, summaries = choose_converged_setting(rows, pairs, "setting", GRID_VALUES)
    grid_status = "converged_against_reference" if selected < max(GRID_VALUES) else "upper_bound_not_independently_converged"
    decision = read_json(DECISION_FILE, {})
    decision.update({"production_grid": selected, "production_grid_status": grid_status,
                     "grid_reference": 240, "grid_summaries": summaries})
    write_json(DECISION_FILE, decision)
    write_json(out_dir / "grid_summary.json", decision)
    save_convergence_plot(out_dir / "grid_convergence.png", rows, pairs, "geometry grid")
    print(f"selected production grid = {selected}")
    return selected


def locate_resonance(phi_data):
    wavelengths = np.asarray(phi_data["wavelengths_nm"], dtype=float)
    t00 = np.asarray(phi_data["T00_into_substrate"], dtype=float)
    curvature = np.abs(np.diff(t00, n=2, axis=1))
    centers = wavelengths[1:-1]
    valid = (centers >= 730.0) & (centers <= 970.0)
    # Exclude exact Rayleigh-nudged points and their immediate neighbors.
    period_nm = float(load_params()["derived_params"]()["period_nm"])
    for integer in range(1, 10):
        valid &= np.abs(centers - period_nm / integer) > 5.0
    masked = np.where(valid[None, :], curvature, -np.inf)
    code_index, wavelength_index = np.unravel_index(np.argmax(masked), masked.shape)
    return int(phi_data["codes"][code_index]), float(centers[wavelength_index])


def run_spectral(fresh=False):
    decision = read_json(DECISION_FILE, {})
    order = int(decision.get("production_order", 15))
    grid_n = int(decision.get("production_grid", 240))
    out_dir = ensure_diagnostics_dir("spectral")
    output = out_dir / "fine_scan.csv"
    if fresh and output.exists():
        output.unlink()
    p, phi_data, geometry, codes, grids, counts, t00, phi = library_context()
    feature_code, center = locate_resonance(phi_data)
    same_count = [int(code) for code in codes if counts[np.where(codes == code)[0][0]] == int(geometry["hole_counts"][feature_code]) and code != feature_code]
    companion = max(same_count, key=lambda code: int(np.count_nonzero(grids[feature_code] != grids[code]))) if same_count else 48
    test_codes = sorted({0, feature_code, companion})
    start_nm = max(700.0, center - 30.0)
    stop_nm = min(1000.0, center + 30.0)
    wavelengths = np.arange(start_nm, stop_nm + 0.01, 0.5)
    fields = ["code", "hole_count", "wavelength_nm", "T_s", "T_p", "T_mean", "elapsed_seconds", "solver"]
    rows = read_rows(output)
    done = {(int(row["code"]), float(row["wavelength_nm"])) for row in rows}
    for code in test_codes:
        for wavelength in wavelengths:
            key = (code, float(wavelength))
            if key in done:
                continue
            if code == 0:
                material = current_material_row(float(wavelength))
                _, t_mean = normal_incidence_tmm_transmission(
                    float(wavelength), complex(material["si_n"], material["si_k"]),
                    p["FILM_THICKNESS_NM"], material["substrate_n"],
                )
                t_s = t_p = t_mean
                elapsed = 0.0
                solver = "TMM"
            else:
                details, t_mean, _, _, elapsed = calculate_scan_case(p, geometry, code, float(wavelength), order, grid_n)
                t_s = details["T_s"]
                t_p = details["T_p"]
                solver = "TORCWA"
            rows.append({"code": code, "hole_count": int(geometry["hole_counts"][code]), "wavelength_nm": wavelength,
                         "T_s": t_s, "T_p": t_p, "T_mean": t_mean, "elapsed_seconds": elapsed, "solver": solver})
            write_rows(output, fields, rows)
            print(f"fine wl={wavelength:.1f} code={code} T={t_mean:.8f}")

    errors = []
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=170)
    for code in test_codes:
        code_rows = sorted((row for row in rows if int(row["code"]) == code), key=lambda row: float(row["wavelength_nm"]))
        fine_wl = np.array([float(row["wavelength_nm"]) for row in code_rows])
        fine_t = np.array([float(row["T_mean"]) for row in code_rows])
        coarse_mask = np.isclose(np.mod(fine_wl - fine_wl[0], 5.0), 0.0, atol=1e-6)
        coarse_wl = fine_wl[coarse_mask]
        coarse_t = fine_t[coarse_mask]
        ax.plot(fine_wl, fine_t, linewidth=1.6, label=f"code {code}, 0.5 nm")
        ax.plot(coarse_wl, coarse_t, linestyle="none", marker="o", markersize=3, label=f"code {code}, 5 nm samples")
        fine_extrema = [(fine_wl[np.argmin(fine_t)], np.min(fine_t)), (fine_wl[np.argmax(fine_t)], np.max(fine_t))]
        coarse_extrema = [(coarse_wl[np.argmin(coarse_t)], np.min(coarse_t)), (coarse_wl[np.argmax(coarse_t)], np.max(coarse_t))]
        position_error = max(abs(a[0] - b[0]) for a, b in zip(fine_extrema, coarse_extrema))
        span = max(float(np.ptp(fine_t)), 1e-12)
        depth_error = max(abs(a[1] - b[1]) for a, b in zip(fine_extrema, coarse_extrema)) / span
        errors.append({"code": code, "position_error_nm": position_error, "relative_depth_error": depth_error})
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("T00 mean")
    ax.set_title("Fine spectral sampling versus 5 nm samples")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "spectral_sampling.png")
    plt.close(fig)
    passed = all(item["position_error_nm"] <= 2.0 and item["relative_depth_error"] <= 0.05 for item in errors)
    recommended_step = 5.0 if passed else 2.0
    decision.update({
        "feature_code": feature_code,
        "feature_center_nm": center,
        "spectral_test_codes": test_codes,
        "fine_scan_range_nm": [start_nm, stop_nm],
        "spectral_sampling_errors": errors,
        "production_wavelength_step_nm": recommended_step,
    })
    write_json(DECISION_FILE, decision)
    write_json(out_dir / "spectral_summary.json", decision)
    print(f"recommended wavelength step = {recommended_step:.1f} nm")
    return recommended_step


def run_cross_solver(skip_run=False):
    from solver_validation.run_cross_solver_validation import run_validation
    return run_validation(launch=not skip_run)


def run_geometry(fresh=False):
    command = [sys.executable, str(ROOT / "12_SOS几何筛选.py")]
    if fresh:
        command.append("--fresh")
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def main():
    args = parse_args()
    if args.stage in ["metrics", "all"]:
        run_metrics()
    if args.stage in ["order", "all"]:
        run_order(fresh=args.fresh)
    if args.stage in ["grid", "all"]:
        run_grid(fresh=args.fresh)
    if args.stage in ["upper", "all"]:
        upper_status = run_upper(fresh=args.fresh)
        if upper_status:
            return upper_status
    if args.stage in ["spectral", "all"]:
        run_spectral(fresh=args.fresh)
    if args.stage in ["cross-solver", "all"]:
        run_cross_solver(skip_run=args.skip_commercial_run)
    if args.stage in ["geometry", "all"]:
        return run_geometry(fresh=args.fresh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
