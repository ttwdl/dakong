# -*- coding: utf-8 -*-
"""Shared numerical helpers for RCWA diagnostics and SOS screening."""

import csv
import json
from pathlib import Path

import numpy as np

from rcwa_common import load_material_table, load_params, material_row_at_wavelength


ROOT = Path(__file__).resolve().parent
DIAGNOSTICS_ROOT = ROOT / "results" / "08_diagnostics"


def ensure_diagnostics_dir(*parts):
    path = DIAGNOSTICS_ROOT.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(filename, data):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_json(filename, default=None):
    filename = Path(filename)
    if not filename.exists():
        return {} if default is None else default
    with open(filename, "r", encoding="utf-8") as f:
        return json.load(f)


def write_rows(filename, fieldnames, rows):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(filename):
    filename = Path(filename)
    if not filename.exists():
        return []
    with open(filename, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_current_library():
    p = load_params()
    phi_path = ROOT / p["PHI_NPZ"]
    geometry_path = ROOT / p["GEOMETRY_NPZ"]
    if not phi_path.exists() or not geometry_path.exists():
        raise FileNotFoundError("Complete current Phi and geometry libraries are required")
    phi = np.load(phi_path)
    geometry = np.load(geometry_path)
    completed = int(phi.get("completed_code_count", 0))
    if completed < len(phi["codes"]):
        raise RuntimeError("Current Phi library is incomplete")
    return p, phi, geometry


def effective_rank(matrix):
    singular_values = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)
    total = float(np.sum(singular_values))
    if total <= 0:
        return 0.0
    weights = singular_values / total
    weights = weights[weights > 0]
    return float(np.exp(-np.sum(weights * np.log(weights))))


def mean_abs_correlation(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape[0] < 2:
        return float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(matrix)
    values = np.abs(corr[np.triu_indices(matrix.shape[0], 1)])
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def matrix_metrics(matrix):
    matrix = np.asarray(matrix, dtype=float)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    nonzero = singular_values[singular_values > max(float(singular_values[0]), 1.0) * 1e-12]
    condition = float(nonzero[0] / nonzero[-1]) if len(nonzero) else float("inf")
    centered = matrix - np.mean(matrix, axis=1, keepdims=True)
    cross_mean = np.mean(matrix, axis=0)
    cross_cv = np.std(matrix, axis=0) / np.maximum(np.abs(cross_mean), 1e-12)
    return {
        "mean_abs_r": mean_abs_correlation(matrix),
        "effective_rank": effective_rank(matrix),
        "centered_effective_rank": effective_rank(centered),
        "condition_number": condition,
        "mean": float(np.mean(matrix)),
        "rms": float(np.sqrt(np.mean(matrix ** 2))),
        "median_cross_code_cv": float(np.median(cross_cv)),
        "max_cross_code_cv": float(np.max(cross_cv)),
    }


def hole_count_regression(matrix, hole_counts):
    matrix = np.asarray(matrix, dtype=float)
    hole_counts = np.asarray(hole_counts, dtype=float)
    design = np.column_stack([np.ones_like(hole_counts), hole_counts])
    coefficients, *_ = np.linalg.lstsq(design, matrix, rcond=None)
    fitted = design @ coefficients
    residual = matrix - fitted
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    denominator = float(np.sum(centered ** 2))
    residual_energy = float(np.sum(residual ** 2))
    r_squared = 1.0 - residual_energy / denominator if denominator > 0 else float("nan")
    return {
        "r_squared": r_squared,
        "residual_rms": float(np.sqrt(np.mean(residual ** 2))),
        "signal_centered_rms": float(np.sqrt(np.mean(centered ** 2))),
        "residual_effective_rank": effective_rank(residual),
        "residual_mean_abs_r": mean_abs_correlation(residual),
    }, residual, fitted, coefficients


def geometry_positions(grid, center_distance_nm):
    grid = np.asarray(grid)
    grid_size = grid.shape[0]
    center = grid_size // 2
    positions = np.full((grid_size * grid_size, 2), np.nan, dtype=float)
    index = 0
    for row in range(grid_size):
        for col in range(grid_size):
            if grid[row, col]:
                positions[index] = [
                    (col - center) * float(center_distance_nm),
                    (center - row) * float(center_distance_nm),
                ]
                index += 1
    return positions


def choose_diagnostic_pairs(codes, grids, hole_counts, spectra):
    codes = np.asarray(codes, dtype=int)
    hole_counts = np.asarray(hole_counts, dtype=int)
    correlation = np.abs(np.corrcoef(spectra))
    best_low_corr = None
    best_hamming = None
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            if hole_counts[i] != hole_counts[j] or hole_counts[i] in (0, grids.shape[1] ** 2):
                continue
            corr_key = (float(correlation[i, j]), int(codes[i]), int(codes[j]))
            hamming = int(np.count_nonzero(grids[i] != grids[j]))
            hamming_key = (-hamming, int(codes[i]), int(codes[j]))
            if best_low_corr is None or corr_key < best_low_corr[0]:
                best_low_corr = (corr_key, int(codes[i]), int(codes[j]))
            if best_hamming is None or hamming_key < best_hamming[0]:
                best_hamming = (hamming_key, int(codes[i]), int(codes[j]))

    pairs = [
        {"name": "fixed_same_count", "code_a": 14, "code_b": 48},
        {"name": "lowest_corr_same_count", "code_a": best_low_corr[1], "code_b": best_low_corr[2]},
        {"name": "max_hamming_same_count", "code_a": best_hamming[1], "code_b": best_hamming[2]},
        {"name": "bare_vs_full", "code_a": int(codes[0]), "code_b": int(codes[-1])},
    ]
    unique = []
    seen = set()
    for pair in pairs:
        key = tuple(sorted((pair["code_a"], pair["code_b"])))
        if key not in seen:
            seen.add(key)
            unique.append(pair)
    return unique


def d_optimal_residual_codes(codes, residual, count=8):
    codes = np.asarray(codes, dtype=int)
    residual = np.asarray(residual, dtype=float)
    scale = np.linalg.norm(residual, axis=1, keepdims=True)
    normalized = residual / np.maximum(scale, 1e-12)
    selected = [int(np.argmax(scale[:, 0]))]
    candidates = [index for index in range(len(codes)) if index not in selected]
    ridge = 1e-8
    while len(selected) < count:
        best = None
        for index in candidates:
            trial = normalized[selected + [index]]
            gram = trial @ trial.T + ridge * np.eye(len(trial))
            sign, logdet = np.linalg.slogdet(gram)
            score = float(logdet) if sign > 0 else -float("inf")
            key = (score, -int(codes[index]))
            if best is None or key > best[0]:
                best = (key, index)
        selected.append(best[1])
        candidates.remove(best[1])
    return codes[selected]


def current_material_row(wavelength_nm):
    return material_row_at_wavelength(wavelength_nm)


def sapphire_ordinary_n(wavelength_nm):
    wavelength_um = float(wavelength_nm) / 1000.0
    wavelength2 = wavelength_um ** 2
    n2 = (
        1.0
        + 1.4313493 * wavelength2 / (wavelength2 - 0.0726631 ** 2)
        + 0.65054713 * wavelength2 / (wavelength2 - 0.1193242 ** 2)
        + 5.3414021 * wavelength2 / (wavelength2 - 18.028251 ** 2)
    )
    return float(np.sqrt(n2))


def provisional_sos_material_row(wavelength_nm):
    result = current_material_row(wavelength_nm)
    result["data_status"] = "PROVISIONAL_SOS_ISOTROPIC_SCREEN"
    return result


def model_signature(params):
    """用于隔离不同材料/几何的断点，避免旧结果被新模型误用。"""
    return (
        f"{params['MATERIAL_PLATFORM']}_{params['GRID_SIZE']}x{params['GRID_SIZE']}"
        f"_a{params['CENTER_DISTANCE_NM']:g}_D{params['HOLE_TOP_DIAMETER_NM']:g}"
        f"_tau{params['HOLE_TAPER_RATIO']:g}_h{params['HOLE_DEPTH_NM']:g}"
        f"_d{params['FILM_THICKNESS_NM']:g}"
    )


def normal_incidence_tmm_transmission(wavelength_nm, film_n_complex, film_thickness_nm, substrate_n):
    n0 = 1.0 + 0.0j
    n1 = complex(film_n_complex)
    n2 = complex(substrate_n)
    wavelength_nm = float(wavelength_nm)
    phase = 2.0 * np.pi * n1 * float(film_thickness_nm) / wavelength_nm
    r01 = (n0 - n1) / (n0 + n1)
    r12 = (n1 - n2) / (n1 + n2)
    t01 = 2.0 * n0 / (n0 + n1)
    t12 = 2.0 * n1 / (n1 + n2)
    amplitude = t01 * t12 * np.exp(1j * phase) / (1.0 + r01 * r12 * np.exp(2j * phase))
    power = float(abs(amplitude) ** 2 * np.real(n2) / np.real(n0))
    return amplitude, power
