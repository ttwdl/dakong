# -*- coding: utf-8 -*-
"""06：从64个FDTD光谱中评价并选择滤光片。可直接在IDE中运行。"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS_DIR, SELECTION_DIR, ensure_directories


# ==================== 直接修改区 ====================
# 用哪一列作为滤光片响应。零级成像默认用T00；若研究总出射功率可改为T_total。
FILTER_RESPONSE_COLUMN = "T00"
# 从64个code中选出的滤光片数量。
SELECTED_FILTER_COUNT = 25
# 平均透过率低于该值的code不参加选择。
# 当前FDTD库用T00时，0.15只有19个候选；0.12可保留足够候选供25片选择。
MIN_MEAN_RESPONSE = 0.12
# 默认使用全部64个code。也可以改成例如 (0, 8, 14, 48, 50, 63)。
CANDIDATE_CODES = tuple(range(64))
# 每个正式宽带光谱应有61个波长点。
EXPECTED_WAVELENGTH_COUNT = 61
# ==================================================


def load_fdtd_library():
    """读取并严格检查所有候选code，返回code、波长和响应矩阵。"""
    codes, curves = [], []
    reference_wavelengths = None
    allowed_columns = {"T00", "T_total"}
    if FILTER_RESPONSE_COLUMN not in allowed_columns:
        raise ValueError(f"FILTER_RESPONSE_COLUMN只能是{sorted(allowed_columns)}")

    for code in CANDIDATE_CODES:
        path = RESULTS_DIR / f"code_{int(code):04d}_fdtd_spectrum.csv"
        if not path.exists():
            raise FileNotFoundError(f"缺少FDTD光谱：{path}")
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != EXPECTED_WAVELENGTH_COUNT:
            raise RuntimeError(f"code {code}有{len(rows)}行，应为{EXPECTED_WAVELENGTH_COUNT}行")
        if any(row["status"].strip().lower() != "computed" for row in rows):
            raise RuntimeError(f"code {code}包含失败或未完成的波长")

        wavelengths = np.array([float(row["nominal_wavelength_nm"]) for row in rows])
        response = np.array([float(row[FILTER_RESPONSE_COLUMN]) for row in rows])
        if len(np.unique(wavelengths)) != len(wavelengths):
            raise RuntimeError(f"code {code}存在重复波长")
        if not np.all(np.isfinite(response)):
            raise RuntimeError(f"code {code}的{FILTER_RESPONSE_COLUMN}包含非有限值")
        if reference_wavelengths is None:
            reference_wavelengths = wavelengths
        elif not np.allclose(wavelengths, reference_wavelengths, atol=1e-9, rtol=0):
            raise RuntimeError(f"code {code}的波长网格与其他code不一致")
        codes.append(int(code))
        curves.append(response)
    return np.asarray(codes), reference_wavelengths, np.asarray(curves)


def greedy_select(response, count, min_mean):
    """先选最亮曲线，再逐个选择与已选曲线最不相关的候选。"""
    means = response.mean(axis=1)
    candidates = np.where(means >= min_mean)[0].tolist()
    if len(candidates) < count:
        raise RuntimeError(f"平均响应达标的code只有{len(candidates)}个，无法选择{count}个")
    first = max(candidates, key=lambda i: means[i])
    selected = [first]
    candidates.remove(first)
    while len(selected) < count:
        best = None
        best_score = None
        for index in candidates:
            correlations = []
            for chosen in selected:
                a, b = response[index], response[chosen]
                corr = 1.0 if np.std(a) == 0 or np.std(b) == 0 else abs(np.corrcoef(a, b)[0, 1])
                correlations.append(float(corr))
            score = (max(correlations), -means[index])
            if best_score is None or score < best_score:
                best, best_score = index, score
        selected.append(best)
        candidates.remove(best)
    return np.asarray(selected), means


def matrix_metrics(matrix):
    corr = np.corrcoef(matrix)
    upper = np.abs(corr[np.triu_indices(matrix.shape[0], 1)])
    singular = np.linalg.svd(matrix, compute_uv=False)
    p = singular / singular.sum()
    effective_rank = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))
    centered = matrix - matrix.mean(axis=1, keepdims=True)
    centered_s = np.linalg.svd(centered, compute_uv=False)
    centered_p = centered_s / centered_s.sum()
    centered_rank = float(np.exp(-np.sum(centered_p[centered_p > 0] * np.log(centered_p[centered_p > 0]))))
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")
    return {
        "mean_abs_correlation": float(np.mean(upper)),
        "max_abs_correlation": float(np.max(upper)),
        "effective_rank": effective_rank,
        "centered_effective_rank": centered_rank,
        "condition_number": condition,
    }


def find_duplicate_groups(codes, matrix, tolerance=1e-12):
    """找出逐波长相同的响应；不同code完全同谱通常需要回查建模/求解。"""
    groups = []
    assigned = set()
    for index, code in enumerate(codes):
        if int(code) in assigned:
            continue
        group = [int(other_code) for other_code, curve in zip(codes, matrix)
                 if np.allclose(matrix[index], curve, atol=tolerance, rtol=0)]
        assigned.update(group)
        if len(group) > 1:
            groups.append(group)
    return groups


def save_outputs(codes, wavelengths, matrix, selected_indices, means):
    selected_codes = codes[selected_indices]
    selected = matrix[selected_indices]
    metrics = matrix_metrics(selected)
    duplicate_groups = find_duplicate_groups(codes, matrix)
    metrics.update({
        "response_column": FILTER_RESPONSE_COLUMN,
        "candidate_count": int(len(codes)),
        "selected_count": int(len(selected_codes)),
        "minimum_mean_response": MIN_MEAN_RESPONSE,
        "selected_codes": selected_codes.tolist(),
        "mean_selected_response": float(selected.mean()),
        "unique_response_count": int(len(codes) - sum(len(group) - 1 for group in duplicate_groups)),
        "duplicate_response_groups": duplicate_groups,
    })

    csv_path = SELECTION_DIR / "selected_25_filters.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filter_index", "code", "mean_response"] +
                        [f"response_{wl:g}nm" for wl in wavelengths])
        for number, index in enumerate(selected_indices, 1):
            writer.writerow([number, int(codes[index]), f"{means[index]:.10g}"] +
                            [f"{value:.10g}" for value in matrix[index]])
    (SELECTION_DIR / "selection_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (SELECTION_DIR / "selected_codes.txt").write_text(
        ", ".join(map(str, selected_codes)), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for code, curve in zip(selected_codes, selected):
        ax.plot(wavelengths, curve, linewidth=1.2, label=str(code))
    ax.set(xlabel="Wavelength (nm)", ylabel=FILTER_RESPONSE_COLUMN,
           title=f"Selected {len(selected_codes)} FDTD filter responses")
    ax.grid(alpha=0.25)
    ax.legend(ncol=5, fontsize=7, title="code")
    fig.savefig(SELECTION_DIR / "selected_25_spectra.png", dpi=180)
    plt.close(fig)

    corr = np.corrcoef(selected)
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(title="Selected-filter Pearson correlation", xlabel="Filter index", ylabel="Filter index")
    fig.colorbar(image, ax=ax, label="r")
    fig.savefig(SELECTION_DIR / "selected_25_correlation.png", dpi=180)
    plt.close(fig)
    return selected_codes, metrics, csv_path


def main():
    ensure_directories()
    codes, wavelengths, matrix = load_fdtd_library()
    selected_indices, means = greedy_select(matrix, SELECTED_FILTER_COUNT, MIN_MEAN_RESPONSE)
    selected_codes, metrics, csv_path = save_outputs(codes, wavelengths, matrix, selected_indices, means)
    print("=== 06 FDTD评价并选择滤光片 ===")
    print(f"响应列：{FILTER_RESPONSE_COLUMN}，响应矩阵：{matrix.shape}")
    print("选中code：" + ", ".join(map(str, selected_codes)))
    print(f"平均绝对相关系数：{metrics['mean_abs_correlation']:.4f}")
    print(f"有效秩：{metrics['effective_rank']:.3f}")
    print(f"全库不同响应数：{metrics['unique_response_count']}/{len(codes)}")
    if metrics["duplicate_response_groups"]:
        print("警告：发现不同code具有完全相同的响应，正式选片前应回查批量建模/求解。")
    print(f"结果：{csv_path}")


if __name__ == "__main__":
    main()
