# -*- coding: utf-8 -*-
"""07：用选出的FDTD滤光片做单点合成光谱初步重构。可直接在IDE中运行。"""

import csv

import matplotlib.pyplot as plt
import numpy as np

from common import RECONSTRUCTION_DIR, SELECTION_DIR, ensure_directories


# ==================== 直接修改区 ====================
# 岭回归强度。数值越大结果越平滑、越保守；过大会抹平窄峰。
RIDGE_LAMBDA = 0.03
# 非负岭回归的迭代次数和步长系数。
NONNEGATIVE_ITERATIONS = 12000
STEP_SCALE = 0.9
# 合成测量噪声标准差，相对于无噪声测量最大值。0表示无噪声。
NOISE_STD_RATIO = 0.0
RANDOM_SEED = 20260713
# ==================================================


def gaussian(wavelengths, center, width, height):
    return height * np.exp(-0.5 * ((wavelengths - center) / width) ** 2)


def make_true_spectrum(wavelengths):
    spectrum = gaussian(wavelengths, 760.0, 12.0, 1.0)
    spectrum += gaussian(wavelengths, 845.0, 22.0, 0.65)
    spectrum += 0.06
    return spectrum / spectrum.max()


def load_selected_filters():
    path = SELECTION_DIR / "selected_25_filters.csv"
    if not path.exists():
        raise FileNotFoundError("缺少selected_25_filters.csv，请先运行06_FDTD评价并选滤光片.py")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    response_columns = [name for name in rows[0] if name.startswith("response_")]
    wavelengths = np.array([float(name.removeprefix("response_").removesuffix("nm"))
                            for name in response_columns])
    codes = np.array([int(row["code"]) for row in rows])
    matrix = np.array([[float(row[name]) for name in response_columns] for row in rows])
    return path, codes, wavelengths, matrix


def nonnegative_ridge(matrix, measurements, regularization):
    """投影梯度法：每步把负光谱截为0，保持实现独立且易改。"""
    hessian = matrix.T @ matrix + regularization * np.eye(matrix.shape[1])
    step = STEP_SCALE / np.linalg.norm(hessian, 2)
    x = np.zeros(matrix.shape[1])
    for _ in range(NONNEGATIVE_ITERATIONS):
        gradient = matrix.T @ (matrix @ x - measurements) + regularization * x
        x = np.maximum(0.0, x - step * gradient)
    return x


def normalize(curve):
    maximum = float(np.max(curve))
    return curve / maximum if maximum > 0 else curve


def main():
    ensure_directories()
    selected_path, codes, wavelengths, response = load_selected_filters()
    true_spectrum = make_true_spectrum(wavelengths)
    measurements = response @ true_spectrum
    if NOISE_STD_RATIO > 0:
        rng = np.random.default_rng(RANDOM_SEED)
        measurements += rng.normal(0, NOISE_STD_RATIO * measurements.max(), measurements.shape)

    minimum_norm = np.linalg.lstsq(response, measurements, rcond=None)[0]
    minimum_norm = normalize(np.clip(minimum_norm, 0, None))
    ridge = normalize(nonnegative_ridge(response, measurements, RIDGE_LAMBDA))
    rmse_lstsq = float(np.sqrt(np.mean((minimum_norm - true_spectrum) ** 2)))
    rmse_ridge = float(np.sqrt(np.mean((ridge - true_spectrum) ** 2)))

    output_csv = RECONSTRUCTION_DIR / "preliminary_reconstruction.csv"
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["说明", "25个测量重构61个通道，是欠定的合成基线，不代表真实实验精度"])
        writer.writerow(["selected_filter_file", str(selected_path)])
        writer.writerow(["selected_codes", ",".join(map(str, codes))])
        writer.writerow(["noise_std_ratio", NOISE_STD_RATIO])
        writer.writerow(["ridge_lambda", RIDGE_LAMBDA])
        writer.writerow(["minimum_norm_rmse", f"{rmse_lstsq:.8f}"])
        writer.writerow(["nonnegative_ridge_rmse", f"{rmse_ridge:.8f}"])
        writer.writerow([])
        writer.writerow(["wavelength_nm", "true_spectrum", "minimum_norm", "nonnegative_ridge"])
        for values in zip(wavelengths, true_spectrum, minimum_norm, ridge):
            writer.writerow([f"{value:.10g}" for value in values])

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(wavelengths, true_spectrum, linewidth=2.5, label="True synthetic spectrum")
    ax.plot(wavelengths, minimum_norm, linewidth=1.5, label=f"Minimum norm, RMSE={rmse_lstsq:.3f}")
    ax.plot(wavelengths, ridge, linewidth=1.8, label=f"Nonnegative ridge, RMSE={rmse_ridge:.3f}")
    ax.set(xlabel="Wavelength (nm)", ylabel="Normalized intensity",
           title="Preliminary single-point spectral reconstruction")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(RECONSTRUCTION_DIR / "preliminary_reconstruction.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    ax.bar(np.arange(1, len(codes) + 1), measurements)
    ax.set(xlabel="Selected filter index", ylabel="Synthetic measurement",
           title="Measurements from selected FDTD filters")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(RECONSTRUCTION_DIR / "synthetic_measurements.png", dpi=180)
    plt.close(fig)

    print("=== 07 FDTD初步光谱重构 ===")
    print(f"测量数/光谱通道数：{response.shape[0]}/{response.shape[1]}（欠定问题）")
    print(f"最小范数RMSE：{rmse_lstsq:.4f}")
    print(f"非负岭回归RMSE：{rmse_ridge:.4f}")
    print(f"结果：{output_csv}")


if __name__ == "__main__":
    main()
