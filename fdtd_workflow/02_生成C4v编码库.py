# -*- coding: utf-8 -*-
"""02：生成全部64个5x5 C4v code，不建立FDTD模型。"""

import csv
import json

import numpy as np

from common import CODE_LIBRARY, FDTDConfig, WORKFLOW_ROOT, code_to_positions_nm, ensure_directories

# 该脚本没有命令行参数。需要修改5x5尺寸或孔距时，请改00_FDTD参数.py后直接运行本文件。

def occupancy_matrix(positions, config):
    matrix = np.zeros((config.grid_size, config.grid_size), dtype=np.uint8)
    half = config.grid_size // 2
    for x_nm, y_nm in positions:
        col = round(x_nm / config.site_pitch_nm) + half
        row = half - round(y_nm / config.site_pitch_nm)
        matrix[row, col] = 1
    return matrix


def build_code_library(config=FDTDConfig()):
    config.validate()
    ensure_directories()
    count = 64
    max_holes = config.grid_size ** 2
    positions_array = np.full((count, max_holes, 2), np.nan)
    hole_counts = np.zeros(count, dtype=np.int32)
    matrices = np.zeros((count, config.grid_size, config.grid_size), dtype=np.uint8)
    json_rows = []

    for code in range(count):
        positions = code_to_positions_nm(code, config)
        matrix = occupancy_matrix(positions, config)
        if not np.array_equal(matrix, matrix[::-1]) or not np.array_equal(matrix, matrix[:, ::-1]):
            raise RuntimeError(f"code {code} 未通过C4v镜像检查")
        if len({tuple(point) for point in positions}) != len(positions):
            raise RuntimeError(f"code {code} 包含重复孔坐标")
        hole_counts[code] = len(positions)
        positions_array[code, :len(positions)] = positions
        matrices[code] = matrix
        json_rows.append({"code": code, "hole_count": len(positions),
                          "matrix": matrix.tolist(), "positions_nm": positions.tolist()})

    if hole_counts[0] != 0 or hole_counts[63] != 25:
        raise RuntimeError("空图案或满孔图案自检失败")

    np.savez(CODE_LIBRARY, codes=np.arange(count), hole_counts=hole_counts,
             hole_positions_nm=positions_array, occupancy=matrices)
    (WORKFLOW_ROOT / "code_library_5x5_c4v.json").write_text(
        json.dumps(json_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(WORKFLOW_ROOT / "code_library_5x5_c4v.csv", "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["code", "hole_count", "occupancy_row_major"])
        for code in range(count):
            writer.writerow([code, int(hole_counts[code]), "".join(map(str, matrices[code].reshape(-1)))])

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(8, 8, figsize=(12, 12), constrained_layout=True)
    for code, axis in enumerate(axes.reshape(-1)):
        axis.imshow(matrices[code], cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(str(code), fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
    overview = WORKFLOW_ROOT / "structures" / "all_64_codes.png"
    fig.savefig(overview, dpi=180)
    plt.close(fig)
    print(f"编码库：{CODE_LIBRARY.resolve()}")
    print(f"结构总览：{overview.resolve()}")
    return CODE_LIBRARY


if __name__ == "__main__":
    build_code_library()
