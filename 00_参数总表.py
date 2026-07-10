# -*- coding: utf-8 -*-
"""
00_参数总表.py

这个文件是完整流程的“总开关”。

后面的脚本都从这里读取参数，避免每个脚本里各写一套数字。

单位约定：
    给人看的尺寸用 nm。
    RCWA 计算内部用 um。

当前假设：
    锥形孔上口直径 D_top = 200 nm
    锥形孔底部直径 D_bottom = 0 nm
    孔深 h = 300 nm
    网格中心距 a = 300 nm
    膜总厚 d = 600 nm
    物镜 NA = 0.25

注意：
    这里的材料和 QE 第一版是 ASSUMED，不是最终实测数据。
"""

import numpy as np


# ===== 几何参数 =====
# 现在使用“锥形盲孔”。
#
# D_top：
#     孔在空气入射面这一侧的直径，也就是孔口直径。
# D_bottom：
#     孔到达深度 h 时的直径，也就是盲孔底部直径。
# 如果 D_top = D_bottom，就退化成直壁圆柱孔。
#
# 你只明确给了“200 nm 直径、300 nm 深度”。
# 第一版锥形孔先按：
#     上口 200 nm，底部 0 nm
# 作为可改假设。
HOLE_TOP_DIAMETER_NM = 200.0
HOLE_BOTTOM_DIAMETER_NM = 0.0

# 兼容旧脚本里的 D 写法：这里的 D 默认代表上口直径。
HOLE_DIAMETER_NM = HOLE_TOP_DIAMETER_NM
HOLE_DEPTH_NM = 300.0
CENTER_DISTANCE_NM = 300.0
GRID_SIZE = 5
FILM_THICKNESS_NM = 600.0


def c4v_orbit_count(grid_size):
    if grid_size < 1 or grid_size % 2 == 0:
        raise ValueError("GRID_SIZE must be a positive odd integer")
    return (grid_size + 1) * (grid_size + 3) // 8


C4V_ORBIT_COUNT = c4v_orbit_count(GRID_SIZE)
PATTERN_COUNT = 1 << C4V_ORBIT_COUNT
SELECTED_FILTER_COUNT = 25

# 锥形孔不能在 RCWA 里直接写成连续变化。
# 所以把 300 nm 深度切成若干薄层，每一层用一个固定半径近似。
# 层数越多，越接近真实锥形；但计算也越慢。
GEOMETRY_MODEL = "tapered_blind_hole"
TAPER_SLICE_COUNT = 10

# ===== 光学口径 =====
OBJECTIVE_NA = 0.25
LAMBDA_MIN_NM = 700.0
BACKSIDE_FACTOR = 0.96

# ===== 波长 =====
# 设计和输出波段：700-1000 nm。
# 注意：当前 P = 1500 nm，750 nm 正好等于 P/2，高阶 RCWA 会碰到二阶衍射掠射的
# Rayleigh/Wood 奇点，矩阵容易奇异。脚本会在 RCWA 内部把精确奇点轻微偏移，
# 但 CSV/NPZ 里仍记录名义波长和实际计算波长，避免混淆。
WAVELENGTH_START_NM = 700.0
WAVELENGTH_STOP_NM = 1000.0
WAVELENGTH_STEP_NM = 5.0
WAVELENGTHS_NM = np.arange(WAVELENGTH_START_NM, WAVELENGTH_STOP_NM + 0.1, WAVELENGTH_STEP_NM)
RAYLEIGH_NUDGE_NM = 0.1

# 冒烟测试只跑少量波长，先确认 RCWA 调用没有错。
SMOKE_WAVELENGTHS_NM = np.array([700.0, 850.0, 1000.0])
SMOKE_CODES = np.array([0, 1, 42, 63], dtype=int)

# 谱线预览只跑少量 code，但用完整波长网格。
# 这样能看到真正的曲线形状，而不是 3 个点连成的折线。
PREVIEW_CODES = np.array([0, 1, 42, 63], dtype=int)

# ===== RCWA 数值参数 =====
# quick 用来快速看谱线；full 用来正式跑库。
# order=[9,9] 表示 x/y 方向各保留 -9...+9，一共 19×19 个傅里叶级。
RCWA_ORDER_QUICK = [7, 7]
RCWA_ORDER_FULL = [9, 9]
GEOMETRY_GRID_QUICK = 160
GEOMETRY_GRID_FULL = 192

# 单图案测试用更高精度，因为它只跑少量点，没必要太粗。
RCWA_ORDER_SMOKE = [9, 9]
GEOMETRY_GRID_SMOKE = 192

# 收敛测试只对一个代表性图案/波长做。
CONVERGENCE_CODE = 42
CONVERGENCE_WAVELENGTH_NM = 825.0
CONVERGENCE_LEVELS = [
    ("order7_grid160", [7, 7], 160),
    ("order9_grid192", [9, 9], 192),
    ("order11_grid224", [11, 11], 224),
]
EDGE_SHARPNESS = 200.0

# auto 表示 torch 能用 GPU 就用 GPU，否则用 CPU。
RCWA_DEVICE = "auto"

# ===== 输出目录和文件名 =====
# 所有运行结果都放到 results 下面，不再混在代码根目录。
# 这样 Git 里主要放代码，实验输出按类型分区保存。
RESULTS_DIR = "results"
GEOMETRY_DIR = "results/01_geometry"
MATERIAL_DIR = "results/02_materials"
RCWA_DIR = "results/03_rcwa"
SELECTION_DIR = "results/04_selection"
RECON_DIR = "results/05_reconstruction"
REPORT_DIR = "results/06_reports"
LOG_DIR = "results/07_logs"

RUN_TAG = f"{GRID_SIZE}x{GRID_SIZE}"

GEOMETRY_NPZ = f"results/01_geometry/library_geometry_{RUN_TAG}.npz"
GEOMETRY_CSV = f"results/01_geometry/library_geometry_{RUN_TAG}.csv"
MATERIAL_CSV = "results/02_materials/material_qe_assumed.csv"
SMOKE_CSV = f"results/03_rcwa/rcwa_smoke_test_{RUN_TAG}.csv"
CONVERGENCE_CSV = f"results/03_rcwa/rcwa_convergence_test_{RUN_TAG}.csv"
PHI_NPZ = f"results/03_rcwa/library_phi_0级_{RUN_TAG}.npz"
PHI_CSV = f"results/03_rcwa/library_phi_0级_{RUN_TAG}.csv"
PHI_QUICK_NPZ = f"results/03_rcwa/library_phi_0级_{RUN_TAG}_quick.npz"
PHI_QUICK_CSV = f"results/03_rcwa/library_phi_0级_{RUN_TAG}_quick.csv"
PHI_PREVIEW_NPZ = f"results/03_rcwa/library_phi_0级_{RUN_TAG}_preview.npz"
PHI_PREVIEW_CSV = f"results/03_rcwa/library_phi_0级_{RUN_TAG}_preview.csv"
PHI_QUICK_SVG = f"results/03_rcwa/spectra_phi_{RUN_TAG}_quick.svg"
PHI_PREVIEW_SVG = f"results/03_rcwa/spectra_phi_{RUN_TAG}_preview.svg"
PHI_FULL_SVG = f"results/03_rcwa/spectra_phi_{RUN_TAG}_full.svg"
SELECTED_CSV = f"results/04_selection/selected_{SELECTED_FILTER_COUNT}_filters_{RUN_TAG}.csv"
SELECTED_SVG = f"results/04_selection/selected_{SELECTED_FILTER_COUNT}_phi_{RUN_TAG}.svg"
RECON_CSV = f"results/05_reconstruction/single_point_reconstruction_{RUN_TAG}.csv"
RECON_SVG = f"results/05_reconstruction/single_point_reconstruction_{RUN_TAG}.svg"
REPORT_MD = f"results/06_reports/pipeline_report_{RUN_TAG}.md"

INDIVIDUAL_QUICK_DIR = f"results/03_rcwa/spectra_individual_{RUN_TAG}_quick"
INDIVIDUAL_PREVIEW_DIR = f"results/03_rcwa/spectra_individual_{RUN_TAG}_preview"
INDIVIDUAL_FULL_DIR = f"results/03_rcwa/spectra_individual_{RUN_TAG}_full"
INDIVIDUAL_SELECTED_DIR = f"results/04_selection/spectra_individual_{RUN_TAG}_selected"


def nm_to_um(value_nm):
    """nm 转 um。"""
    return value_nm / 1000.0


def derived_params():
    """把常用派生量集中算出来。"""
    largest_hole_diameter_nm = max(HOLE_TOP_DIAMETER_NM, HOLE_BOTTOM_DIAMETER_NM)
    gap_nm = CENTER_DISTANCE_NM - largest_hole_diameter_nm
    period_nm = GRID_SIZE * CENTER_DISTANCE_NM
    residual_silicon_nm = FILM_THICKNESS_NM - HOLE_DEPTH_NM
    return {
        "gap_nm": gap_nm,
        "g_ratio": gap_nm / largest_hole_diameter_nm,
        "largest_hole_diameter_nm": largest_hole_diameter_nm,
        "period_nm": period_nm,
        "period_um": nm_to_um(period_nm),
        "hole_top_radius_um": nm_to_um(HOLE_TOP_DIAMETER_NM / 2.0),
        "hole_bottom_radius_um": nm_to_um(HOLE_BOTTOM_DIAMETER_NM / 2.0),
        "hole_radius_um": nm_to_um(HOLE_TOP_DIAMETER_NM / 2.0),
        "hole_depth_um": nm_to_um(HOLE_DEPTH_NM),
        "film_thickness_um": nm_to_um(FILM_THICKNESS_NM),
        "residual_silicon_nm": residual_silicon_nm,
        "residual_silicon_um": nm_to_um(residual_silicon_nm),
        "na_max": LAMBDA_MIN_NM / period_nm,
        "p_times_na_nm": period_nm * OBJECTIVE_NA,
    }
