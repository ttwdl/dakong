# -*- coding: utf-8 -*-
"""
00_参数总表.py

这个文件是完整流程的“总开关”。

后面的脚本都从这里读取参数，避免每个脚本里各写一套数字。

单位约定：
    给人看的尺寸用 nm。
    RCWA 计算内部用 um。

当前名义平台：
    SOS = 600 nm Si(100) 器件层 / 蓝宝石衬底
    锥形孔上口直径 D_top = 300 nm
    锥形孔底部直径 D_bottom = 180 nm（tau = 0.6）
    孔深 h = 300 nm
    网格中心距 a = 500 nm
    膜总厚 d = 600 nm
    物镜 NA = 0.25

注意：
    蓝宝石切向、双折射张量、单晶硅 n/k 和 QE 当前仍是筛选暂定数据。
    拿到供应商晶向和椭偏数据后，应先替换 03 脚本中的材料表，再做最终仿真。

以后自己修改参数时：
    1. 材料平台、晶向、孔径、孔深、孔距和膜厚只改本文件对应分区。
    2. 修改后依次直接运行 01_G0口径检查.py、02_建立1024个C4v几何库.py、
       03_生成材料和QE表_ASSUMED.py。
    3. 直接运行 11_RCWA算法诊断.py 做新模型的上界收敛；不要沿用旧模型结果。
    4. 收敛和商业求解器校验通过后，再运行 05_ToRCWA建立0级Phi库.py full。
"""

import numpy as np


# ===== 材料平台 =====
# 这些字段用于报告和检查，不直接代替材料色散表。
MATERIAL_PLATFORM = "SOS"
DEVICE_LAYER_MATERIAL = "single_crystal_silicon"
SILICON_ORIENTATION = "(100)"
SUBSTRATE_MATERIAL = "sapphire"
# SOS 供应商可能提供不同蓝宝石切向；未拿到规格前不能擅自写死。
SAPPHIRE_CUT = "TBD_FROM_SUPPLIER"
# 当前 RCWA 只能使用标量衬底折射率；最终张量模型由 COMSOL/FDTD 复核。
SUBSTRATE_OPTICAL_MODEL = "provisional_ordinary_index_scalar"

# ===== 几何参数（以后主要改这一段） =====
# 使用“锥台形盲孔”，不是底部缩到零的理想尖锥。
#
# D_top：
#     孔在空气入射面这一侧的直径，也就是孔口直径。
# D_bottom：
#     孔到达深度 h 时的直径，也就是盲孔底部直径。
# tau = D_bottom / D_top：0 是尖锥，1 是直壁圆柱；飞秒盲孔名义值先取 0.6。
HOLE_TOP_DIAMETER_NM = 300.0
HOLE_TAPER_RATIO = 0.60
HOLE_BOTTOM_DIAMETER_NM = HOLE_TOP_DIAMETER_NM * HOLE_TAPER_RATIO

# 兼容旧脚本里的 D 写法：这里的 D 默认代表上口直径。
HOLE_DIAMETER_NM = HOLE_TOP_DIAMETER_NM
HOLE_DEPTH_NM = 300.0       # 盲孔深度；必须小于硅器件层厚度
CENTER_DISTANCE_NM = 500.0  # 相邻候选孔位中心距；gap = a - D_top
GRID_SIZE = 5               # 5x5 超胞；超胞周期 P = GRID_SIZE * a
FILM_THICKNESS_NM = 600.0   # SOS 单晶硅器件层厚度，不包含蓝宝石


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
# quick 用来快速看谱线；full 是候选生产设置，正式全库前仍须针对 SOS 重新收敛。
# order=[15,15] 表示 x/y 各保留 -15...+15，共 31x31 个二维 Fourier 模式。
RCWA_ORDER_QUICK = [7, 7]
RCWA_ORDER_FULL = [15, 15]
GEOMETRY_GRID_QUICK = 160
GEOMETRY_GRID_FULL = 240
# 这两个 full 数值目前只是可运行起点，不表示新 SOS 已完成收敛裁决。
RCWA_FULL_NUMERICAL_STATUS = "PROVISIONAL_REQUIRES_SOS_CONVERGENCE"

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

# 每次改变材料平台或关键几何，输出文件名也随之变化，防止旧模型断点被误用。
RUN_TAG = (
    f"{GRID_SIZE}x{GRID_SIZE}_{MATERIAL_PLATFORM}"
    f"_a{CENTER_DISTANCE_NM:g}_D{HOLE_TOP_DIAMETER_NM:g}"
    f"_tau{HOLE_TAPER_RATIO:g}_h{HOLE_DEPTH_NM:g}_d{FILM_THICKNESS_NM:g}"
)

GEOMETRY_NPZ = f"results/01_geometry/library_geometry_{RUN_TAG}.npz"
GEOMETRY_CSV = f"results/01_geometry/library_geometry_{RUN_TAG}.csv"
MATERIAL_CSV = "results/02_materials/material_qe_assumed_sos.csv"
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
    if FILM_THICKNESS_NM <= 0 or HOLE_DEPTH_NM <= 0:
        raise ValueError("硅层厚度和孔深必须为正数")
    if HOLE_DEPTH_NM >= FILM_THICKNESS_NM:
        raise ValueError("盲孔深度必须小于硅器件层厚度")
    if not 0.0 <= HOLE_TAPER_RATIO <= 1.0:
        raise ValueError("HOLE_TAPER_RATIO 必须在 0 到 1 之间")
    largest_hole_diameter_nm = max(HOLE_TOP_DIAMETER_NM, HOLE_BOTTOM_DIAMETER_NM)
    gap_nm = CENTER_DISTANCE_NM - largest_hole_diameter_nm
    if gap_nm < 0:
        raise ValueError("孔发生重叠：CENTER_DISTANCE_NM 必须不小于最大孔径")
    period_nm = GRID_SIZE * CENTER_DISTANCE_NM
    residual_silicon_nm = FILM_THICKNESS_NM - HOLE_DEPTH_NM
    return {
        "gap_nm": gap_nm,
        "g_ratio": gap_nm / largest_hole_diameter_nm,
        "hole_taper_ratio": HOLE_TAPER_RATIO,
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
