# -*- coding: utf-8 -*-
"""
rcwa_common.py

这个文件放 RCWA 脚本共用的小函数。

它不是工业化框架，只是为了避免 04 和 05 复制大段代码。
注释尽量直白。
"""

from pathlib import Path
import csv
import runpy
import numpy as np


ROOT = Path(__file__).resolve().parent


def load_params():
    """读取 00_参数总表.py。"""
    return runpy.run_path(str(ROOT / "00_参数总表.py"))


def make_output_dirs():
    """创建结果分类目录。重复运行不会报错。"""
    p = load_params()
    for key in [
        "GEOMETRY_DIR",
        "MATERIAL_DIR",
        "RCWA_DIR",
        "SELECTION_DIR",
        "RECON_DIR",
        "REPORT_DIR",
        "LOG_DIR",
    ]:
        (ROOT / p[key]).mkdir(parents=True, exist_ok=True)


def output_path(param_name):
    """把参数表里的输出文件名转成绝对路径，并确保父目录存在。"""
    p = load_params()
    path = ROOT / p[param_name]
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_geometry_library():
    """读取 02 生成的几何库。"""
    p = load_params()
    filename = ROOT / p["GEOMETRY_NPZ"]
    if not filename.exists():
        raise FileNotFoundError("缺少几何库，请先运行 02_建立1024个C4v几何库.py")
    data = np.load(filename)
    return data


def load_material_table():
    """读取 03 生成的材料/QE 表。"""
    p = load_params()
    filename = ROOT / p["MATERIAL_CSV"]
    if not filename.exists():
        raise FileNotFoundError(f"缺少材料/QE 表 {p['MATERIAL_CSV']}，请先运行 03_生成材料和QE表_ASSUMED.py")

    rows = []
    with open(filename, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    table = {}
    for row in rows:
        wl = float(row["wavelength_nm"])
        table[wl] = {
            "si_n": float(row["si_n"]),
            "si_k": float(row["si_k"]),
            "substrate_n": float(row["substrate_n"]),
            "camera_QE": float(row["camera_QE"]),
            "data_status": row["data_status"].strip(),
        }
    return table


def material_row_at_wavelength(wavelength_nm):
    """从当前材料表读取或线性插值指定波长的 n、k、衬底和 QE。"""
    wavelength_nm = float(wavelength_nm)
    table = load_material_table()
    if wavelength_nm in table:
        return dict(table[wavelength_nm])
    wavelengths = np.array(sorted(table), dtype=float)
    result = {
        key: float(np.interp(wavelength_nm, wavelengths, [table[value][key] for value in wavelengths]))
        for key in ["si_n", "si_k", "substrate_n", "camera_QE"]
    }
    result["data_status"] = "ASSUMED_INTERPOLATED"
    return result


def choose_device(torch_module):
    """选择 RCWA 计算设备。"""
    p = load_params()
    if p["RCWA_DEVICE"] == "auto":
        return torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")
    return torch_module.device(p["RCWA_DEVICE"])


def make_hole_mask_from_geo(torch, geo, positions_nm, hole_count, period_um, radius_um, grid_n, device):
    """
    根据一个 code 的孔坐标和指定半径，生成某一薄层的孔掩膜。

    mask = 1 表示空气孔。
    mask = 0 表示硅。

    几何库里的孔坐标以超胞中心为原点。
    torcwa 的几何坐标在 [0, P] 范围内，所以要平移 P/2。
    """
    mask = torch.zeros((grid_n, grid_n), dtype=torch.float32, device=device)

    # 锥形孔底部可能收缩到 0 nm。
    # 半径为 0 时没有实际空气孔，直接返回全 0 mask。
    if radius_um <= 0.0:
        return mask

    for i in range(int(hole_count)):
        x_nm = float(positions_nm[i, 0])
        y_nm = float(positions_nm[i, 1])
        center_x_um = period_um / 2.0 + x_nm / 1000.0
        center_y_um = period_um / 2.0 + y_nm / 1000.0
        one_hole = geo.circle(radius_um, center_x_um, center_y_um)
        mask = torch.maximum(mask, one_hole)
    return mask


def taper_radius_um(slice_index, slice_count, top_radius_um, bottom_radius_um):
    """
    计算锥形孔第 slice_index 层使用的半径。

    RCWA 每一层只能放一个固定横截面。
    所以把连续锥形孔切成很多薄层，每层用该层中间位置的半径代表。

    slice_index = 0 表示最靠近空气入射面的一层。
    slice_index = slice_count - 1 表示最靠近盲孔底部的一层。
    """
    z_fraction = (slice_index + 0.5) / slice_count
    return top_radius_um + (bottom_radius_um - top_radius_um) * z_fraction


def rcwa_wavelength_nm(nominal_wavelength_nm, period_nm=None):
    """
    返回 RCWA 实际使用的波长。

    名义输出波长仍然可以是 700 nm。
    但如果某个波长刚好等于 P / m，某个衍射级会在输出侧掠射，
    高阶 RCWA 可能出现奇异矩阵。这里把精确奇点轻微偏移 0.1 nm。

    当前 P = 1500 nm，所以 750 nm = P/2 是一个典型例子。
    """
    p = load_params()
    if period_nm is None:
        period_nm = p["derived_params"]()["period_nm"]
    period_nm = float(period_nm)
    wl = float(nominal_wavelength_nm)
    for order_index in range(1, 20):
        rayleigh_wl = period_nm / order_index
        if abs(wl - rayleigh_wl) < 1e-9:
            return wl + p["RAYLEIGH_NUDGE_NM"]
    return wl


def calculate_t00_for_one_case(
    code,
    wavelength_nm,
    material_row,
    positions_nm,
    hole_count,
    rcwa_order,
    grid_n,
    period_nm=None,
    hole_top_diameter_nm=None,
    hole_bottom_diameter_nm=None,
    hole_depth_nm=None,
    film_thickness_nm=None,
    taper_slice_count=None,
    return_details=False,
    device_name=None,
    _allow_stabilization=True,
):
    """
    对一个 code、一个波长，计算 0 级透射。

    返回值：
        T00_s_into_substrate
        T00_p_into_substrate

    这里的“into_substrate”很重要：
        光从空气入射；
        穿过锥形盲孔层和残余硅层；
        输出到半无限衬底侧（当前正式配置为蓝宝石）；
        取输出侧的 0 级透射。
    """
    import torch
    import torcwa

    p = load_params()
    d = p["derived_params"]()
    device = torch.device(device_name) if device_name else choose_device(torch)

    dtype = torch.complex64
    if period_nm is None:
        period_nm = d["period_nm"]
    if hole_top_diameter_nm is None:
        hole_top_diameter_nm = p["HOLE_TOP_DIAMETER_NM"]
    if hole_bottom_diameter_nm is None:
        hole_bottom_diameter_nm = p["HOLE_BOTTOM_DIAMETER_NM"]
    if hole_depth_nm is None:
        hole_depth_nm = p["HOLE_DEPTH_NM"]
    if film_thickness_nm is None:
        film_thickness_nm = p["FILM_THICKNESS_NM"]
    if taper_slice_count is None:
        taper_slice_count = p["TAPER_SLICE_COUNT"]

    period_nm = float(period_nm)
    hole_top_diameter_nm = float(hole_top_diameter_nm)
    hole_bottom_diameter_nm = float(hole_bottom_diameter_nm)
    hole_depth_nm = float(hole_depth_nm)
    film_thickness_nm = float(film_thickness_nm)
    taper_slice_count = int(taper_slice_count)
    if period_nm <= 0 or hole_depth_nm <= 0 or film_thickness_nm <= 0:
        raise ValueError("period, hole depth, and film thickness must be positive")
    if hole_depth_nm >= film_thickness_nm:
        raise ValueError("blind-hole depth must be smaller than film thickness")
    if hole_top_diameter_nm < 0 or hole_bottom_diameter_nm < 0:
        raise ValueError("hole diameters cannot be negative")
    if taper_slice_count < 1:
        raise ValueError("taper_slice_count must be positive")

    actual_wavelength_nm = rcwa_wavelength_nm(wavelength_nm, period_nm=period_nm)
    wavelength_um = actual_wavelength_nm / 1000.0
    period_um = period_nm / 1000.0
    h_um = hole_depth_nm / 1000.0
    residual_um = (film_thickness_nm - hole_depth_nm) / 1000.0
    top_radius_um = hole_top_diameter_nm / 2000.0
    bottom_radius_um = hole_bottom_diameter_nm / 2000.0

    si_n_complex = complex(material_row["si_n"], material_row["si_k"])
    eps_si = si_n_complex * si_n_complex
    eps_air = 1.0 + 0.0j
    eps_substrate = material_row["substrate_n"] * material_row["substrate_n"]

    eps_si_tensor = torch.as_tensor(eps_si, dtype=dtype, device=device)
    eps_air_tensor = torch.as_tensor(eps_air, dtype=dtype, device=device)

    geo = torcwa.geometry(
        Lx=period_um,
        Ly=period_um,
        nx=grid_n,
        ny=grid_n,
        edge_sharpness=p["EDGE_SHARPNESS"],
        dtype=torch.float32,
        device=device,
    )

    sim = torcwa.rcwa(
        freq=1.0 / wavelength_um,
        order=rcwa_order,
        L=[period_um, period_um],
        dtype=dtype,
        device=device,
    )
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=eps_substrate)
    sim.set_incident_angle(0.0, 0.0)

    # ===== 锥形盲孔层 =====
    # 真实锥形孔的半径会沿 z 方向连续变化。
    # RCWA 里不能直接写“连续变化”，所以把 h 分成 taper_slice_count 个薄层。
    # 每一层厚度相等，但孔半径按深度逐步从 top_radius_um 变到 bottom_radius_um。
    one_slice_thickness_um = h_um / taper_slice_count
    for slice_index in range(taper_slice_count):
        radius_um = taper_radius_um(slice_index, taper_slice_count, top_radius_um, bottom_radius_um)
        mask = make_hole_mask_from_geo(
            torch=torch,
            geo=geo,
            positions_nm=positions_nm,
            hole_count=hole_count,
            period_um=period_um,
            radius_um=radius_um,
            grid_n=grid_n,
            device=device,
        )
        mask_c = mask.to(dtype)
        eps_pattern = eps_si_tensor * (1.0 - mask_c) + eps_air_tensor * mask_c
        sim.add_layer(thickness=one_slice_thickness_um, eps=eps_pattern)

    # ===== 残余硅板 =====
    # 盲孔没有打穿整层膜，所以 h 下面还有 d-h 的完整硅层。
    sim.add_layer(thickness=residual_um, eps=eps_si)
    sim.solve_global_smatrix()

    orders = torch.tensor([[0, 0]], dtype=torch.int64, device=device)
    s_amp = sim.S_parameters(
        orders,
        direction="forward",
        port="transmission",
        polarization="ss",
        power_norm=True,
    )
    p_amp = sim.S_parameters(
        orders,
        direction="forward",
        port="transmission",
        polarization="pp",
        power_norm=True,
    )

    s_amplitude = complex(s_amp.detach().cpu().numpy()[0])
    p_amplitude = complex(p_amp.detach().cpu().numpy()[0])
    t_s = float(abs(s_amplitude) ** 2)
    t_p = float(abs(p_amplitude) ** 2)

    # 数值误差可能造成 1.000001 这种很小越界；大越界通常是孤立矩阵奇异点。
    if t_s < -1e-6 or t_p < -1e-6 or t_s > 1.05 or t_p > 1.05:
        if _allow_stabilization:
            # 释放本次失稳求解占用的张量，再在名义波长两侧各偏移 0.1 nm。
            # 双侧平均比单纯截断到 [0,1] 更可审计，也避免人为制造平台值。
            del sim, geo, s_amp, p_amp
            if device.type == "cuda":
                torch.cuda.empty_cache()
            offset_nm = float(p["RAYLEIGH_NUDGE_NM"])
            retry_details = []
            for retry_wavelength in [float(wavelength_nm) - offset_nm, float(wavelength_nm) + offset_nm]:
                retry_details.append(calculate_t00_for_one_case(
                    code=code,
                    wavelength_nm=retry_wavelength,
                    material_row=material_row_at_wavelength(retry_wavelength),
                    positions_nm=positions_nm,
                    hole_count=hole_count,
                    rcwa_order=rcwa_order,
                    grid_n=grid_n,
                    period_nm=period_nm,
                    hole_top_diameter_nm=hole_top_diameter_nm,
                    hole_bottom_diameter_nm=hole_bottom_diameter_nm,
                    hole_depth_nm=hole_depth_nm,
                    film_thickness_nm=film_thickness_nm,
                    taper_slice_count=taper_slice_count,
                    return_details=True,
                    device_name=str(device),
                    _allow_stabilization=False,
                ))
            t_s_stable = 0.5 * sum(item["T_s"] for item in retry_details)
            t_p_stable = 0.5 * sum(item["T_p"] for item in retry_details)
            print(
                f"警告：code={code}, nominal wl={wavelength_nm:.1f} nm 出现孤立数值奇异；"
                f"已用 {wavelength_nm-offset_nm:.1f}/{wavelength_nm+offset_nm:.1f} nm 双侧平均稳定化。",
                flush=True,
            )
            if return_details:
                return {
                    **retry_details[0],
                    "T_s": t_s_stable,
                    "T_p": t_p_stable,
                    "s_amplitude": 0.5 * sum(item["s_amplitude"] for item in retry_details),
                    "p_amplitude": 0.5 * sum(item["p_amplitude"] for item in retry_details),
                    "actual_wavelength_nm": float(wavelength_nm),
                    "stabilized": True,
                    "stabilization_wavelengths_nm": [item["actual_wavelength_nm"] for item in retry_details],
                    "raw_unphysical_T_s": t_s,
                    "raw_unphysical_T_p": t_p,
                }
            return t_s_stable, t_p_stable
        raise RuntimeError(
            f"RCWA 结果超出物理范围：code={code}, wl={wavelength_nm}, T_s={t_s}, T_p={t_p}"
        )

    t_s = min(1.0, max(0.0, t_s))
    t_p = min(1.0, max(0.0, t_p))
    if return_details:
        return {
            "T_s": t_s,
            "T_p": t_p,
            "s_amplitude": s_amplitude,
            "p_amplitude": p_amplitude,
            "actual_wavelength_nm": actual_wavelength_nm,
            "period_nm": period_nm,
            "hole_top_diameter_nm": hole_top_diameter_nm,
            "hole_bottom_diameter_nm": hole_bottom_diameter_nm,
            "hole_depth_nm": hole_depth_nm,
            "film_thickness_nm": film_thickness_nm,
            "taper_slice_count": taper_slice_count,
            "device": str(device),
            "stabilized": False,
            "stabilization_wavelengths_nm": [],
        }
    return t_s, t_p
