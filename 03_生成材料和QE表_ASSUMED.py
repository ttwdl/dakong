# -*- coding: utf-8 -*-
"""
03_生成材料和QE表_ASSUMED.py

生成 SOS（Si(100)/蓝宝石）筛选阶段的材料和相机 QE 表。

这些数据用于跑通完整流程，状态标记为 ASSUMED。
它们不是椭偏实测数据，也不是最终相机标定。
报告里会明确写明这一点。
"""

import csv
import runpy
from pathlib import Path
import numpy as np
from rcwa_common import make_output_dirs


ROOT = Path(__file__).resolve().parent


SI_WAVELENGTH_NM = np.array([700, 750, 800, 850, 900, 950, 1000], dtype=float)
SI_N_ASSUMED = np.array([3.78, 3.72, 3.68, 3.64, 3.61, 3.59, 3.57], dtype=float)
SI_K_ASSUMED = np.array([0.017, 0.010, 0.006, 0.0035, 0.0020, 0.0010, 0.0005], dtype=float)


def assumed_si_n(wl_nm):
    """单晶 Si(100) 折射率暂定表；最终应替换为所购晶圆的椭偏数据。"""
    return float(np.interp(wl_nm, SI_WAVELENGTH_NM, SI_N_ASSUMED))


def assumed_si_k(wl_nm):
    """单晶 Si(100) 消光系数暂定表；k 越大表示材料吸收越强。"""
    return float(np.interp(wl_nm, SI_WAVELENGTH_NM, SI_K_ASSUMED))


def assumed_sapphire_ordinary_n(wl_nm):
    """蓝宝石普通光折射率暂定值；RCWA 暂用标量，最终需做张量复核。"""
    wavelength_um = wl_nm / 1000.0
    wavelength_sq = wavelength_um ** 2
    n_sq = (
        1.0
        + 1.4313493 * wavelength_sq / (wavelength_sq - 0.0726631 ** 2)
        + 0.65054713 * wavelength_sq / (wavelength_sq - 0.1193242 ** 2)
        + 5.3414021 * wavelength_sq / (wavelength_sq - 18.028251 ** 2)
    )
    return float(np.sqrt(n_sq))


def assumed_camera_qe(wl_nm):
    """估算硅相机 QE。长波端下降。"""
    return max(0.18, 0.82 - 0.0013 * (wl_nm - 700.0))


def main():
    p = runpy.run_path(str(ROOT / "00_参数总表.py"))
    make_output_dirs()
    wavelengths = p["WAVELENGTHS_NM"]

    with open(ROOT / p["MATERIAL_CSV"], "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["wavelength_nm", "si_n", "si_k", "substrate_n", "camera_QE", "data_status", "note"])
        for wl in wavelengths:
            writer.writerow([
                f"{wl:.1f}",
                f"{assumed_si_n(wl):.6f}",
                f"{assumed_si_k(wl):.6f}",
                f"{assumed_sapphire_ordinary_n(wl):.6f}",
                f"{assumed_camera_qe(wl):.6f}",
                "ASSUMED_SOS_SCALAR",
                "Si(100)/蓝宝石暂定数据；蓝宝石先用普通光标量，后续替换供应商晶向、张量色散、椭偏n/k和QE",
            ])

    print("=== 03 生成材料和 QE 表 ===")
    print(f"已生成：{p['MATERIAL_CSV']}")
    print("平台：SOS = Si(100) / sapphire")
    print("数据状态：ASSUMED_SOS_SCALAR")
    print("这些数据用于筛选；最终需替换供应商晶向、张量色散、椭偏 n/k 和 QE。")


if __name__ == "__main__":
    main()
