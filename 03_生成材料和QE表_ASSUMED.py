# -*- coding: utf-8 -*-
"""
03_生成材料和QE表_ASSUMED.py

生成第一版材料和相机 QE 表。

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


def assumed_si_n(wl_nm):
    """估算 a-Si 折射率。"""
    return 3.72 - 0.00055 * (wl_nm - 700.0)


def assumed_si_k(wl_nm):
    """估算 a-Si 消光系数。短波吸收更强，长波吸收更弱。"""
    return max(0.006, 0.035 - 0.00010 * (wl_nm - 700.0))


def assumed_sio2_n(wl_nm):
    """估算 SiO2 衬底折射率。"""
    return 1.455 - 0.000015 * (wl_nm - 700.0)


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
                f"{assumed_sio2_n(wl):.6f}",
                f"{assumed_camera_qe(wl):.6f}",
                "ASSUMED",
                "默认估算数据；后续应替换为椭偏 n,k 和相机 QE 实测值",
            ])

    print("=== 03 生成材料和 QE 表 ===")
    print(f"已生成：{p['MATERIAL_CSV']}")
    print("数据状态：ASSUMED")
    print("这些数据只用于跑通流程，不是最终实测结论。")


if __name__ == "__main__":
    main()
