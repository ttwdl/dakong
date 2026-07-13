# -*- coding: utf-8 -*-
"""03：建立一个使用连续自定义锥台的独立GPU FDTD模型。"""

from dataclasses import replace
from pathlib import Path

from common import (
    FDTDConfig, FORMAL_CODES, NM, RUN_CODE, ensure_directories, load_code_positions_nm, load_lumapi,
    model_path, polarization_angle, save_structure_figure, write_manifest,
)

# ======================== 直接运行参数区 ========================
# False：只建立BUILD_CODE；True：顺序建立0..63全部模型。
BUILD_ALL_CODES = False
# True：只建立00_FDTD参数.py中FORMAL_CODES列出的代表码。
BUILD_FORMAL_CODES = True
BUILD_CODE = RUN_CODE
# None表示读取00_FDTD参数.py中的mesh_nm；也可直接写成15.0、10.0或7.5。
BUILD_MESH_NM = None
# True会显示Lumerical窗口；批量建立时建议保持False。
SHOW_LUMERICAL = False
# ================================================================


def add_continuous_hole(fdtd, name, x_nm, y_nm, config):
    """用旋转自定义曲线建立连续空气锥台。方程坐标单位为nm。"""
    slope = (config.hole_top_radius_nm - config.hole_bottom_radius_nm) / config.hole_depth_nm
    center_radius = 0.5 * (config.hole_top_radius_nm + config.hole_bottom_radius_nm)
    radius_equation = f"{center_radius:g}+{slope:.12g}*x"
    fdtd.addcustom()
    fdtd.set("name", name)
    fdtd.set("create 3D object by", "revolution")
    fdtd.set("equation units", "nm")
    fdtd.set("equation 1", radius_equation)
    fdtd.set("x min", 0.0)
    fdtd.set("x max", config.hole_depth_nm)
    fdtd.set("x", x_nm * NM)
    fdtd.set("y", y_nm * NM)
    fdtd.set("z", (config.residual_silicon_nm + 0.5 * config.hole_depth_nm) * NM)
    fdtd.set("first axis", "z")
    fdtd.set("material", "<Object defined dielectric>")
    fdtd.set("index", 1.0)
    fdtd.set("override mesh order from material database", 1)
    fdtd.set("mesh order", 1)


def add_xy_monitor(fdtd, name, z_nm, period_nm):
    fdtd.addpower()
    fdtd.set("name", name)
    fdtd.set("monitor type", 7)
    fdtd.set("x span", period_nm * NM)
    fdtd.set("y span", period_nm * NM)
    fdtd.set("z", z_nm * NM)


def build_model(code=RUN_CODE, config=FDTDConfig(), output=None, suffix="formal", show=False):
    """建立一个code；不依赖其他模型文件，可直接单独运行。"""
    config.validate()
    ensure_directories()
    positions = load_code_positions_nm(code, config)
    structure = save_structure_figure(code, config, positions)
    output = Path(output) if output else model_path(code, config, suffix)
    lumapi = load_lumapi()
    with lumapi.FDTD(hide=not show) as fdtd:
        fdtd.deleteall()
        fdtd.addfdtd()
        fdtd.set("x span", config.period_nm * NM)
        fdtd.set("y span", config.period_nm * NM)
        fdtd.set("z min", config.z_min_nm * NM)
        fdtd.set("z max", config.z_max_nm * NM)
        for side in ("x min", "x max", "y min", "y max"):
            fdtd.set(f"{side} bc", "Periodic")
        fdtd.set("z min bc", "PML")
        fdtd.set("z max bc", "PML")
        fdtd.set("mesh accuracy", config.mesh_accuracy)
        fdtd.set("simulation time", config.simulation_time_fs * 1e-15)
        fdtd.set("auto shutoff min", config.auto_shutoff_min)
        fdtd.set("pml layers", config.pml_layers)

        fdtd.addrect()
        fdtd.set("name", "sapphire_substrate")
        fdtd.set("x span", config.period_nm * NM)
        fdtd.set("y span", config.period_nm * NM)
        fdtd.set("z min", config.z_min_nm * NM)
        fdtd.set("z max", 0.0)
        fdtd.set("material", config.sapphire_material)

        fdtd.addrect()
        fdtd.set("name", "silicon_device_layer")
        fdtd.set("x span", config.period_nm * NM)
        fdtd.set("y span", config.period_nm * NM)
        fdtd.set("z min", 0.0)
        fdtd.set("z max", config.silicon_thickness_nm * NM)
        fdtd.set("material", config.silicon_material)
        fdtd.set("override mesh order from material database", 1)
        fdtd.set("mesh order", 2)

        for index, (x_nm, y_nm) in enumerate(positions):
            add_continuous_hole(fdtd, f"air_hole_{index:02d}", x_nm, y_nm, config)
        if len(positions):
            fdtd.select("air_hole_00")
            if str(fdtd.get("create 3D object by")) != "revolution":
                raise RuntimeError("连续锥台没有使用旋转模式")
            if abs(float(fdtd.get("z")) / NM -
                   (config.residual_silicon_nm + 0.5 * config.hole_depth_nm)) > 1e-6:
                raise RuntimeError("连续锥台轴向位置自检失败")

        fdtd.addmesh()
        fdtd.set("name", "hole_mesh")
        fdtd.set("x span", config.period_nm * NM)
        fdtd.set("y span", config.period_nm * NM)
        fdtd.set("z min", (config.residual_silicon_nm - 20) * NM)
        fdtd.set("z max", (config.silicon_thickness_nm + 20) * NM)
        for axis in "xyz":
            fdtd.set(f"override {axis} mesh", 1)
            fdtd.set(f"d{axis}", config.mesh_nm * NM)

        fdtd.addplane()
        fdtd.set("name", "source")
        fdtd.set("injection axis", "z")
        fdtd.set("direction", "Backward")
        fdtd.set("x span", config.period_nm * NM)
        fdtd.set("y span", config.period_nm * NM)
        fdtd.set("z", config.source_z_nm * NM)
        fdtd.set("wavelength start", config.wavelength_start_nm * NM)
        fdtd.set("wavelength stop", config.wavelength_stop_nm * NM)
        fdtd.set("polarization angle", polarization_angle(config.polarization))

        for name, z_nm in (("reflection", config.reflection_monitor_z_nm),
                           ("transmission", config.transmission_monitor_z_nm),
                           ("absorption_top", config.absorption_top_z_nm),
                           ("absorption_bottom", config.absorption_bottom_z_nm)):
            add_xy_monitor(fdtd, name, z_nm, config.period_nm)
        fdtd.setglobalmonitor("use source limits", 1)
        fdtd.setglobalmonitor("frequency points", 1)
        fdtd.save(str(output.resolve()))

    manifest = write_manifest(code, config, positions, output, structure, suffix)
    print(f"FDTD模型：{output.resolve()}")
    print(f"参数清单：{manifest.resolve()}")
    return output


if __name__ == "__main__":
    cfg = FDTDConfig()
    if BUILD_MESH_NM is not None:
        cfg = replace(cfg, mesh_nm=float(BUILD_MESH_NM))
    if BUILD_ALL_CODES and BUILD_FORMAL_CODES:
        raise ValueError("BUILD_ALL_CODES和BUILD_FORMAL_CODES不能同时为True")
    codes = range(64) if BUILD_ALL_CODES else (FORMAL_CODES if BUILD_FORMAL_CODES else (BUILD_CODE,))
    for code in codes:
        print(f"开始建立code {code}/63")
        build_model(code, cfg, show=SHOW_LUMERICAL)
