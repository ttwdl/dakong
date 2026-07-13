# -*- coding: utf-8 -*-
"""Build an independent Lumerical FDTD model for one 5x5 C4v code."""

import argparse
from dataclasses import replace
from pathlib import Path

from common import (
    FDTDConfig,
    code_to_positions_nm,
    ensure_directories,
    load_lumapi,
    model_path,
    polarization_angle,
    write_manifest,
)


NM = 1e-9


def set_named(fdtd, name, property_name, value):
    fdtd.select(name)
    fdtd.set(property_name, value)


def build_model(code, polarization, config, output=None, show=False):
    config.validate()
    ensure_directories()
    positions = code_to_positions_nm(code, config)
    output = Path(output) if output else model_path(code, polarization)
    output.parent.mkdir(parents=True, exist_ok=True)
    lumapi = load_lumapi()

    period = config.period_nm * NM
    silicon_top = config.silicon_thickness_nm * NM
    hole_bottom_z = config.residual_silicon_nm * NM

    with lumapi.FDTD(hide=not show) as fdtd:
        fdtd.deleteall()

        # 三维计算区域：x/y 周期边界代表无限重复超胞，z 两端使用 PML。
        fdtd.addfdtd()
        fdtd.set("x span", period)
        fdtd.set("y span", period)
        fdtd.set("z min", config.z_min_nm * NM)
        fdtd.set("z max", config.z_max_nm * NM)
        fdtd.set("x min bc", "Periodic")
        fdtd.set("x max bc", "Periodic")
        fdtd.set("y min bc", "Periodic")
        fdtd.set("y max bc", "Periodic")
        fdtd.set("z min bc", "PML")
        fdtd.set("z max bc", "PML")
        fdtd.set("mesh accuracy", 3)
        fdtd.set("simulation time", 4000e-15)
        fdtd.set("auto shutoff min", 1e-6)

        # 蓝宝石覆盖下方 PML；当前使用内置各向同性 Al2O3 色散。
        fdtd.addrect()
        fdtd.set("name", "sapphire_substrate")
        fdtd.set("x span", period)
        fdtd.set("y span", period)
        fdtd.set("z min", config.z_min_nm * NM)
        fdtd.set("z max", 0.0)
        fdtd.set("material", config.sapphire_material)

        # 600 nm 单晶硅器件层。
        fdtd.addrect()
        fdtd.set("name", "silicon_device_layer")
        fdtd.set("x span", period)
        fdtd.set("y span", period)
        fdtd.set("z min", 0.0)
        fdtd.set("z max", silicon_top)
        fdtd.set("material", config.silicon_material)
        fdtd.set("override mesh order from material database", 1)
        fdtd.set("mesh order", 2)

        # Lumerical 2025 R2 没有 addcone；用多层空气圆柱逼近连续锥台盲孔。
        slice_height_nm = config.hole_depth_nm / config.taper_slices
        for slice_index in range(config.taper_slices):
            fraction = (slice_index + 0.5) / config.taper_slices
            diameter_nm = config.hole_bottom_diameter_nm + (
                config.hole_top_diameter_nm - config.hole_bottom_diameter_nm
            ) * fraction
            z_min_nm = config.residual_silicon_nm + slice_index * slice_height_nm
            z_max_nm = z_min_nm + slice_height_nm
            for hole_index, (x_nm, y_nm) in enumerate(positions):
                fdtd.addcircle()
                fdtd.set("name", f"air_h{hole_index:02d}_s{slice_index:02d}")
                fdtd.set("x", x_nm * NM)
                fdtd.set("y", y_nm * NM)
                fdtd.set("radius", 0.5 * diameter_nm * NM)
                fdtd.set("z min", z_min_nm * NM)
                fdtd.set("z max", z_max_nm * NM)
                fdtd.set("material", "<Object defined dielectric>")
                fdtd.set("index", 1.0)
                fdtd.set("override mesh order from material database", 1)
                fdtd.set("mesh order", 1)

        # 只细化孔区，避免整个三维空间使用 10 nm 网格。
        fdtd.addmesh()
        fdtd.set("name", "hole_mesh")
        fdtd.set("x span", period)
        fdtd.set("y span", period)
        fdtd.set("z min", (config.residual_silicon_nm - 20.0) * NM)
        fdtd.set("z max", (config.silicon_thickness_nm + 20.0) * NM)
        fdtd.set("override x mesh", 1)
        fdtd.set("override y mesh", 1)
        fdtd.set("override z mesh", 1)
        fdtd.set("dx", config.mesh_nm * NM)
        fdtd.set("dy", config.mesh_nm * NM)
        fdtd.set("dz", config.mesh_nm * NM)

        # 法向平面波从空气向 -z 入射。
        fdtd.addplane()
        fdtd.set("name", "source")
        fdtd.set("injection axis", "z")
        fdtd.set("direction", "Backward")
        fdtd.set("x span", period)
        fdtd.set("y span", period)
        fdtd.set("z", config.source_z_nm * NM)
        fdtd.set("wavelength start", config.wavelength_start_nm * NM)
        fdtd.set("wavelength stop", config.wavelength_stop_nm * NM)
        fdtd.set("polarization angle", polarization_angle(polarization))

        fdtd.setglobalmonitor("use source limits", 1)
        fdtd.setglobalmonitor("frequency points", 61)

        fdtd.addpower()
        fdtd.set("name", "transmission")
        fdtd.set("monitor type", 7)
        fdtd.set("x span", period)
        fdtd.set("y span", period)
        fdtd.set("z", config.transmission_monitor_z_nm * NM)

        fdtd.addpower()
        fdtd.set("name", "reflection")
        fdtd.set("monitor type", 7)
        fdtd.set("x span", period)
        fdtd.set("y span", period)
        fdtd.set("z", config.reflection_monitor_z_nm * NM)

        fdtd.save(str(output.resolve()))

    manifest = write_manifest(code, polarization, config, positions, output)
    print(f"FDTD model: {output.resolve()}")
    print(f"Manifest: {manifest.resolve()}")
    print(f"code={code}, holes={len(positions)}, polarization={polarization}")
    return output


def parse_args():
    parser = argparse.ArgumentParser(description="Build one independent SOS FDTD model")
    parser.add_argument("--code", type=int, default=0, help="C4v code, 0..63")
    parser.add_argument("--polarization", choices=["x", "y"], default="x")
    parser.add_argument("--mesh-nm", type=float, default=10.0)
    parser.add_argument("--taper-slices", type=int, default=30)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true", help="show the FDTD GUI while building")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = replace(FDTDConfig(), mesh_nm=args.mesh_nm, taper_slices=args.taper_slices)
    build_model(args.code, args.polarization, config, output=args.output, show=args.show)
