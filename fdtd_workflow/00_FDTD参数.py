# -*- coding: utf-8 -*-
"""00：独立 GPU FDTD 工作流的唯一参数入口。"""

from dataclasses import dataclass
from pathlib import Path


LUMERICAL_ROOT = Path(r"C:\Program Files\ANSYS Inc\v252\Lumerical")
LUMAPI_PATH = LUMERICAL_ROOT / "api" / "python" / "lumapi.py"
# 直接运行03或05且不写--code时使用这个编号。
RUN_CODE = 50
# 推荐先计算的代表码；--all才会处理0..63全部编码。
FORMAL_CODES = (0, 8, 14, 48, 50, 63)


@dataclass(frozen=True)
class FDTDConfig:
    # 5x5编码超胞：相邻孔中心相距500 nm，完整周期为2500 nm。
    grid_size: int = 5
    site_pitch_nm: float = 500.0

    # SOS结构。z=0是Si/蓝宝石界面，Si顶面位于z=600 nm。
    silicon_thickness_nm: float = 600.0
    hole_depth_nm: float = 300.0
    hole_top_diameter_nm: float = 300.0
    hole_bottom_diameter_nm: float = 180.0

    # FDTD计算区域。蓝宝石从z=0一直延伸进底部PML，表示半无限基底。
    # 改PML距离时优先改z_min_nm/z_max_nm，不要移动Si/蓝宝石界面。
    z_min_nm: float = -1500.0
    z_max_nm: float = 1800.0
    source_z_nm: float = 1000.0
    reflection_monitor_z_nm: float = 1300.0
    transmission_monitor_z_nm: float = -700.0
    # 近场上下通量面包围整个有损Si，用于独立计算吸收A。
    absorption_top_z_nm: float = 650.0
    absorption_bottom_z_nm: float = -50.0

    # 正式局部网格与时域停止条件。04脚本会验证这些参数是否收敛。
    mesh_nm: float = 10.0
    taper_slices: int = 30  # 仅供旧版分层圆柱诊断脚本使用
    mesh_accuracy: int = 3
    simulation_time_fs: float = 4000.0
    # 某些长波长共振衰减较慢；05会按4000->8000->12000 fs自动重试。
    max_simulation_time_fs: float = 12000.0
    auto_shutoff_min: float = 1e-6
    pml_layers: int = 12

    # 正式波段和唯一偏振。05按离散波长逐点运行并支持断点续算。
    wavelength_start_nm: float = 700.0
    wavelength_stop_nm: float = 1000.0
    wavelength_step_nm: float = 5.0
    source_half_span_nm: float = 2.5
    polarization: str = "x"

    # 当前材料先使用Lumerical内置色散；确认晶向后再修改蓝宝石模型。
    silicon_material: str = "Si (Silicon) - Palik"
    sapphire_material: str = "Al2O3 - Palik"
    # 验收阈值：能量余量0.005，配置收敛绝对差0.01。
    gpu_name_contains: str = "RTX 3060"
    energy_tolerance: float = 0.005
    convergence_tolerance: float = 0.01

    @property
    def period_nm(self):
        return self.grid_size * self.site_pitch_nm

    @property
    def residual_silicon_nm(self):
        return self.silicon_thickness_nm - self.hole_depth_nm

    @property
    def hole_top_radius_nm(self):
        return 0.5 * self.hole_top_diameter_nm

    @property
    def hole_bottom_radius_nm(self):
        return 0.5 * self.hole_bottom_diameter_nm

    def wavelengths_nm(self):
        count = round((self.wavelength_stop_nm - self.wavelength_start_nm) / self.wavelength_step_nm)
        return [self.wavelength_start_nm + index * self.wavelength_step_nm for index in range(count + 1)]

    def validate(self):
        if self.grid_size != 5:
            raise ValueError("当前编码库只支持5x5 C4v")
        if not 0 <= RUN_CODE <= 63:
            raise ValueError("RUN_CODE必须在0..63")
        if not 0 < self.hole_depth_nm < self.silicon_thickness_nm:
            raise ValueError("盲孔深度无效")
        if not 0 < self.hole_bottom_diameter_nm <= self.hole_top_diameter_nm:
            raise ValueError("锥台直径无效")
        if self.site_pitch_nm < self.hole_top_diameter_nm:
            raise ValueError("相邻孔发生重叠")
        if self.polarization not in {"x", "y"}:
            raise ValueError("polarization只能是x或y")
        if not self.absorption_bottom_z_nm < 0 < self.absorption_top_z_nm:
            raise ValueError("吸收通量面必须包围硅层")
