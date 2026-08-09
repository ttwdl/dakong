"""V3 Clean 当前使用的 K16 成像和归一化数值。"""

from __future__ import annotations

from .imaging_physics import ImagingConfig


def build_physical_config(noise_levels: tuple[int | None, ...]) -> ImagingConfig:
    """建立运行所需的物理配置；修改实验时由版本号区分结果。"""
    return ImagingConfig(
        bands=121,
        wavelength_start_nm=400.0,
        wavelength_step_nm=5.0,
        filter_count=16,
        filter_period=4,
        filter_side_pixels=1,
        detector_period=4,
        response_reference=1.0,
        x_reference=2768.0400390625,
        y_reference=498793.96875,
        response_units="transmittance",
        response_bounds=(0.0, 1.0),
        read_noise_electrons=5.0,
        noise_levels=noise_levels,
    )
