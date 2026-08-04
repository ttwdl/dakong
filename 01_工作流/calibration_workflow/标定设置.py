"""固定芯片标定工作流唯一需要手动修改的设置文件。

生成新 release 前，请先修改 ``NEW_RELEASE_NAME``。脚本永远不会覆盖已有目录。
"""

from __future__ import annotations

from pathlib import Path


WORKFLOW_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = WORKFLOW_ROOT / "03_输出"
NEW_RELEASE_NAME = "请修改为新的release名称"
# 检查脚本默认检查当前正式 release；生成新版本后把这里改成新目录名。
RELEASE_TO_CHECK = "release_512x512"

# 下面参数描述当前固定 512x512、121 波段模拟芯片。
SEED = 20260804
BANDS = 121
HEIGHT = 512
WIDTH = 512
WAVELENGTH_START_NM = 400.0
WAVELENGTH_STEP_NM = 5.0
FILTER_PERIOD = 4
RESPONSE_BOUNDS = (0.0, 1.0)
PHASE_GAIN_STD = 0.02       # 同一 4x4 相位共有的制造增益差异。
SMOOTH_SPATIAL_STD = 0.005  # 跨越整片芯片的缓慢空间变化。
PIXEL_GAIN_STD = 0.001      # 单像素制造变化。
BAD_PIXEL_FRACTION = 0.001  # 坏点比例。


def calibration_config() -> dict:
    """检查设置并返回可写入 manifest 的普通字典。"""

    if NEW_RELEASE_NAME.startswith("请修改") or not NEW_RELEASE_NAME.strip():
        raise ValueError("请先在 标定设置.py 中把 NEW_RELEASE_NAME 改成新的 release 名称")
    if any(character in NEW_RELEASE_NAME for character in '<>:"/\\|?*'):
        raise ValueError("NEW_RELEASE_NAME 含 Windows 文件名不允许的字符")
    if (BANDS, HEIGHT, WIDTH, FILTER_PERIOD) != (121, 512, 512, 4):
        raise ValueError("当前正式合同必须保持 121 波段、512x512、4x4 周期")
    lower, upper = RESPONSE_BOUNDS
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("透射率范围必须满足 0 <= lower < upper <= 1")
    if min(PHASE_GAIN_STD, SMOOTH_SPATIAL_STD, PIXEL_GAIN_STD, BAD_PIXEL_FRACTION) < 0:
        raise ValueError("制造变化标准差和坏点比例不能为负")
    return {
        "seed": SEED,
        "bands": BANDS,
        "height": HEIGHT,
        "width": WIDTH,
        "wavelength_start_nm": WAVELENGTH_START_NM,
        "wavelength_step_nm": WAVELENGTH_STEP_NM,
        "filter_period": FILTER_PERIOD,
        "response_bounds": list(RESPONSE_BOUNDS),
        "phase_gain_std": PHASE_GAIN_STD,
        "smooth_spatial_std": SMOOTH_SPATIAL_STD,
        "pixel_gain_std": PIXEL_GAIN_STD,
        "bad_pixel_fraction": BAD_PIXEL_FRACTION,
    }


def release_directory() -> Path:
    calibration_config()
    return (OUTPUT_ROOT / NEW_RELEASE_NAME).resolve()
