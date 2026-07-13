# -*- coding: utf-8 -*-
"""独立 GPU FDTD 工作流的少量公共函数。"""

from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


WORKFLOW_ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fdtd_parameters", WORKFLOW_ROOT / "00_FDTD参数.py")
_parameters = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _parameters
_spec.loader.exec_module(_parameters)
FDTDConfig = _parameters.FDTDConfig
FORMAL_CODES = _parameters.FORMAL_CODES
LUMAPI_PATH = _parameters.LUMAPI_PATH
LUMERICAL_ROOT = _parameters.LUMERICAL_ROOT
RUN_CODE = _parameters.RUN_CODE

MODELS_DIR = WORKFLOW_ROOT / "models"
RESULTS_DIR = WORKFLOW_ROOT / "results"
MANIFESTS_DIR = WORKFLOW_ROOT / "manifests"
STRUCTURES_DIR = WORKFLOW_ROOT / "structures"
LOGS_DIR = WORKFLOW_ROOT / "logs"
TEMP_DIR = WORKFLOW_ROOT / "temp"
SELECTION_DIR = RESULTS_DIR / "selection"
RECONSTRUCTION_DIR = RESULTS_DIR / "reconstruction"
CODE_LIBRARY = WORKFLOW_ROOT / "code_library_5x5_c4v.npz"
NM = 1e-9


def ensure_directories():
    for path in (MODELS_DIR, RESULTS_DIR, MANIFESTS_DIR, STRUCTURES_DIR, LOGS_DIR, TEMP_DIR,
                 SELECTION_DIR, RECONSTRUCTION_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_lumapi(path=LUMAPI_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到Lumerical Python API：{path}")
    spec = importlib.util.spec_from_file_location("lumapi", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wedge_cells(grid_size=5):
    half = grid_size // 2
    return [(x, y) for x in range(half + 1) for y in range(x + 1)]


def c4v_points(x, y):
    return {(sx * a, sy * b) for sx in (-1, 1) for sy in (-1, 1) for a, b in ((x, y), (y, x))}


def code_to_positions_nm(code, config=FDTDConfig()):
    if not 0 <= int(code) <= 63:
        raise ValueError("code必须在0..63")
    points = set()
    for bit, cell in enumerate(wedge_cells(config.grid_size)):
        if (int(code) >> bit) & 1:
            points.update(c4v_points(*cell))
    values = sorted((x * config.site_pitch_nm, y * config.site_pitch_nm) for x, y in points)
    return np.asarray(values, dtype=float).reshape((-1, 2))


def load_code_positions_nm(code, config=FDTDConfig()):
    if not CODE_LIBRARY.exists():
        return code_to_positions_nm(code, config)
    data = np.load(CODE_LIBRARY)
    count = int(data["hole_counts"][int(code)])
    return np.asarray(data["hole_positions_nm"][int(code), :count], dtype=float)


def polarization_angle(name):
    return {"x": 0.0, "y": 90.0}[name]


def model_path(code, config=FDTDConfig(), suffix="formal"):
    if isinstance(config, str):
        return MODELS_DIR / f"code_{int(code):04d}_{config}.fsp"
    return MODELS_DIR / f"code_{int(code):04d}_{config.polarization}_mesh{config.mesh_nm:g}_{suffix}.fsp"


def manifest_path(code, config=FDTDConfig(), suffix="formal"):
    if isinstance(config, str):
        return MANIFESTS_DIR / f"code_{int(code):04d}_{config}.json"
    return MANIFESTS_DIR / f"code_{int(code):04d}_{config.polarization}_mesh{config.mesh_nm:g}_{suffix}.json"


def write_manifest(code, config, positions, output_model, structure_figure=None, suffix="formal"):
    legacy_geometry = False
    if isinstance(config, str):
        legacy_geometry = True
        polarization = config
        config, positions, output_model = positions, output_model, structure_figure
        structure_figure = None
    else:
        polarization = config.polarization
    payload = {
        "solver": "Ansys Lumerical FDTD 2025 R2 GPU",
        "status": "MODEL_BUILT_NOT_SOLVED",
        "code": int(code),
        "polarization": polarization,
        "hole_count": int(len(positions)),
        "hole_positions_nm": positions.tolist(),
        "geometry": ("axial air-cylinder slices" if legacy_geometry
                     else "continuous addcustom revolution frustum"),
        "config": asdict(config),
        "model_file": str(Path(output_model).resolve()),
        "structure_figure": str(Path(structure_figure).resolve()) if structure_figure else None,
    }
    path = manifest_path(code, polarization if legacy_geometry else config, suffix)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_structure_figure(code, config, positions):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle

    ensure_directories()
    output = STRUCTURES_DIR / f"code_{int(code):04d}_structure.png"
    half = config.period_nm / 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    axes[0].add_patch(Rectangle((-half, -half), config.period_nm, config.period_nm,
                                facecolor="#9da5aa", edgecolor="black"))
    for x_nm, y_nm in positions:
        axes[0].add_patch(Circle((x_nm, y_nm), config.hole_top_radius_nm,
                                 facecolor="white", edgecolor="#087f8c", linewidth=1.1))
    axes[0].set(xlim=(-half, half), ylim=(-half, half), aspect="equal",
                xlabel="x (nm)", ylabel="y (nm)", title=f"Code {int(code)} top view")

    width = 1.4 * config.hole_top_radius_nm
    axes[1].add_patch(Rectangle((-width, -200), 2 * width, 200,
                                facecolor="#70a1c5", label="Sapphire"))
    axes[1].add_patch(Rectangle((-width, 0), 2 * width, config.silicon_thickness_nm,
                                facecolor="#737b80", label="Si"))
    cone = [(-config.hole_bottom_radius_nm, config.residual_silicon_nm),
            (-config.hole_top_radius_nm, config.silicon_thickness_nm),
            (config.hole_top_radius_nm, config.silicon_thickness_nm),
            (config.hole_bottom_radius_nm, config.residual_silicon_nm)]
    axes[1].add_patch(Polygon(cone, facecolor="white", edgecolor="#087f8c"))
    axes[1].set(xlim=(-width, width), ylim=(-200, config.silicon_thickness_nm + 100),
                aspect="equal", xlabel="radius direction (nm)", ylabel="z (nm)",
                title="Continuous blind-hole cross-section")
    axes[1].legend(loc="lower right")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def nvidia_gpu_info():
    command = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
               "--format=csv,noheader,nounits"]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    fields = [item.strip() for item in completed.stdout.strip().split(",")]
    return {"name": fields[0], "memory_mib": int(fields[1]), "driver": fields[2]}


def gpu_resource_indices(fdtd):
    count = int(fdtd.getresource("FDTD"))
    return [index for index in range(1, count + 1)
            if str(fdtd.getresource("FDTD", index, "active")) == "1"
            and "GPU" in str(fdtd.getresource("FDTD", index, "device type")).upper()]


def require_gpu_resource(fdtd):
    indices = gpu_resource_indices(fdtd)
    if not indices:
        raise RuntimeError("FDTD没有启用GPU计算资源；禁止回退CPU")
    return indices
