"""用 20 个冻结验证场景中心 patch 验收 rank-16 投影和 raw-Phi 测量残差。"""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))
from decoder_v10.calibration import CalibrationRelease
from decoder_v10.data import split_scenes
from decoder_v10.contracts import X_REFERENCE


def settings():
    spec = importlib.util.spec_from_file_location("settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    config = settings()
    train, validation, test = split_scenes(config.ICVL_CACHE)
    with np.load(config.BASIS_PATH, allow_pickle=False) as data:
        basis = np.asarray(data["E_anchor"], dtype=np.float64)
        energy = float(data["rank16_energy_fraction"])
        sampling_contract = json.loads(str(data["sampling_contract"].item()))
        train_manifest = [str(item) for item in data["train_scene_manifest"]]
    assert len(train) == 162 and len(validation) == 20 and len(test) == 20
    assert sampling_contract["validation_or_test_used"] is False
    assert train_manifest == [path.name for path in train]
    orthogonality = float(np.abs(basis.T @ basis - np.eye(16)).max())
    assert orthogonality <= 1e-6

    release = CalibrationRelease(config.CALIBRATION_RELEASE)
    raw_phi = np.asarray(release.response, dtype=np.float64)
    per_scene = []
    for path in validation:
        cube = np.load(path, mmap_mode="r")
        top, left = (cube.shape[0] - 256) // 2, (cube.shape[1] - 256) // 2
        target = np.asarray(cube[top:top + 256, left:left + 256], dtype=np.float64) / X_REFERENCE
        spectra = target.reshape(-1, 121)
        projected = (spectra @ basis) @ basis.T
        projection_residual = float(np.linalg.norm(spectra - projected) / max(np.linalg.norm(spectra), 1e-30))
        projected_cube = projected.reshape(256, 256, 121).transpose(2, 0, 1)
        target_cube = target.transpose(2, 0, 1)
        measurement = np.sum(raw_phi * target_cube, axis=0)
        projected_measurement = np.sum(raw_phi * projected_cube, axis=0)
        measurement_residual = float(
            np.linalg.norm(measurement - projected_measurement) / max(np.linalg.norm(measurement), 1e-30))
        per_scene.append({"scene": path.name, "projection_residual": projection_residual,
                          "raw_phi_measurement_residual": measurement_residual})

    projections = np.asarray([item["projection_residual"] for item in per_scene])
    measurements = np.asarray([item["raw_phi_measurement_residual"] for item in per_scene])
    summary = {
        "projection_median": float(np.median(projections)),
        "projection_p95": float(np.quantile(projections, 0.95)),
        "projection_max": float(projections.max()),
        "raw_phi_measurement_median": float(np.median(measurements)),
        "raw_phi_measurement_p95": float(np.quantile(measurements, 0.95)),
        "raw_phi_measurement_max": float(measurements.max()),
    }
    passed = (summary["projection_median"] <= 0.03 and summary["projection_p95"] <= 0.05
              and summary["raw_phi_measurement_p95"] <= 0.01)
    report = {
        "status": "passed" if passed else "failed", "rank": 16,
        "rank16_training_energy_fraction": energy, "orthogonality_max_error": orthogonality,
        "train_scene_count": 162, "validation_scene_count": 20, "test_scene_count": 20,
        "sampling_contract": sampling_contract, "validation_scene_manifest": [path.name for path in validation],
        "thresholds": {"projection_median": 0.03, "projection_p95": 0.05,
                       "raw_phi_measurement_p95": 0.01},
        "summary": summary, "per_scene": per_scene, "training_started": False,
    }
    destination = ROOT / "04_检查报告" / "V10_rank16真实数据覆盖验收.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not passed:
        raise RuntimeError(f"rank-16 真实覆盖未达到门槛：{summary}")
    print(f"rank-16 真实覆盖通过：{summary}")


if __name__ == "__main__": main()
