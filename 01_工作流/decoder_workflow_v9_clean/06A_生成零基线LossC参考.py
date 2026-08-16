"""用全部训练场景的中心 patch 冻结 V9 零基线 Loss C 参考单位。

measurement 使用无噪声测量信号本身的量级，不能再使用严格为零的物理初值
测量残差。其余组件使用同一批 patch 的 physical_initial 误差。验证和测试场景
不会被读取。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v9.calibration import load_calibration_release  # noqa: E402
from decoder_v9.data import K16PatchDataset, collate_k16, split_cache_scenes  # noqa: E402
from decoder_v9.models.common_blocks import physical_initial  # noqa: E402
from decoder_v9.objectives import LOSS_NAMES, charbonnier, raw_components  # noqa: E402
from decoder_v9.physical_config import build_physical_config  # noqa: E402
from decoder_v9.experiment import load_user_settings  # noqa: E402


OUTPUT = ROOT / "02_配置" / "运行数据" / "损失参考值_patch256_v9.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    settings = load_user_settings()
    cache = Path(settings.DATASET_CACHE)
    release_root = Path(settings.CALIBRATION_RELEASE)
    train_paths, loss_reference_paths, _ = split_cache_scenes(cache)
    # split_cache_scenes 的训练优化部分和旧的 loss-reference 保留部分都属于训练集。
    all_training_paths = [*train_paths, *loss_reference_paths]
    if len(all_training_paths) != 162:
        raise RuntimeError(f"V9 训练场景应为162个，实际={len(all_training_paths)}")

    positions = []
    for index, path in enumerate(all_training_paths):
        height, width, bands = np.load(path, mmap_mode="r").shape
        if bands != 121 or min(height, width) < 256:
            raise ValueError(f"训练场景尺寸不符合合同：{path}")
        positions.append((index, (height - 256) // 2, (width - 256) // 2))

    release = load_calibration_release(release_root)
    imaging = build_physical_config((None,), read_noise_electrons=0.0)
    dataset = K16PatchDataset(
        all_training_paths,
        imaging,
        release,
        len(all_training_paths),
        256,
        20260821,
        training=False,
        fixed_positions=positions,
        fixed_noise_levels=[None] * len(all_training_paths),
        fixed_noise_seeds=[20260821 + index for index in range(len(all_training_paths))],
        augmentation_config={"enabled": False},
        sampling_profile="v9_fixed_scene_positions",
    )

    raw_values = {name: [] for name in LOSS_NAMES}
    recorded_positions = []
    with torch.no_grad():
        for index, path in enumerate(all_training_paths):
            batch = collate_k16([dataset[index]])
            initial = physical_initial(
                batch["measurement"], batch["calibrated_response"], batch["metadata"]
            )
            components = raw_components(
                initial,
                batch["target"],
                batch["measurement"],
                batch["calibrated_response"],
                batch["metadata"],
            )
            # 物理初值严格满足无噪声测量，measurement 残差不能定义单位。
            components["measurement"] = charbonnier(batch["measurement"])
            for name in LOSS_NAMES:
                raw_values[name].append(float(components[name]))
            scene_index, top, left = positions[index]
            recorded_positions.append({
                "sample_index": index,
                "scene_index": scene_index,
                "scene_file": path.name,
                "top": top,
                "left": left,
            })
            if (index + 1) % 20 == 0 or index + 1 == len(all_training_paths):
                print(f"已统计 {index + 1}/{len(all_training_paths)}", flush=True)

    values = {}
    statistics = {}
    for name, samples in raw_values.items():
        array = np.asarray(samples, dtype=np.float64)
        values[name] = max(float(array.mean()), 1e-8)
        statistics[name] = {
            "mean": float(array.mean()),
            "q50": float(np.quantile(array, 0.50)),
            "q90": float(np.quantile(array, 0.90)),
            "minimum": float(array.min()),
            "maximum": float(array.max()),
        }

    payload = {
        "schema_version": 2,
        "identity": "v9_loss_c_zerocharb_train162_center_v2",
        "patch_size": 256,
        "sample_count": len(all_training_paths),
        "noise_mode": "none",
        "augmentation": "disabled",
        "prediction_source": "physical_initial_except_measurement_signal_scale",
        "charbonnier_form": "sqrt(error^2+epsilon^2)-epsilon",
        "charbonnier_epsilon": 1e-3,
        "measurement_reference_kind": "train162_center_measurement_signal_scale",
        "freeze_rule": "mean_over_162_training_center_patches_clamp_min_1e-8",
        "validation_or_test_used": False,
        "values": values,
        "latent_reference": 1.0,
        "statistics": statistics,
        "positions": recorded_positions,
        "dataset_manifest_sha256": sha256(cache / "manifest.json"),
        "calibration_manifest_sha256": sha256(release_root / "calibration_manifest.json"),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "sha256": sha256(OUTPUT), "values": values}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
