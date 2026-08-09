"""在固定验证位置上评估 best.pt，并汇总当前版本实验。

评估关闭随机增强和梯度，并保留固定场景坐标、芯片坐标、噪声级别和种子。
建议先看 ``evaluate_bank``，再看 ``evaluate_checkpoint``；只有全部实验完成后才使用
``summarize_main``。prediction 与 target 均为 ``[B,121,H,W]``。
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .data import move_batch
from .experiment import load_user_settings, make_formal_loaders, make_test_loader, result_root
from .models import build_model
from .objectives import (
    RANKING_WEIGHTS,
    gradient_rmse,
    per_band_phase_loss,
    period_energy,
    psnr_db,
    quartile_rmse,
    ranking_score,
    rmse,
    sam_degrees,
    mean_band_ssim,
    stabilized_mrae,
)
from .imaging_physics import forward_operator, physical_initial


def _noise_key(value: int | None) -> str:
    return "no_noise" if value is None else f"N_ref_{int(value)}"


def _single_metrics(cube, target, response, measurement, metadata) -> dict[str, float]:
    sam, coverage = sam_degrees(cube, target)
    period_abs, period_ratio = period_energy(cube, target)
    spectral_gradient, spatial_gradient = gradient_rmse(cube, target)
    return {
        "rmse": float(rmse(cube, target)),
        "psnr": float(psnr_db(cube, target)),
        "ssim": float(mean_band_ssim(cube, target)),
        "sam": float(sam),
        "sam_coverage": coverage,
        "rmse_dark": float(quartile_rmse(cube, target, "dark")),
        "rmse_highest_error": float(quartile_rmse(cube, target, "highest_error")),
        "spectral_gradient_rmse": float(spectral_gradient),
        "spatial_gradient_rmse": float(spatial_gradient),
        "mrae_stable": float(stabilized_mrae(cube, target)),
        "phase_abs": float(per_band_phase_loss(cube, target, metadata.detector_period)),
        "period_abs": float(period_abs),
        "period_ratio": float(period_ratio),
        "measurement_residual": float(rmse(forward_operator(cube, response, metadata), measurement)),
    }


def _mean(rows: list[dict], name: str) -> float:
    return float(np.mean([row[name] for row in rows]))


def _seeded_prediction(model, batch: dict, raw: dict, fallback_index: int):
    device = next(model.parameters()).device
    scene_index = int(raw.get("scene_index", [0])[0])
    sample_index = int(raw.get("sample_index", [fallback_index])[0])
    noise = raw.get("n_reference", [None])[0]
    inference_seed = 20265000 + scene_index * 1000 + sample_index * 3 + (0 if noise is None else int(noise))
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(inference_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(inference_seed)
        output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"])
    return output, scene_index, sample_index, noise


def _ranking_payload(rows: list[dict], initial_rows: list[dict]) -> dict:
    names = ("rmse", "sam", "rmse_dark", "period_abs")
    ranking_values = {name: _mean(rows, name) for name in names}
    values = {
        **ranking_values,
        "psnr": _mean(rows, "psnr"),
        "ssim": _mean(rows, "ssim"),
    }
    references = {name: _mean(initial_rows, name) for name in names}
    return {
        "J": ranking_score(ranking_values, references),
        "values": values,
        "physical_initial_references": references,
    }


@torch.no_grad()
def evaluate_bank(model, accurate_loader, _compatibility_loader, subset_only: bool = False, selection_split: str | None = None) -> tuple[float, dict]:
    """在固定案例上评估模型并返回综合分数 ``J`` 与完整报告。

    DataLoader 每次给出一个 ``[1,121,H,W]`` 真值和对应单通道 measurement；
    函数关闭梯度，按三档噪声等权汇总，并保留逐场景、逐案例结果。修改指标会
    影响模型比较，但不会改变训练参数。
    """
    device = next(model.parameters()).device
    model.eval()
    rows, initial_rows = [], []
    for raw in accurate_loader:
        if len(raw.get("scene_index", [0])) != 1:
            raise RuntimeError("正式评估要求 batch_size=1，以固定每个案例的随机推理状态")
        batch = move_batch(raw, device)
        output, scene_index, sample_index, noise = _seeded_prediction(model, batch, raw, len(rows))
        prediction = output.cube
        initial = physical_initial(batch["measurement"], batch["calibrated_response"], batch["metadata"])
        base = {"scene_index": scene_index, "sample_index": sample_index, "noise": noise, "noise_key": _noise_key(noise)}
        rows.append({**base, **_single_metrics(prediction, batch["target"], batch["calibrated_response"], batch["measurement"], batch["metadata"])})
        initial_rows.append({**base, **_single_metrics(initial, batch["target"], batch["calibrated_response"], batch["measurement"], batch["metadata"])})

    if not rows:
        raise RuntimeError("固定标定评估案例不能为空")
    overall = _ranking_payload(rows, initial_rows)
    per_noise = {}
    for key in ("no_noise", "N_ref_40000", "N_ref_10000"):
        selected = [index for index, row in enumerate(rows) if row["noise_key"] == key]
        if not selected:
            raise RuntimeError(f"缺少预注册噪声档：{key}")
        per_noise[key] = _ranking_payload(
            [rows[index] for index in selected],
            [initial_rows[index] for index in selected],
        )
        per_noise[key]["case_count"] = len(selected)
    equal_noise_j = float(np.mean([per_noise[key]["J"] for key in ("no_noise", "N_ref_40000", "N_ref_10000")]))

    scene_rows = []
    by_scene: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_scene[int(row["scene_index"])].append(index)
    for scene_index in sorted(by_scene):
        indices = by_scene[scene_index]
        scene_rows.append({
            "scene_index": scene_index,
            **{
                name: float(np.mean([rows[index][name] for index in indices]))
                for name in ("rmse", "psnr", "ssim", "sam", "rmse_dark", "period_abs")
            },
        })
    diagnostics = {
        name: _mean(rows, name)
        for name in ("rmse_highest_error", "spectral_gradient_rmse", "spatial_gradient_rmse", "mrae_stable", "phase_abs")
    }
    report = {
        **overall,
        "J": equal_noise_j,
        "equal_noise_weighting": True,
        "per_noise": per_noise,
        "sam_coverage": _mean(rows, "sam_coverage"),
        "period_ratio_diagnostic": _mean(rows, "period_ratio"),
        "measurement_residual": _mean(rows, "measurement_residual"),
        "calibration_mode": "single_fixed_release",
        "diagnostics": diagnostics,
        "scene_rows": scene_rows,
        "case_rows": rows,
        "subset_only": subset_only,
        "selection_split": selection_split,
    }
    return equal_noise_j, report


# =============================================================================
# 3. 严格评估一个 best.pt
# =============================================================================


def load_compatible_weights(model: torch.nn.Module, checkpoint_path: Path) -> dict:
    """严格比较 checkpoint 与当前模型的全部参数名称和形状。"""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint：{checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_state = payload.get("model", payload)
    expected_state = model.state_dict()
    if set(saved_state) != set(expected_state):
        missing = sorted(set(expected_state) - set(saved_state))
        extra = sorted(set(saved_state) - set(expected_state))
        raise RuntimeError(f"checkpoint 参数名称不兼容。缺少：{missing[:5]}；多出：{extra[:5]}")
    wrong_shapes = [
        name
        for name in expected_state
        if tuple(saved_state[name].shape) != tuple(expected_state[name].shape)
    ]
    if wrong_shapes:
        raise RuntimeError(f"checkpoint 参数形状不兼容：{wrong_shapes[:5]}")
    model.load_state_dict(saved_state)
    return payload


def evaluate_checkpoint(model_name: str, checkpoint: str | Path) -> Path:
    """加载一个 ``best.pt``，在固定验证集评估，并返回所写 JSON 的路径。"""
    if not torch.cuda.is_available():
        raise RuntimeError("正式验证必须在 CUDA GPU 上运行；本地只做小尺寸科研检查。")
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    model = build_model(model_name)
    payload = load_compatible_weights(model, checkpoint_path)
    model.to("cuda").eval()
    accurate, calibrated = make_formal_loaders()
    _, report = evaluate_bank(model, accurate, calibrated, False, "formal_selection_60")
    result = {
        "model": model_name,
        "checkpoint": str(checkpoint_path),
        "run_version": payload.get("run_version"),
        "formal_selection": report,
    }
    settings = load_user_settings()
    output_directory = (
        result_root() / settings.PROJECT_VERSION / settings.EXPERIMENT_VERSION
        / model_name / f"seed{settings.SELECTED_SEED}" / "manual_evaluation"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    output = output_directory / f"{model_name}.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"验证完成：{output}")
    return output


def evaluate_test_checkpoint(model_name: str, checkpoint: str | Path, seed: int) -> Path:
    """在固定 300 案例测试集评估一次，并把 JSON 写到对应种子目录。

    测试集不参与训练和 best.pt 选择；已有测试 JSON 时只读复用，避免反复查看
    测试集后间接调参。
    """
    if not torch.cuda.is_available():
        raise RuntimeError("正式测试必须在 CUDA GPU 上运行。")
    settings = load_user_settings()
    output = (
        result_root() / settings.PROJECT_VERSION / settings.EXPERIMENT_VERSION
        / model_name / f"seed{int(seed)}" / "test_summary.json"
    )
    if output.is_file():
        print(f"测试结果已存在，只读复用：{output}")
        return output
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    model = build_model(model_name)
    payload = load_compatible_weights(model, checkpoint_path)
    model.to("cuda").eval()
    loader = make_test_loader()
    _, report = evaluate_bank(model, loader, loader, False, "test_100")
    result = {
        "model": model_name,
        "seed": int(seed),
        "checkpoint": str(checkpoint_path),
        "run_version": payload.get("run_version"),
        "test": report,
        "used_for_training_or_selection": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"测试完成：{output}")
    return output


# =============================================================================
# 4. 全部 36 组完成后才运行的正式结果汇总
# =============================================================================


def _selection(row: dict) -> dict:
    return row.get("formal_selection", row.get("full_validation"))


def _scene_j(row: dict) -> np.ndarray:
    selection = _selection(row)
    references = selection["physical_initial_references"]
    scene_rows = sorted(selection["scene_rows"], key=lambda item: int(item["scene_index"]))
    if len(scene_rows) != 20:
        raise RuntimeError("正式统计必须恰好包含 20 个场景")
    return np.asarray([
        sum(RANKING_WEIGHTS[name] * scene[name] / max(references[name], 1e-12) for name in RANKING_WEIGHTS)
        for scene in scene_rows
    ], dtype=np.float64)


def _bootstrap_ci(scene_differences: np.ndarray, seed: int = 20260809) -> tuple[float, float]:
    if scene_differences.shape != (20,):
        raise RuntimeError("bootstrap 输入必须是 20 个场景级差值")
    generator = np.random.default_rng(seed)
    samples = generator.integers(0, 20, size=(10_000, 20))
    means = scene_differences[samples].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    expected_noise = {"no_noise", "N_ref_40000", "N_ref_10000"}
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        formal = row.get("formal_selection", {})
        if (
            row.get("result_schema_version") != 2
            or formal.get("selection_split") != "formal_selection_60"
            or set(formal.get("per_noise", {})) != expected_noise
        ):
            print(f"警告：结果字段不完整，汇总时跳过：{path}")
            continue
        rows.append(row)
    if not rows:
        raise RuntimeError("没有可汇总的完整结果")
    return rows


def _group_by_model(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["experiment"]["model"], []).append(row)
    return grouped


def _paired_scene_difference(rows_a: list[dict], rows_b: list[dict]) -> np.ndarray:
    by_seed_a = {int(row["experiment"]["seed"]): row for row in rows_a}
    by_seed_b = {int(row["experiment"]["seed"]): row for row in rows_b}
    common = sorted(set(by_seed_a) & set(by_seed_b))
    if not common:
        raise RuntimeError("配对统计没有共同种子")
    return np.mean(
        np.stack([_scene_j(by_seed_a[seed]) - _scene_j(by_seed_b[seed]) for seed in common]),
        axis=0,
    )


def summarize_main(run_root: str | Path) -> dict:
    """汇总当前版本目录中已经完成的结果，不要求固定模型数量。"""
    files = sorted(
        path for path in Path(run_root).rglob("final_summary.json")
        if "manual_evaluation" not in path.parts
    )
    if not files:
        raise RuntimeError(f"结果目录中没有 final_summary.json：{run_root}")
    rows = _load_rows(files)
    by_model = _group_by_model(rows)
    ranking = sorted(
        (float(np.mean([_selection(row)["J"] for row in values])), model)
        for model, values in by_model.items()
    )
    leader_j, leader = ranking[0]
    metric_names = ["J", "rmse", "sam", "rmse_dark", "period_abs"]
    if all(
        name in _selection(row).get("values", {})
        for row in rows for name in ("psnr", "ssim")
    ):
        metric_names.extend(("psnr", "ssim"))
    model_statistics = {}
    for model, values in sorted(by_model.items()):
        metric_arrays = {
            name: np.asarray([
                _selection(row)["J"] if name == "J" else _selection(row)["values"][name]
                for row in values
            ], dtype=np.float64)
            for name in metric_names
        }
        model_statistics[model] = {
            "seed_count": len(values),
            "mean": {name: float(array.mean()) for name, array in metric_arrays.items()},
            "sample_std": {
                name: float(array.std(ddof=1)) if len(array) > 1 else None
                for name, array in metric_arrays.items()
            },
            "parameters": [row.get("resources", {}).get("parameters") for row in values],
            "peak_memory_gb": [row.get("resources", {}).get("peak_memory_gb") for row in values],
        }
    result = {
        "ranking_three_seed": ranking,
        "leader": leader,
        "leader_J": leader_j,
        "seed_counts": {model: len(values) for model, values in sorted(by_model.items())},
        "model_statistics": model_statistics,
        "independent_units": "当前固定验证场景；不同模型的 seed 数量可不同",
        "source_files": [str(path) for path in files],
    }
    if leader != "dauhst_cal_full" and "dauhst_cal_full" in by_model:
        leader_difference = _paired_scene_difference(by_model[leader], by_model["dauhst_cal_full"])
        result["leader_vs_dauhst_scene_differences"] = leader_difference.tolist()
        result["leader_vs_dauhst_bootstrap_ci"] = _bootstrap_ci(leader_difference)
    return result
