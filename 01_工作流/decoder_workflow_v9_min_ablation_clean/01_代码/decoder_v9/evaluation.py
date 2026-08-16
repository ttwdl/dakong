"""在固定验证位置上评估 best.pt，并汇总当前版本实验。

评估关闭随机增强和梯度，并保留固定场景坐标、芯片坐标、噪声级别和种子。
建议先看 ``evaluate_bank``，再看 ``evaluate_checkpoint``；只有全部实验完成后才使用
``summarize_main``。prediction 与 target 均为 ``[B,121,H,W]``。
"""

from __future__ import annotations

from collections import defaultdict
import json
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .contracts import make_run_version
from .data import move_batch
from .experiment import make_loaders, make_test_loader, run_directory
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
from .models.common_blocks import forward_operator, physical_initial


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
        try:
            output = model(
                batch["measurement"], batch["calibrated_response"], batch["metadata"],
                collect_diagnostics=True,
            )
        except TypeError:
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
def evaluate_bank(
    model,
    loader,
    subset_only: bool = False,
    selection_split: str | None = None,
) -> tuple[float, dict]:
    """在固定案例上评估模型并返回综合分数 ``J`` 与完整报告。

    DataLoader 每次给出一个 ``[1,121,H,W]`` 真值和对应单通道 measurement；
    函数关闭梯度，按三档噪声等权汇总，并保留逐场景、逐案例结果。修改指标会
    影响模型比较，但不会改变训练参数。
    """
    device = next(model.parameters()).device
    model.eval()
    rows, initial_rows, inference_seconds = [], [], []
    stage_rows: dict[int, list[dict[str, float]]] = defaultdict(list)
    physical_stage_rows: dict[int, list[dict[str, float]]] = defaultdict(list)
    diagnostic_rows: dict[str, list[float]] = defaultdict(list)
    for raw in loader:
        if len(raw.get("scene_index", [0])) != 1:
            raise RuntimeError("正式评估要求 batch_size=1，以固定每个案例的随机推理状态")
        batch = move_batch(raw, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        output, scene_index, sample_index, noise = _seeded_prediction(model, batch, raw, len(rows))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds.append(time.perf_counter() - started)
        prediction = output.cube
        initial = physical_initial(batch["measurement"], batch["calibrated_response"], batch["metadata"])
        base = {"scene_index": scene_index, "sample_index": sample_index, "noise": noise, "noise_key": _noise_key(noise)}
        rows.append({**base, **_single_metrics(prediction, batch["target"], batch["calibrated_response"], batch["measurement"], batch["metadata"])})
        initial_rows.append({**base, **_single_metrics(initial, batch["target"], batch["calibrated_response"], batch["measurement"], batch["metadata"])})
        for stage_index, stage_cube in enumerate(output.stage_outputs, 1):
            stage_rows[stage_index].append(_single_metrics(stage_cube, batch["target"], batch["calibrated_response"], batch["measurement"], batch["metadata"]))
        physical_outputs = output.diagnostics.get("physical_stage_outputs", [])
        for stage_index, stage_cube in enumerate(physical_outputs, 1):
            physical_stage_rows[stage_index].append(_single_metrics(stage_cube, batch["target"], batch["calibrated_response"], batch["measurement"], batch["metadata"]))
        for stage in output.diagnostics.get("stage_diagnostics", []):
            index = int(stage["stage"])
            for name, value in stage.items():
                if name != "stage" and isinstance(value, torch.Tensor):
                    diagnostic_rows[f"stage_{index}/{name}"].append(float(value))

    if not rows:
        raise RuntimeError("固定标定评估案例不能为空")
    overall = _ranking_payload(rows, initial_rows)
    per_noise = {}
    for key in ("no_noise", "N_ref_40000", "N_ref_10000"):
        selected = [index for index, row in enumerate(rows) if row["noise_key"] == key]
        if not selected:
            if subset_only:
                continue
            raise RuntimeError(f"缺少预注册噪声档：{key}")
        per_noise[key] = _ranking_payload(
            [rows[index] for index in selected],
            [initial_rows[index] for index in selected],
        )
        per_noise[key]["case_count"] = len(selected)
    equal_noise_j = float(np.mean([payload["J"] for payload in per_noise.values()]))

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
        "batch1_inference_seconds": {
            "mean": float(np.mean(inference_seconds)),
            "sample_std": float(np.std(inference_seconds, ddof=1)) if len(inference_seconds) > 1 else 0.0,
            "case_count": len(inference_seconds),
        },
        "subset_only": subset_only,
        "selection_split": selection_split,
        "stage_metrics": {
            str(index): {"J": _ranking_payload(values, initial_rows)["J"], **{name: _mean(values, name) for name in ("rmse", "sam", "rmse_dark", "period_abs", "measurement_residual")}}
            for index, values in stage_rows.items()
        },
        "physical_stage_metrics": {
            str(index): {"J": _ranking_payload(values, initial_rows)["J"], **{name: _mean(values, name) for name in ("rmse", "sam", "rmse_dark", "period_abs", "measurement_residual")}}
            for index, values in physical_stage_rows.items()
        },
        "stage_diagnostics": {name: float(np.mean(values)) for name, values in diagnostic_rows.items()},
    }
    return equal_noise_j, report


# =============================================================================
# 3. 严格评估一个 best.pt
# =============================================================================


def load_v9_weights(
    model: torch.nn.Module,
    checkpoint_path: Path,
    expected_run_version: str,
    expected_model_identity: str,
) -> dict:
    """先检查 V9 身份合同，再严格比较全部参数名称和形状。"""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint：{checkpoint_path}")
    payload = load_checkpoint(
        checkpoint_path, expected_run_version, expected_model_identity, "cpu"
    )
    saved_state = payload.get("model")
    if not isinstance(saved_state, dict):
        raise RuntimeError("V9 checkpoint 缺少 model state_dict")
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


def evaluate_checkpoint(experiment: dict, checkpoint: str | Path) -> Path:
    """加载一个 ``best.pt``，在固定验证集评估，并返回所写 JSON 的路径。"""
    if not torch.cuda.is_available():
        raise RuntimeError("正式验证必须在 CUDA GPU 上运行；本地只做小尺寸科研检查。")
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    model_name = experiment["model"]
    model = build_model(experiment["variant"], int(experiment["seed"]))
    payload = load_v9_weights(
        model,
        checkpoint_path,
        make_run_version(experiment),
        experiment["model_identity"],
    )
    model.to("cuda").eval()
    loaders = make_loaders(experiment)
    _, report = evaluate_bank(
        model,
        loaders["validation"],
        experiment["noise_mode"] == "none",
        "validation_best_100",
    )
    result = {
        "model": model_name,
        "checkpoint": str(checkpoint_path),
        "run_version": payload.get("run_version"),
        "fixed_validation": report,
    }
    output_directory = run_directory(experiment) / "manual_validation"
    output_directory.mkdir(parents=True, exist_ok=True)
    output = output_directory / f"{model_name}.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"验证完成：{output}")
    return output


def evaluate_test_checkpoint(experiment: dict, checkpoint: str | Path) -> Path:
    """在固定 300 案例测试集评估一次，并把 JSON 写到对应种子目录。

    测试集不参与训练和 best.pt 选择；已有测试 JSON 时只读复用，避免反复查看
    测试集后间接调参。
    """
    if not torch.cuda.is_available():
        raise RuntimeError("正式测试必须在 CUDA GPU 上运行。")
    model_name = experiment["model"]
    seed = int(experiment["seed"])
    output = run_directory(experiment) / "test_summary.json"
    if output.is_file():
        print(f"测试结果已存在，只读复用：{output}")
        return output
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    model = build_model(experiment["variant"], int(experiment["seed"]))
    payload = load_v9_weights(
        model,
        checkpoint_path,
        make_run_version(experiment),
        experiment["model_identity"],
    )
    model.to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    loader = make_test_loader(experiment)
    _, report = evaluate_bank(model, loader, False, "independent_test_100")
    result = {
        "model": model_name,
        "seed": int(seed),
        "checkpoint": str(checkpoint_path),
        "run_version": payload.get("run_version"),
        "test": report,
        "resources": {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "batch_size": 1,
        },
        "used_for_training_or_selection": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"测试完成：{output}")
    return output

