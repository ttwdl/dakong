"""在固定验证 bank 上评估 best.pt，并汇总 36 组正式实验。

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
from .experiment import make_formal_loaders, result_root
from .models import build_model
from .objectives import (
    RANKING_WEIGHTS,
    gradient_rmse,
    per_band_phase_loss,
    period_energy,
    quartile_rmse,
    ranking_score,
    rmse,
    sam_degrees,
    stabilized_mrae,
)
from .protocol import forward_operator, physical_initial, sha256_file


def _noise_key(value: int | None) -> str:
    return "no_noise" if value is None else f"N_ref_{int(value)}"


def _single_metrics(cube, target, response, measurement, metadata) -> dict[str, float]:
    sam, coverage = sam_degrees(cube, target)
    period_abs, period_ratio = period_energy(cube, target)
    spectral_gradient, spatial_gradient = gradient_rmse(cube, target)
    return {
        "rmse": float(rmse(cube, target)),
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
    values = {name: _mean(rows, name) for name in names}
    references = {name: _mean(initial_rows, name) for name in names}
    return {"J": ranking_score(values, references), "values": values, "physical_initial_references": references}


@torch.no_grad()
def evaluate_bank(model, accurate_loader, _compatibility_loader, subset_only: bool = False, selection_split: str | None = None) -> tuple[float, dict]:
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
            **{name: float(np.mean([rows[index][name] for index in indices])) for name in ("rmse", "sam", "rmse_dark", "period_abs")},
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
        "calibration_mode": "single_frozen_release",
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
    """评估一个最佳权重，并把固定 bank 指标写入 manual_evaluation。"""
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
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "original_protocol_fingerprint": payload.get("protocol_fingerprint"),
        "formal_selection": report,
    }
    output_directory = result_root() / "manual_evaluation"
    output_directory.mkdir(parents=True, exist_ok=True)
    output = output_directory / f"{model_name}.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"验证完成：{output}")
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
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    expected_noise = {"no_noise", "N_ref_40000", "N_ref_10000"}
    for path, row in zip(paths, rows):
        formal = row.get("formal_selection", {})
        if (
            row.get("result_schema_version") != 2
            or formal.get("selection_split") != "formal_selection_60"
            or set(formal.get("per_noise", {})) != expected_noise
        ):
            raise RuntimeError(f"正式结果合同不完整，禁止汇总：{path}")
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
    """只接受完整的 12 模型乘 3 种子正式结果。"""
    files = sorted(Path(run_root).glob("formal_main/*/final_summary.json"))
    if len(files) != 36:
        raise RuntimeError(f"正式主比较必须完成 36/36，当前 {len(files)}/36")
    rows = _load_rows(files)
    by_model = _group_by_model(rows)
    if any(len(values) != 3 for values in by_model.values()) or len(by_model) != 12:
        raise RuntimeError("36 组必须是 12 个网络各 3 个种子")
    ranking = sorted(
        (float(np.mean([_selection(row)["J"] for row in values])), model)
        for model, values in by_model.items()
    )
    leader_j, leader = ranking[0]
    dauhst = by_model["dauhst_cal_full"]
    leader_difference = _paired_scene_difference(by_model[leader], dauhst)
    return {
        "ranking_three_seed": ranking,
        "leader": leader,
        "leader_J": leader_j,
        "seed_counts": {model: len(values) for model, values in sorted(by_model.items())},
        "leader_vs_dauhst_scene_differences": leader_difference.tolist(),
        "leader_vs_dauhst_bootstrap_ci": _bootstrap_ci(leader_difference),
        "independent_units": "20 scenes; positions and three common seeds averaged within scene before bootstrap",
        "source_files": [str(path) for path in files],
    }
