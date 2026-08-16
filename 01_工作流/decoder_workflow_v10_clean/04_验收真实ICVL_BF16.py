"""真实 ICVL + 真实标定 + micro=4 CUDA BF16 前后向验收；不创建优化器。"""
from pathlib import Path
import importlib.util
import json
import sys
import time
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))
from decoder_v10 import build_model
from decoder_v10.calibration import CalibrationRelease
from decoder_v10.contracts import SEED
from decoder_v10.data import ICVLPatchDataset, collate_v10, move_batch, split_scenes
from decoder_v10.objectives import LossReferences, v10_loss


def settings():
    spec = importlib.util.spec_from_file_location("settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("真实 BF16 验收要求 CUDA，当前未检测到 GPU")
    config = settings()
    release = CalibrationRelease(config.CALIBRATION_RELEASE)
    _, validation, _ = split_scenes(config.ICVL_CACHE)
    dataset = ICVLPatchDataset(validation[:4], release, 4, training=False, seed=SEED, fixed_center=True)
    batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_v10)))
    device = torch.device("cuda")
    batch = move_batch(batch, device)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = build_model(SEED, config.BASIS_PATH, device=device)
    references = LossReferences.load(config.LOSS_REFERENCE_PATH)
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"], True)
        loss, loss_parts = v10_loss(
            output, batch["target"], batch["measurement"],
            batch["calibrated_response"], batch["metadata"], references
        )
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    gradients_finite = bool(gradients) and all(bool(torch.isfinite(item).all()) for item in gradients)
    assert gradients_finite and torch.isfinite(output.cube).all()
    assert batch["target"].shape == batch["calibrated_response"].shape == (4, 121, 256, 256)
    assert batch["measurement"].shape == (4, 1, 256, 256)

    # 输出头初始为零，直接看正式输出会得到平凡的 0 误差。
    # 额外用真实残差状态构造非零候选，检查真实 Phi 下的解析双重投影。
    projection_module = model.stages[0].orthogonal_residual
    # Stage 1 物理初值沿 raw Phi，本身的基外残差会被第二次投影几乎完全消掉。
    # 沿波长循环错位后不再与 Phi_perp 共线，可形成稳定的非零反例。
    nonzero_candidate = torch.roll(
        output.orthogonal_residual_states[0].detach(), shifts=1, dims=1
    ) * 0.01
    projected_counterexample, _ = projection_module._double_projection(
        nonzero_candidate, output.basis_states[0].detach(), batch["calibrated_response"]
    )
    with torch.autocast(device_type="cuda", enabled=False):
        counterexample_basis_error = torch.einsum(
            "blk,blhw->bkhw", output.basis_states[0].float(), projected_counterexample.float()
        ).abs().amax()
        counterexample_measurement = (
            batch["calibrated_response"].float() * projected_counterexample.float()
        ).sum(dim=1).abs().amax()
        counterexample_measurement_scale = (
            batch["calibrated_response"].float().abs() * projected_counterexample.float().abs()
        ).sum(dim=1).amax().clamp_min(1e-12)
        counterexample_measurement_relative_error = (
            counterexample_measurement / counterexample_measurement_scale
        )
    counterexample_basis_error_value = float(counterexample_basis_error.detach())
    counterexample_measurement_error_value = float(counterexample_measurement_relative_error.detach())
    print(
        "非零双重投影反例："
        f"basis={counterexample_basis_error_value:.3e}, "
        f"measurement_relative={counterexample_measurement_error_value:.3e}"
    )
    assert counterexample_basis_error_value <= 1e-5
    assert counterexample_measurement_error_value <= 1e-5

    stage_records = []
    for index, diagnostics in enumerate(output.diagnostics):
        basis = output.basis_states[index]
        coefficients = output.coefficient_states[index]
        psi = output.psi_states[index]
        projection = torch.einsum("blk,bkhw->blhw", basis,
                                  torch.einsum("blk,blhw->bkhw", basis, batch["target"]))
        stage_records.append({
            "stage": index + 1,
            "E_shape": list(basis.shape), "A_shape": list(coefficients.shape),
            "Psi_shape": list(psi.shape),
            "fine_shape": [4, 16, 256, 256],
            "middle_shape": [4, 32, 128, 128],
            "coarse_shape": [4, 64, 64, 64],
            "orthogonal_residual_state_shape": list(output.orthogonal_residual_states[index].shape),
            "orthogonal_residual_update_shape": list(output.orthogonal_residual_updates[index].shape),
            "phi_perp_shape": list(output.phi_perp_states[index].shape),
            "basis_projection_residual": float((
                (batch["target"] - projection).float().norm()
                / batch["target"].float().norm().clamp_min(1e-8)).detach()),
            **{name: float(value.detach()) for name, value in diagnostics.items()},
        })
    residual_gradient_status = {}
    for component in ("content_projection", "condition_projection", "query", "key",
                      "value", "ffn", "output_projection"):
        selected = [parameter.grad for name, parameter in model.named_parameters()
                    if f"orthogonal_residual.{component}" in name]
        residual_gradient_status[component] = {
            "tensor_count": len(selected),
            "all_present": bool(selected) and all(item is not None for item in selected),
            "all_finite_when_present": all(
                item is None or bool(torch.isfinite(item).all()) for item in selected
            ),
            "any_nonzero": any(item is not None and bool((item.abs() > 0).any()) for item in selected),
        }
    assert residual_gradient_status["output_projection"]["any_nonzero"]
    assert max(item["residual_projection_error"] for item in stage_records) <= 1e-5
    assert max(item["residual_measurement_effect"] for item in stage_records) <= 1e-5
    assert max(item["stage_basis_outside_error"] for item in stage_records) <= 1e-5
    report = {
        "status": "passed", "device": torch.cuda.get_device_name(0), "dtype": "bfloat16",
        "micro_batch_size": 4, "real_icvl": True, "real_calibrated_response": True,
        "measurement_generated_by_raw_forward": True, "optimizer_created": False,
        "training_started": False, "forward_backward_seconds": elapsed,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "target_shape": list(batch["target"].shape),
        "measurement_shape": list(batch["measurement"].shape),
        "response_shape": list(batch["calibrated_response"].shape),
        "gradient_tensor_count": len(gradients), "all_gradients_finite": gradients_finite,
        "nonzero_real_batch_projection_counterexample": {
            "candidate_rms": float(nonzero_candidate.float().square().mean().sqrt()),
            "projected_update_rms": float(projected_counterexample.float().square().mean().sqrt()),
            "basis_projection_error_max": counterexample_basis_error_value,
            "measurement_relative_error": counterexample_measurement_error_value,
        },
        "six_loss_raw": {name: float(loss_parts[f"raw_{name}"].detach())
                         for name in ("cube", "shape", "measurement", "residual", "basis", "phase")},
        "residual_gradient_status_at_zero_initialized_step": residual_gradient_status,
        "zero_initialized_gradient_note": (
            "step 0 只要求 residual output head 非零；上游残差模块在输出头更新后才获得梯度"
        ),
        "stage_records": stage_records,
        "scene_paths": batch["scene_path"],
    }
    destination = ROOT / "04_检查报告" / "V10真实ICVL_BF16_micro4验收.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"真实 ICVL BF16 micro=4 通过，峰值显存 {report['peak_memory_gb']:.2f} GB")
    print(f"报告：{destination}")


if __name__ == "__main__": main()
