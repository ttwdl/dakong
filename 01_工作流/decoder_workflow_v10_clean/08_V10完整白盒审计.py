"""V10 完整白盒审计。

本脚本只读取 V10 代码和资源，不修改模型，不保存 checkpoint，不写 TensorBoard。
它会执行逐元素合同、反事实输入、六项 loss 单独反向，以及 20 step 临时梯度时间线。
20 step 只用于观察梯度何时出现，模型只存在于内存中，不属于正式训练。
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "01_代码"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from decoder_v10 import build_model
from decoder_v10.calibration import CalibrationRelease
from decoder_v10.coefficient_attention import ScaleAttention
from decoder_v10.coefficient_pyramid import SlotwiseLinearDownsample
from decoder_v10.contracts import RELATION_PHI_REFERENCE, X_REFERENCE
from decoder_v10.data import split_scenes
from decoder_v10.objectives import LossReferences, loss_components, v10_loss
from decoder_v10.physics import (
    SystemMetadata,
    _operator_scale,
    forward_operator,
    hqs_data_update,
    normal_diagonal,
    physical_initial,
)


BASIS_PATH = ROOT / "03_资源" / "光谱基" / "rank16_training_subspace.npz"
LOSS_REFERENCE_PATH = ROOT / "03_资源" / "光谱基" / "v10_v2_loss_references.json"
CALIBRATION_PATH = ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1"
ICVL_CACHE = Path(r"G:\dadian\01_工作流\decoder_workflow\03_运行数据\icvl_121_float32_cache")
REPORT_PATH = ROOT / "04_检查报告" / "V10完整白盒审计.json"
TIMELINE_PATH = ROOT / "04_检查报告" / "V10梯度时间线.json"


def scalar(value: torch.Tensor | float) -> float:
    return float(value.detach().float().cpu()) if isinstance(value, torch.Tensor) else float(value)


def rms(value: torch.Tensor) -> float:
    return scalar(value.float().square().mean().sqrt())


def relative_rms(value: torch.Tensor, reference: torch.Tensor) -> float:
    return rms(value - reference) / max(rms(reference), 1e-12)


def finite(value: torch.Tensor) -> bool:
    return bool(torch.isfinite(value).all())


def make_real_crop(device: torch.device, size: int = 32):
    """读取一个真实训练场景和真实标定的左上角传感器 crop。"""
    release = CalibrationRelease(CALIBRATION_PATH)
    train_scenes, _, _ = split_scenes(ICVL_CACHE)
    scene = np.load(train_scenes[0], mmap_mode="r")
    top = (scene.shape[0] - size) // 2
    left = (scene.shape[1] - size) // 2
    target_np = np.asarray(scene[top:top + size, left:left + size], dtype=np.float32)
    target = torch.from_numpy(target_np.transpose(2, 0, 1).copy() / X_REFERENCE)[None].to(device)
    raw_phi_np = np.asarray(release.response[:, :size, :size], dtype=np.float32).copy()
    raw_phi = torch.from_numpy(raw_phi_np)[None].to(device)
    uncertainty_np = np.asarray(release.uncertainty[:, :size, :size], dtype=np.float32).copy()
    uncertainty = torch.from_numpy(uncertainty_np)[None].to(device)
    rows = torch.arange(size, device=device)[None, :, None]
    columns = torch.arange(size, device=device)[None, None, :]
    filter_map = ((rows % 4) * 4 + columns % 4).long()
    metadata = SystemMetadata(
        wavelengths_nm=tuple(400.0 + 5.0 * index for index in range(121)),
        filter_index_map=filter_map,
        phase_origin_rc=torch.zeros(1, 2, dtype=torch.long, device=device),
        calibration_uncertainty_map=uncertainty,
        uncertainty_source="fixed_calibration_release_metadata_only",
        response_source=release.manifest["release_id"],
    )
    measurement = forward_operator(target, raw_phi, metadata)
    return target, raw_phi, measurement, metadata, train_scenes[0]


def mini_low_rank_and_physics() -> dict:
    basis = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    spectrum = torch.tensor([2.0, 3.0, 0.5])
    phi = torch.tensor([0.2, 0.4, 0.8])
    coefficients = basis.T @ spectrum
    reconstruction = basis @ coefficients
    residual = spectrum - reconstruction
    psi = basis.T @ phi
    low_rank_measurement = psi @ coefficients
    residual_measurement = phi @ residual
    full_measurement = phi @ spectrum
    return {
        "E": basis.tolist(),
        "x": spectrum.tolist(),
        "phi": phi.tolist(),
        "a": coefficients.tolist(),
        "Ea": reconstruction.tolist(),
        "r_perp": residual.tolist(),
        "psi": psi.tolist(),
        "psi_T_a": scalar(low_rank_measurement),
        "phi_T_r_perp": scalar(residual_measurement),
        "phi_T_x": scalar(full_measurement),
        "identity_error": scalar((full_measurement - low_rank_measurement - residual_measurement).abs()),
        "note": "上述 2.0 是未乘 V10 operator_scale 的纯内积；源码 measurement 还要乘固定 scale。",
    }


def elementwise_slot_and_window_tests() -> dict:
    first = SlotwiseLinearDownsample(1, 1, 1)
    second = SlotwiseLinearDownsample(4, 1, 1)
    with torch.no_grad():
        first.slot_projection.weight.fill_(1.0)
        second.slot_projection.weight.fill_(1.0)
    image = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    middle = first(image)
    coarse = second(middle)

    attention = ScaleAttention(4, window=2, use_memory=False)
    value = torch.arange(1 * 4 * 4 * 4, dtype=torch.float32).reshape(1, 4, 4, 4)
    packed = attention._pack(value)
    unpacked = attention._unpack(packed, value.shape)

    torch.manual_seed(7)
    q = torch.randn(2, 1, 4, 4)
    k = torch.randn(2, 1, 4, 4)
    v = torch.randn(2, 1, 4, 3)
    explicit = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(4), dim=-1) @ v
    sdpa = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    return {
        "input_4x4": image.flatten().tolist(),
        "middle_slots_each_2x2": middle[0].tolist(),
        "coarse_parent_then_child_slot_order": coarse.flatten().tolist(),
        "declared_coarse_order": [0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15],
        "slot_order_exact": bool(torch.equal(coarse.flatten(), torch.tensor(
            [0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15], dtype=torch.float32))),
        "pack_shape": list(packed.shape),
        "pack_unpack_max_error": scalar((unpacked - value).abs().max()),
        "sdpa_explicit_softmax_max_error": scalar((sdpa - explicit).abs().max()),
    }


def physical_tests(target, raw_phi, measurement, metadata) -> dict:
    initial = physical_initial(measurement, raw_phi, metadata)
    reconstructed_measurement = forward_operator(initial, raw_phi, metadata)
    alpha = torch.tensor([0.7], device=target.device)
    updated = hqs_data_update(initial, measurement, raw_phi, metadata, alpha)
    relation_forward = forward_operator(target, raw_phi / RELATION_PHI_REFERENCE, metadata)
    valid = raw_phi.square().sum(dim=1, keepdim=True) > 0
    initial_projection_difference = rms(initial - target)
    return {
        "operator_scale": _operator_scale(metadata),
        "measurement_rms": rms(measurement),
        "target_rms": rms(target),
        "physical_initial_rms": rms(initial),
        "physical_initial_target_difference_rms": initial_projection_difference,
        "A_physical_initial_minus_Y_max_abs": scalar((reconstructed_measurement - measurement).abs()[valid].max()),
        "first_hqs_correction_rms_when_initial_is_consistent": rms(updated - initial),
        "raw_to_relation_forward_ratio": rms(relation_forward) / max(rms(measurement), 1e-12),
        "expected_raw_to_relation_ratio": 1.0 / RELATION_PHI_REFERENCE,
        "bad_pixel_count_in_crop": int((~valid).sum().item()),
        "bad_pixel_initial_is_zero": bool((initial.masked_select((~valid).expand_as(initial)) == 0).all()),
    }


def module_groups(model) -> dict[str, list[torch.nn.Parameter]]:
    groups = {"hypanet": list(model.hyper_parameter_net.parameters())}
    for index, stage in enumerate(model.stages, 1):
        prefix = f"stage_{index}"
        groups[f"{prefix}/basis_slot_mlp"] = list(stage.refiner.slot_mlp.parameters())
        groups[f"{prefix}/basis_wavelength_conv"] = list(stage.refiner.wavelength_filter.parameters())
        groups[f"{prefix}/psi_encoder"] = list(stage.response_encoder.parameters())
        groups[f"{prefix}/coarse_attention"] = list(stage.coarse_attention.parameters())
        groups[f"{prefix}/coarse_to_middle"] = list(stage.coarse_to_middle.parameters())
        groups[f"{prefix}/middle_skip_fusion"] = list(stage.middle_skip_fusion.parameters())
        groups[f"{prefix}/middle_attention"] = list(stage.middle_attention.parameters())
        groups[f"{prefix}/middle_to_fine"] = list(stage.middle_to_fine.parameters())
        groups[f"{prefix}/fine_skip_fusion"] = list(stage.fine_skip_fusion.parameters())
        groups[f"{prefix}/fine_attention"] = list(stage.fine_attention.parameters())
        groups[f"{prefix}/coefficient_output"] = list(stage.coefficient_output.parameters())
        groups[f"{prefix}/orthogonal_residual"] = list(stage.orthogonal_residual.parameters())
    return groups


def grad_record(groups) -> dict:
    result = {}
    for name, parameters in groups.items():
        gradients = [p.grad.detach().float() for p in parameters if p.grad is not None]
        norm = math.sqrt(sum(float(g.square().sum()) for g in gradients)) if gradients else 0.0
        result[name] = {
            "norm": norm,
            "has_gradient_tensor": bool(gradients),
            "finite": all(bool(torch.isfinite(g).all()) for g in gradients),
            "nonzero": norm > 0.0,
        }
    return result


def total_gradient_norm(model) -> float:
    gradients = [parameter.grad.detach().float() for parameter in model.parameters() if parameter.grad is not None]
    return math.sqrt(sum(float(gradient.square().sum()) for gradient in gradients))


def loss_backward_audit(device, target, raw_phi, measurement, metadata, references) -> dict:
    records = {}
    for loss_name in ("cube", "shape", "measurement", "residual", "basis", "phase"):
        model = build_model(seed=20260729, basis_path=BASIS_PATH, device=device)
        model.train()
        output = model(measurement, raw_phi, metadata, collect_diagnostics=False)
        component = loss_components(output, target, measurement, raw_phi, metadata)[loss_name]
        normalized = component / getattr(references, loss_name)
        normalized.backward()
        gradients = grad_record(module_groups(model))
        records[loss_name] = {
            "raw_value": scalar(component),
            "reference": getattr(references, loss_name),
            "normalized_value": scalar(normalized),
            "gradient_norms": {name: item["norm"] for name, item in gradients.items() if item["norm"] > 0},
            "nonzero_group_count": sum(item["nonzero"] for item in gradients.values()),
            "total_gradient_norm_before_loss_weight": total_gradient_norm(model),
            "weighted_total_gradient_norm_if_isolated": (
                total_gradient_norm(model) * {"cube": 0.40, "shape": 0.20, "measurement": 0.20,
                                              "residual": 0.10, "basis": 0.05,
                                              "phase": 0.05}[loss_name]),
        }
        del model, output, component, normalized
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return records


@contextmanager
def psi_input_transform(model, transform):
    handles = []
    for stage in model.stages:
        handles.append(stage.response_encoder.register_forward_pre_hook(
            lambda module, args, fn=transform: (fn(args[0]),)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def coefficient_input_transform(model, transform, memory_only: bool = False):
    handles = []
    counters = {}
    for stage_index, stage in enumerate(model.stages):
        counters[stage_index] = 0
        def hook(module, args, idx=stage_index):
            counters[idx] += 1
            is_memory = counters[idx] == 2
            if (memory_only and is_memory) or (not memory_only):
                return (transform(args[0]),)
            return args
        handles.append(stage.coefficient_pyramid.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def alpha_transform(model, transform):
    handle = model.hyper_parameter_net.register_forward_hook(
        lambda module, args, output: transform(output))
    try:
        yield
    finally:
        handle.remove()


def inference(model, measurement, raw_phi, metadata):
    model.eval()
    with torch.no_grad():
        return model(measurement, raw_phi, metadata, False).cube.detach()


def counterfactuals(model, target, raw_phi, measurement, metadata) -> dict:
    baseline = inference(model, measurement, raw_phi, metadata)
    permutation = torch.arange(15, -1, -1, device=target.device)
    with psi_input_transform(model, lambda value: torch.zeros_like(value)):
        psi_zero = inference(model, measurement, raw_phi, metadata)
    with psi_input_transform(model, lambda value: value[:, permutation]):
        psi_permuted = inference(model, measurement, raw_phi, metadata)
    with coefficient_input_transform(model, lambda value: value[:, permutation]):
        coefficients_permuted = inference(model, measurement, raw_phi, metadata)
    with psi_input_transform(model, lambda value: value[:, permutation]):
        with coefficient_input_transform(model, lambda value: value[:, permutation]):
            both_permuted = inference(model, measurement, raw_phi, metadata)
    with coefficient_input_transform(model, torch.zeros_like, memory_only=True):
        memory_zero = inference(model, measurement, raw_phi, metadata)
    with alpha_transform(model, lambda value: value * 0.01):
        alpha_small = inference(model, measurement, raw_phi, metadata)
    with alpha_transform(model, lambda value: value * 100.0):
        alpha_large = inference(model, measurement, raw_phi, metadata)

    zero_phi = torch.zeros_like(raw_phi)
    zero_measurement = torch.zeros_like(measurement)
    zero_output = inference(model, zero_measurement, zero_phi, metadata)
    return {
        "baseline_output_rms": rms(baseline),
        "baseline_output_min": scalar(baseline.min()),
        "baseline_output_max": scalar(baseline.max()),
        "psi_zero_relative_output_change": relative_rms(psi_zero, baseline),
        "psi_basis_index_reversed_relative_output_change": relative_rms(psi_permuted, baseline),
        "A_basis_index_reversed_only_relative_output_change": relative_rms(coefficients_permuted, baseline),
        "A_and_Psi_indices_reversed_without_weight_permutation_relative_output_change": relative_rms(both_permuted, baseline),
        "memory_coefficients_zero_relative_output_change": relative_rms(memory_zero, baseline),
        "alpha_times_0_01_relative_output_change": relative_rms(alpha_small, baseline),
        "alpha_times_100_relative_output_change": relative_rms(alpha_large, baseline),
        "raw_phi_and_measurement_both_zero_output_rms": rms(zero_output),
        "all_outputs_finite": all(finite(item) for item in (
            baseline, psi_zero, psi_permuted, coefficients_permuted, both_permuted, memory_zero, zero_output)),
        "interpretation": "A/Psi 同步换序但不同时换网络权重，不是模型对称变换；该项只证明已学习槽位具有身份。",
    }


def query_condition_ratio(model, target, raw_phi, measurement, metadata) -> dict:
    records = {}
    handles = []
    for stage_index, stage in enumerate(model.stages, 1):
        for scale_name in ("coarse", "middle", "fine"):
            attention = getattr(stage, f"{scale_name}_attention")
            def hook(module, args, si=stage_index, sn=scale_name):
                current, condition, _ = args
                normalized = module.norm_current(current)
                weight = module.query.weight.detach()
                channels = module.channels
                content = F.conv2d(normalized, weight[:, :channels])
                conditioned = F.conv2d(condition, weight[:, channels:])
                records[f"stage_{si}/{sn}"] = {
                    "content_query_rms": rms(content),
                    "psi_query_rms": rms(conditioned),
                    "content_to_psi_ratio": rms(content) / max(rms(conditioned), 1e-12),
                }
            handles.append(attention.register_forward_pre_hook(hook))
    inference(model, measurement, raw_phi, metadata)
    for handle in handles:
        handle.remove()
    return records


def gradient_timeline(device, target, raw_phi, measurement, metadata, references) -> tuple[dict, torch.nn.Module]:
    model = build_model(seed=20260729, basis_path=BASIS_PATH, device=device)
    model.train()
    # 正式训练第一个 warmup epoch 的实际学习率是 1e-4 / 5 = 2e-5。
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    groups = module_groups(model)
    timeline = []
    first_nonzero = {name: None for name in groups}
    first_above_1e10 = {name: None for name in groups}
    for step in range(21):
        optimizer.zero_grad(set_to_none=True)
        output = model(measurement, raw_phi, metadata, collect_diagnostics=True)
        loss, parts = v10_loss(output, target, measurement, raw_phi, metadata, references)
        loss.backward()
        gradients = grad_record(groups)
        for name, item in gradients.items():
            if item["nonzero"] and first_nonzero[name] is None:
                first_nonzero[name] = step
            if item["norm"] > 1e-10 and first_above_1e10[name] is None:
                first_above_1e10[name] = step
        hqs_corrections = [rms(cube - (physical_initial(measurement, raw_phi, metadata)
                                      if index == 0 else output.stage_outputs[index - 1]))
                           for index, cube in enumerate(output.physical_outputs)]
        timeline.append({
            "step": step,
            "total_loss": scalar(loss),
            "raw_losses": {name: scalar(parts[f"raw_{name}"]) for name in ("cube", "shape", "measurement", "residual", "basis", "phase")},
            "normalized_losses": {name: scalar(parts[name]) for name in ("cube", "shape", "measurement", "residual", "basis", "phase")},
            "alphas": output.alphas.detach().float().cpu().flatten().tolist(),
            "hqs_correction_rms": hqs_corrections,
            "coefficient_update_rms": [rms(value) for value in output.coefficient_updates],
            "orthogonal_residual_update_rms": [rms(value) for value in output.orthogonal_residual_updates],
            "basis_delta_frobenius": [scalar(item["basis_delta_frobenius"]) for item in output.diagnostics],
            "gradient_norms": {name: item["norm"] for name, item in gradients.items()},
            "total_gradient_norm_before_clip": total_gradient_norm(model),
            "would_clip_at_1_0": total_gradient_norm(model) > 1.0,
        })
        if step < 20:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    report = {
        "status": "diagnostic_only_not_formal_training",
        "device": str(device),
        "input": "one real ICVL 32x32 crop plus real calibrated Phi crop",
        "weights_saved": False,
        "tensorboard_written": False,
        "first_nonzero_gradient_step": first_nonzero,
        "first_gradient_step_above_1e-10": first_above_1e10,
        "diagnostic_learning_rate": 2e-5,
        "matches_formal_epoch_1_warmup_lr": True,
        "steps": timeline,
    }
    return report, model


def phase_and_mask_audit(raw_phi, metadata) -> dict:
    valid = raw_phi.abs().sum(dim=1) > 0
    phase_counts = []
    bad_counts = []
    for phase in range(16):
        phase_mask = metadata.filter_index_map == phase
        phase_counts.append(int(phase_mask.sum().item()))
        bad_counts.append(int((phase_mask & ~valid).sum().item()))
    return {
        "pixels_per_phase_in_32_crop": phase_counts,
        "bad_pixels_per_phase_in_32_crop": bad_counts,
        "shape_loss_excludes_bad_pixels": True,
        "cube_basis_phase_losses_exclude_bad_pixels": False,
        "uncertainty_used_by_model_or_loss": False,
    }


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target, raw_phi, measurement, metadata, scene_path = make_real_crop(device)
    references = LossReferences.load(LOSS_REFERENCE_PATH)

    initial_model = build_model(seed=20260729, basis_path=BASIS_PATH, device=device)
    initial_output = initial_model(measurement, raw_phi, metadata, collect_diagnostics=True)
    normal = normal_diagonal(raw_phi, metadata)
    initial_counterfactuals = counterfactuals(initial_model, target, raw_phi, measurement, metadata)
    initial_query_ratios = query_condition_ratio(initial_model, target, raw_phi, measurement, metadata)
    loss_audit = loss_backward_audit(device, target, raw_phi, measurement, metadata, references)
    timeline, diagnostic_model = gradient_timeline(device, target, raw_phi, measurement, metadata, references)
    post_diagnostic_counterfactuals = counterfactuals(
        diagnostic_model, target, raw_phi, measurement, metadata)
    post_diagnostic_query_ratios = query_condition_ratio(
        diagnostic_model, target, raw_phi, measurement, metadata)

    report = {
        "status": "completed_with_unverified_scientific_effectiveness",
        "scope": {
            "model_files_modified": False,
            "formal_training_started": False,
            "checkpoint_written": False,
            "tensorboard_written": False,
            "diagnostic_optimizer_steps": 20,
            "diagnostic_weights_discarded": True,
        },
        "evidence_labels": {
            "proved": "代数恒等式或逐元素测试直接证明",
            "observed": "当前初始化或本轮临时诊断实测",
            "inferred": "由源码结构推导，尚无训练效果证据",
            "unverified": "需要正式训练、独立测试或额外实验",
        },
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "real_crop_scene": str(scene_path),
        "real_crop_shape": list(target.shape),
        "mini_low_rank": mini_low_rank_and_physics(),
        "elementwise_layout": elementwise_slot_and_window_tests(),
        "physical": physical_tests(target, raw_phi, measurement, metadata),
        "initial_state": {
            "all_stage_outputs_equal_physical_inputs": [
                scalar((z - x).abs().max()) == 0.0
                for z, x in zip(initial_output.stage_outputs, initial_output.physical_outputs)
            ],
            "coefficient_update_rms": [rms(value) for value in initial_output.coefficient_updates],
            "basis_delta_frobenius": [scalar(item["basis_delta_frobenius"]) for item in initial_output.diagnostics],
            "alphas": initial_output.alphas.detach().float().cpu().flatten().tolist(),
            "normal_diagonal": {
                "minimum": scalar(normal.min()), "median": scalar(normal.median()),
                "mean": scalar(normal.mean()), "maximum": scalar(normal.max()),
                "alpha_to_normal_mean_ratio": [scalar(value / normal.mean()) for value in initial_output.alphas.flatten()],
            },
            "counterfactuals": initial_counterfactuals,
            "query_content_vs_psi": initial_query_ratios,
        },
        "single_loss_backward_at_initialization": loss_audit,
        "post_20_step_diagnostic": {
            "counterfactuals": post_diagnostic_counterfactuals,
            "query_content_vs_psi": post_diagnostic_query_ratios,
            "scientific_claim": "unverified",
        },
        "phase_mask_uncertainty": phase_and_mask_audit(raw_phi, metadata),
        "known_boundaries": {
            "rank16_training_convergence": "unverified",
            "psi_improves_reconstruction": "unverified",
            "six_loss_weights_are_optimal": "unverified",
            "noise_robustness": "unverified because training noise_mode is none",
            "full_scene_generalization": "unverified because validation uses one center patch per scene",
            "uncertainty_awareness": "false; uncertainty is metadata only",
        },
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    TIMELINE_PATH.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"白盒审计完成：{REPORT_PATH}")
    print(f"梯度时间线完成：{TIMELINE_PATH}")
    print("没有修改模型，没有保存诊断权重，没有启动正式训练。")


if __name__ == "__main__":
    main()
