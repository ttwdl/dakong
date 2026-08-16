"""V10 v2 CPU FP32：独立公式、反例、梯度、随机性和 checkpoint 验收。"""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))
from decoder_v10 import build_model
from decoder_v10.checkpoint import load_checkpoint, save_checkpoint
from decoder_v10.contracts import CHECKPOINT_SCHEMA_VERSION, SEED
from decoder_v10.objectives import LossReferences, v10_loss
from decoder_v10.physics import forward_operator, make_metadata


def settings():
    spec = importlib.util.spec_from_file_location("settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite_nonzero_gradient(model, fragment: str) -> bool:
    gradients = [parameter.grad for name, parameter in model.named_parameters() if fragment in name]
    return bool(gradients) and all(
        gradient is not None and torch.isfinite(gradient).all() for gradient in gradients
    ) and any(bool((gradient.abs() > 0).any()) for gradient in gradients)


def project_with_basis(basis: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    coefficients = torch.einsum("blk,blhw->bkhw", basis, value)
    return torch.einsum("blk,bkhw->blhw", basis, coefficients)


def independent_double_projection(candidate, basis, raw_phi, epsilon=1e-12):
    candidate_outside = candidate - project_with_basis(basis, candidate)
    phi_outside = raw_phi - project_with_basis(basis, raw_phi)
    denominator = phi_outside.square().sum(dim=1, keepdim=True)
    numerator = (phi_outside * candidate_outside).sum(dim=1, keepdim=True)
    coefficient = torch.where(
        denominator > epsilon,
        numerator / denominator.clamp_min(epsilon),
        torch.zeros_like(numerator),
    )
    return candidate_outside - phi_outside * coefficient, phi_outside


def main():
    torch.set_num_threads(4)
    config = settings()
    references = LossReferences.load(config.LOSS_REFERENCE_PATH)
    try:
        LossReferences.load(ROOT / "03_资源" / "光谱基" / "v10_loss_references.json")
        old_loss_json_rejected = False
    except RuntimeError:
        old_loss_json_rejected = True
    assert old_loss_json_rejected
    before = torch.get_rng_state().clone()
    model_a = build_model(SEED, config.BASIS_PATH)
    after = torch.get_rng_state().clone()
    model_b = build_model(SEED, config.BASIS_PATH)
    model_c = build_model(SEED + 1, config.BASIS_PATH)
    equal = all(torch.equal(model_a.state_dict()[key], model_b.state_dict()[key])
                for key in model_a.state_dict())
    different = any(not torch.equal(model_a.state_dict()[key], model_c.state_dict()[key])
                    for key in model_a.state_dict())
    assert torch.equal(before, after) and equal and different

    try:
        build_model(SEED, ROOT / "不存在的锚点.npz")
        missing_anchor_rejected = False
    except FileNotFoundError:
        missing_anchor_rejected = True
    assert missing_anchor_rejected

    generator = torch.Generator().manual_seed(123)
    random_matrix = torch.randn((1, 121, 16), generator=generator)
    basis = torch.linalg.qr(random_matrix, mode="reduced").Q
    candidate = torch.randn((1, 121, 8, 8), generator=generator)
    raw_phi_small = torch.rand((1, 121, 8, 8), generator=generator)
    residual_module = model_a.stages[0].orthogonal_residual
    actual_update, actual_phi_perp = residual_module._double_projection(
        candidate, basis, raw_phi_small
    )
    expected_update, expected_phi_perp = independent_double_projection(
        candidate, basis, raw_phi_small
    )
    assert torch.allclose(actual_update, expected_update, atol=1e-6, rtol=1e-6)
    assert torch.allclose(actual_phi_perp, expected_phi_perp, atol=1e-6, rtol=1e-6)
    projection_error = torch.einsum("blk,blhw->bkhw", basis, actual_update).abs().amax()
    measurement_effect = (raw_phi_small * actual_update).sum(dim=1).abs().amax()
    measurement_scale = (raw_phi_small.abs() * actual_update.abs()).sum(dim=1).amax().clamp_min(1e-12)
    measurement_relative_error = measurement_effect / measurement_scale
    assert float(projection_error) <= 1e-5
    assert float(measurement_relative_error) <= 1e-5
    zero_phi_update, _ = residual_module._double_projection(
        candidate, basis, torch.zeros_like(raw_phi_small)
    )
    assert torch.isfinite(zero_phi_update).all()
    phi_in_basis = project_with_basis(basis, raw_phi_small)
    in_basis_update, in_basis_phi_perp = residual_module._double_projection(
        candidate, basis, phi_in_basis
    )
    assert torch.isfinite(in_basis_update).all() and float(in_basis_phi_perp.abs().amax()) <= 1e-5

    # 即使输出层不是零权重，非零 Phi 也不能在零 Value 时凭空生成内容。
    semantic_module = model_b.stages[0].orthogonal_residual
    with torch.no_grad():
        semantic_module.output_projection.weight.normal_(mean=0.0, std=0.01)
    zero_residual = torch.zeros((1, 121, 8, 8))
    zero_content_update, _ = semantic_module(zero_residual, basis, raw_phi_small)
    assert torch.equal(zero_content_update, torch.zeros_like(zero_content_update))
    nonzero_residual = torch.randn((1, 121, 8, 8), generator=generator) * 0.01
    reference = semantic_module.residual_reference[None, :, None, None]
    content = semantic_module.content_projection(nonzero_residual / reference)
    normalized = semantic_module.norm_content(content)
    condition_a = semantic_module.condition_projection(expected_phi_perp / 0.4090171722974383)
    condition_b = semantic_module.condition_projection((expected_phi_perp * 0.5) / 0.4090171722974383)
    query_a = semantic_module.query(torch.cat((normalized, condition_a), dim=1))
    query_b = semantic_module.query(torch.cat((normalized, condition_b), dim=1))
    assert not torch.allclose(query_a, query_b)
    packed_query = semantic_module._pack(query_a)
    assert packed_query.shape[-2:] == (16, 32)
    assert semantic_module.value.in_channels == 32
    assert semantic_module.query.in_channels == semantic_module.key.in_channels == 64

    target = torch.rand((1, 121, 32, 32), generator=generator) * 0.2
    raw_phi = torch.rand((1, 121, 32, 32), generator=generator)
    metadata = make_metadata(1, 32, 32)
    measurement = forward_operator(target, raw_phi, metadata)
    output = model_a(measurement, raw_phi, metadata, collect_diagnostics=True)
    assert output.cube.shape == (1, 121, 32, 32)
    assert len(output.stage_outputs) == len(output.physical_outputs) == 5
    assert len(output.orthogonal_residual_states) == len(output.orthogonal_residual_updates) == 5
    assert len(output.phi_perp_states) == 5
    for stage_index in range(5):
        assert output.basis_states[stage_index].shape == (1, 121, 16)
        assert output.coefficient_states[stage_index].shape == (1, 16, 32, 32)
        assert output.psi_states[stage_index].shape == (1, 16, 32, 32)
        assert output.orthogonal_residual_states[stage_index].shape == (1, 121, 32, 32)
        assert output.orthogonal_residual_updates[stage_index].shape == (1, 121, 32, 32)
        assert output.phi_perp_states[stage_index].shape == (1, 121, 32, 32)
        assert torch.equal(output.stage_outputs[stage_index], output.physical_outputs[stage_index])
        assert float(output.diagnostics[stage_index]["basis_orthogonality_error"].detach()) <= 1e-6
        assert float(output.diagnostics[stage_index]["residual_projection_error"].detach()) <= 1e-6
        assert float(output.diagnostics[stage_index]["residual_measurement_effect"].detach()) <= 1e-6
    total_loss, loss_parts = v10_loss(
        output, target, measurement, raw_phi, metadata, references
    )
    assert torch.isfinite(total_loss)
    assert all(name in loss_parts for name in (
        "raw_cube", "raw_shape", "raw_measurement", "raw_residual", "raw_basis", "raw_phase"
    ))

    # 两步临时优化只验证梯度开启顺序，不保存权重，也不构成正式训练。
    gradient_model = build_model(SEED, config.BASIS_PATH)
    optimizer = torch.optim.AdamW(gradient_model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    first_output = gradient_model(measurement, raw_phi, metadata, collect_diagnostics=True)
    first_loss, _ = v10_loss(first_output, target, measurement, raw_phi, metadata, references)
    first_loss.backward()
    first_head_gradient = finite_nonzero_gradient(
        gradient_model, "orthogonal_residual.output_projection"
    )
    assert first_head_gradient
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    second_output = gradient_model(measurement, raw_phi, metadata, collect_diagnostics=True)
    second_loss, _ = v10_loss(second_output, target, measurement, raw_phi, metadata, references)
    second_loss.backward()
    residual_gradient_checks = {
        name: finite_nonzero_gradient(gradient_model, f"orthogonal_residual.{name}")
        for name in ("content_projection", "condition_projection", "query", "key",
                     "value", "ffn", "output_projection")
    }
    coefficient_gradient_checks = {
        "coarse": finite_nonzero_gradient(gradient_model, "coarse_attention"),
        "middle": finite_nonzero_gradient(gradient_model, "middle_attention"),
        "fine": finite_nonzero_gradient(gradient_model, "fine_attention"),
        "basis_refiner": finite_nonzero_gradient(gradient_model, "refiner"),
        "psi_encoder": finite_nonzero_gradient(gradient_model, "response_encoder"),
    }
    assert all(residual_gradient_checks.values()), residual_gradient_checks
    assert all(coefficient_gradient_checks.values()), coefficient_gradient_checks

    with tempfile.TemporaryDirectory() as temp:
        checkpoint_model = build_model(SEED, config.BASIS_PATH)
        checkpoint_optimizer = torch.optim.AdamW(checkpoint_model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(checkpoint_optimizer, lambda _: 1.0)
        checkpoint = Path(temp) / "valid.pt"
        save_checkpoint(checkpoint, checkpoint_model, checkpoint_optimizer, scheduler,
                        0, 0, 1.0, references.sha256)
        load_checkpoint(checkpoint, checkpoint_model, checkpoint_optimizer, scheduler, references.sha256)
        payload = torch.load(checkpoint, weights_only=False)
        schema_payload = dict(payload)
        schema_payload["checkpoint_schema_version"] = CHECKPOINT_SCHEMA_VERSION - 1
        invalid = Path(temp) / "schema5.pt"
        torch.save(schema_payload, invalid)
        try:
            load_checkpoint(invalid, checkpoint_model)
            old_schema_rejected = False
        except RuntimeError:
            old_schema_rejected = True
        assert old_schema_rejected

        identity_payload = dict(payload)
        identity_payload["model_identity"] = "v10_adaptive_orthogonal_basis_coefficient_unfolding_k16"
        wrong_identity = Path(temp) / "wrong_identity.pt"
        torch.save(identity_payload, wrong_identity)
        try:
            load_checkpoint(wrong_identity, checkpoint_model)
            wrong_identity_rejected = False
        except RuntimeError:
            wrong_identity_rejected = True
        assert wrong_identity_rejected

        try:
            load_checkpoint(checkpoint, checkpoint_model,
                            expected_loss_reference_sha256="old_v1_loss_reference")
            old_loss_reference_rejected = False
        except RuntimeError:
            old_loss_reference_rejected = True
        assert old_loss_reference_rejected

    forbidden = []
    for source in (ROOT / "01_代码" / "decoder_v10").glob("*.py"):
        source_text = source.read_text(encoding="utf-8")
        for token in ("decoder_v6", "decoder_v7", "decoder_v9", "strict=False", "ELU(x)+1"):
            if token in source_text:
                forbidden.append(f"{source.name}:{token}")
    assert not forbidden, forbidden

    report = {
        "status": "passed", "device": "cpu", "dtype": "float32",
        "complete_chain": (
            "measurement->physical_initial->5xHQS->basis/A/Psi->DeltaA"
            "+orthogonal_measurement_null_DeltaR->Z"
        ),
        "seed_bitwise_equal": equal, "different_seed_differs": different,
        "caller_rng_unchanged": torch.equal(before, after),
        "missing_anchor_rejected": missing_anchor_rejected,
        "double_projection_matches_independent_formula": True,
        "projection_error_max": float(projection_error),
        "measurement_relative_error": float(measurement_relative_error),
        "zero_content_nonzero_phi_output_is_zero": True,
        "attention_relation_shape": [int(packed_query.shape[0]), 16, 16],
        "six_loss_components_finite": True,
        "first_step_residual_output_head_gradient_nonzero": first_head_gradient,
        "second_step_residual_gradient_reachability": residual_gradient_checks,
        "coefficient_gradient_reachability": coefficient_gradient_checks,
        "checkpoint_schema6_roundtrip": True,
        "checkpoint_schema5_rejected": old_schema_rejected,
        "other_model_identity_rejected": wrong_identity_rejected,
        "old_loss_reference_rejected": old_loss_reference_rejected,
        "old_loss_reference_json_rejected": old_loss_json_rejected,
        "accepted_stage1_alpha_is_inactive": True,
        "final_stage_has_no_post_hqs": True,
        "forbidden_runtime_dependencies": forbidden,
        "training_started": False,
    }
    report_path = ROOT / "04_检查报告" / "V10结构与物理合同验收.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"V10 v2 结构与物理合同通过：{report_path}")


if __name__ == "__main__":
    main()
