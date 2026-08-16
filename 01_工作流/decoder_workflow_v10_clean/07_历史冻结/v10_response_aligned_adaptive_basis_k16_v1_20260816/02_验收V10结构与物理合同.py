"""V10 CPU FP32 结构、物理、梯度、随机性和 checkpoint 合同验收。"""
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
from decoder_v10.physics import forward_operator, make_metadata


def settings():
    spec = importlib.util.spec_from_file_location("settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def finite_nonzero_gradient(model, fragment: str) -> bool:
    gradients = [parameter.grad for name, parameter in model.named_parameters() if fragment in name]
    return bool(gradients) and all(g is not None and torch.isfinite(g).all() for g in gradients) and any(
        bool((g.abs() > 0).any()) for g in gradients)


def main():
    torch.set_num_threads(4)
    config = settings()
    before = torch.get_rng_state().clone()
    model_a = build_model(SEED, config.BASIS_PATH)
    after = torch.get_rng_state().clone()
    model_b = build_model(SEED, config.BASIS_PATH)
    model_c = build_model(SEED + 1, config.BASIS_PATH)
    equal = all(torch.equal(model_a.state_dict()[key], model_b.state_dict()[key]) for key in model_a.state_dict())
    different = any(not torch.equal(model_a.state_dict()[key], model_c.state_dict()[key]) for key in model_a.state_dict())
    assert torch.equal(before, after) and equal and different

    try:
        build_model(SEED, ROOT / "不存在的锚点.npz")
        missing_anchor_rejected = False
    except FileNotFoundError:
        missing_anchor_rejected = True
    assert missing_anchor_rejected

    generator = torch.Generator().manual_seed(123)
    target = torch.rand((1, 121, 32, 32), generator=generator) * 0.2
    raw_phi = torch.rand((1, 121, 32, 32), generator=generator)
    metadata = make_metadata(1, 32, 32)
    measurement = forward_operator(target, raw_phi, metadata)
    output = model_a(measurement, raw_phi, metadata, collect_diagnostics=True)
    assert output.cube.shape == (1, 121, 32, 32)
    assert len(output.stage_outputs) == len(output.physical_outputs) == 5
    for stage_index in range(5):
        assert output.basis_states[stage_index].shape == (1, 121, 16)
        assert output.coefficient_states[stage_index].shape == (1, 16, 32, 32)
        assert output.psi_states[stage_index].shape == (1, 16, 32, 32)
        assert torch.equal(output.stage_outputs[stage_index], output.physical_outputs[stage_index])
        assert float(output.diagnostics[stage_index]["basis_orthogonality_error"].detach()) <= 1e-6
        assert float(output.diagnostics[stage_index]["basis_delta_frobenius"].detach()) < 0.1
        expected_psi = torch.einsum("blk,blhw->bkhw", output.basis_states[stage_index],
                                    raw_phi / 0.4090171722974383)
        assert torch.allclose(output.psi_states[stage_index], expected_psi)

    e = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    x = torch.tensor([2., 3., 0.5]); phi = torch.tensor([0.2, 0.4, 0.8])
    a = e.T @ x; residual = x - e @ a; psi = e.T @ phi
    assert torch.allclose(phi @ x, psi @ a + phi @ residual) and float(phi @ x) == 2.0

    # 零输出层保证初始恒等；临时打开极小权重，只检查最终 loss 的梯度路径。
    gradient_model = build_model(SEED, config.BASIS_PATH)
    with torch.no_grad():
        for stage in gradient_model.stages:
            stage.coefficient_output.weight.copy_(torch.eye(16).reshape(16, 16, 1, 1) * 1e-3)
    gradient_output = gradient_model(measurement, raw_phi, metadata, collect_diagnostics=True)
    ((gradient_output.cube - target).square().mean()).backward()
    gradient_checks = {
        "coarse": finite_nonzero_gradient(gradient_model, "coarse_attention"),
        "middle": finite_nonzero_gradient(gradient_model, "middle_attention"),
        "fine": finite_nonzero_gradient(gradient_model, "fine_attention"),
        "basis_refiner": finite_nonzero_gradient(gradient_model, "refiner"),
        "psi_encoder": finite_nonzero_gradient(gradient_model, "response_encoder"),
    }
    assert all(gradient_checks.values()), gradient_checks

    with tempfile.TemporaryDirectory() as temp:
        optimizer = torch.optim.AdamW(model_a.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        checkpoint = Path(temp) / "valid.pt"
        save_checkpoint(checkpoint, model_a, optimizer, scheduler, 0, 0, 1.0, "loss-ref")
        load_checkpoint(checkpoint, model_a, optimizer, scheduler, "loss-ref")
        payload = torch.load(checkpoint, weights_only=False)
        payload["checkpoint_schema_version"] = CHECKPOINT_SCHEMA_VERSION - 1
        invalid = Path(temp) / "invalid.pt"; torch.save(payload, invalid)
        try:
            load_checkpoint(invalid, model_a)
            old_schema_rejected = False
        except RuntimeError:
            old_schema_rejected = True
        assert old_schema_rejected

    forbidden = []
    for source in (ROOT / "01_代码" / "decoder_v10").glob("*.py"):
        source_text = source.read_text(encoding="utf-8")
        for token in ("decoder_v6", "decoder_v7", "decoder_v9", "strict=False", "_feature_map", "ELU(x)+1"):
            if token in source_text: forbidden.append(f"{source.name}:{token}")
    assert not forbidden, forbidden

    report = {
        "status": "passed", "device": "cpu", "dtype": "float32",
        "complete_chain": "measurement->physical_initial->5xHQS->basis/A/Psi->coarse-middle-fine->DeltaA->Z",
        "seed_bitwise_equal": equal, "different_seed_differs": different,
        "caller_rng_unchanged": torch.equal(before, after), "missing_anchor_rejected": missing_anchor_rejected,
        "zero_initialized_delta_a_identity": True, "gradient_reachability": gradient_checks,
        "maximum_orthogonality_error": max(float(item["basis_orthogonality_error"].detach()) for item in output.diagnostics),
        "checkpoint_old_schema_rejected": old_schema_rejected,
        "forbidden_runtime_dependencies": forbidden, "training_started": False,
    }
    report_path = ROOT / "04_检查报告" / "V10结构与物理合同验收.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"V10 结构与物理合同通过：{report_path}")


if __name__ == "__main__": main()
