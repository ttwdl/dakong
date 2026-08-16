"""验收 V9 最小光谱/Phi 消融的结构、初始化、反例和 checkpoint。"""

from __future__ import annotations

import importlib.util
import ast
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v9.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from decoder_v9.contracts import FULL_REFERENCE_IDENTITY, VARIANT_IDENTITIES, VARIANTS  # noqa: E402
from decoder_v9.models import build_full_reference, build_model  # noqa: E402
from decoder_v9.models.common_blocks import ImagingConfig, SystemMetadata  # noqa: E402
from decoder_v9.objectives import LossReferences, charbonnier, normalized_core_loss  # noqa: E402


def baseline_package_root() -> Path:
    return ROOT.parent / "decoder_workflow_v9_clean" / "01_代码" / "decoder_v9"


def load_baseline_package():
    package_root = baseline_package_root()
    spec = importlib.util.spec_from_file_location(
        "v9_frozen_reference",
        package_root / "__init__.py",
        submodule_search_locations=[str(package_root)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载当前 V9 基线源码")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def small_inputs():
    metadata = SystemMetadata.from_config(
        ImagingConfig(),
        "v9_min_ablation_check",
        batch_size=1,
        spatial_shape=(32, 32),
        device=torch.device("cpu"),
    )
    torch.manual_seed(17)
    measurement = torch.rand(1, 1, 32, 32)
    response = torch.rand(1, 121, 32, 32).clamp_min(0.02)
    return measurement, response, metadata


def check_full_reference() -> dict:
    reference = build_full_reference(20260729).eval()
    # 本地必须和当前完整 V9 基线源码逐张量比较。远端上传包刻意不携带另一个
    # 工程目录，因此改为验证包内冻结参考的同 seed 可重复性。
    external_available = (baseline_package_root() / "__init__.py").is_file()
    baseline = (
        load_baseline_package().build_model(20260729).eval()
        if external_available
        else build_full_reference(20260729).eval()
    )
    left, right = baseline.state_dict(), reference.state_dict()
    assert list(left) == list(right)
    assert all(torch.equal(left[name], right[name]) for name in left)
    measurement, response, metadata = small_inputs()
    with torch.no_grad():
        expected = baseline(measurement, response, metadata).cube
        observed = reference(measurement, response, metadata).cube
    assert torch.equal(expected, observed)
    assert reference.model_identity == FULL_REFERENCE_IDENTITY
    return {
        "state_dict_bitwise_equal": True,
        "forward_bitwise_equal": True,
        "external_baseline_source_compared": external_available,
        "remote_frozen_reference_repeatability": not external_available,
    }


def check_no_spectral_phi() -> dict:
    model = build_model("01_no_spectral_phi_qk", 20260729)
    reference = build_full_reference(20260729)
    for index, stage in enumerate(model.stage_modules):
        spectral = stage.spectral
        for name in ("query", "self_key"):
            layer = getattr(spectral, name)
            old = getattr(reference.stage_modules[index].spectral, name)
            assert (layer.in_features, layer.out_features) == (16, 16)
            assert layer.bias is None
            assert torch.equal(layer.weight, old.weight[:, :16])
        if index == 0:
            assert spectral.memory_key is None
        else:
            assert spectral.memory_key is not None
            old = reference.stage_modules[index].spectral.memory_key
            assert old is not None
            assert torch.equal(spectral.memory_key.weight, old.weight[:, :16])

    spectral = model.stage_modules[1].spectral.eval()
    image = torch.randn(2, 121, 16)
    memory = torch.randn_like(image)
    phi_a, phi_b = torch.rand_like(image), torch.rand_like(image)
    with torch.no_grad():
        a = spectral._process_chunk(image, phi_a, memory)
        b = spectral._process_chunk(image, phi_b, memory)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    query = torch.randn(2, 121, 16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    observed = spectral._softmax_attention(query, key, value)
    expected = torch.softmax(query @ key.transpose(-2, -1) / math.sqrt(16), -1) @ value
    assert torch.allclose(observed, expected, atol=2e-5, rtol=2e-5)
    return {
        "all_qk": "Linear(16,16,bias=False)",
        "spectral_phi_invariant": True,
        "relation_shape": [2, 121, 121],
    }


def check_no_spectral_branch() -> dict:
    model = build_model("02_no_spectral_branch", 20260729)
    reference = build_full_reference(20260729)
    assert not any("spectral" in name for name, _ in model.named_parameters())
    for index, stage in enumerate(model.stage_modules):
        assert not hasattr(stage, "spectral") and not stage.spectral_enabled
        assert (stage.domain_fusion.in_channels, stage.domain_fusion.out_channels) == (121, 121)
        expected = reference.stage_modules[index].domain_fusion.weight[:, :121]
        assert torch.equal(stage.domain_fusion.weight, expected)
    return {"spectral_parameters_absent": True, "spatial_fusion_half_copied": True}


def check_no_spatial_phi() -> dict:
    """独立检查空间 Phi 删除及组合消融，没有调用模型自己的验收接口。"""

    reference = build_full_reference(20260729)
    reports = {}
    for variant in ("03_no_spatial_phi_qk", "04_no_spatial_and_spectral_phi_qk"):
        model = build_model(variant, 20260729)
        assert model.condition_encoder is None
        assert not any("condition_encoder" in name for name, _ in model.named_parameters())
        copied_layers = 0
        for stage_index, stage in enumerate(model.stage_modules):
            reference_stage = reference.stage_modules[stage_index]
            for block_name in ("fine", "middle", "coarse"):
                attention = getattr(stage, block_name).attention
                old_attention = getattr(reference_stage, block_name).attention
                assert attention.use_phi is False
                channels = attention.channels
                for name in ("query", "self_key", "memory_key"):
                    layer = getattr(attention, name)
                    old = getattr(old_attention, name)
                    if layer is None:
                        assert old is None
                        continue
                    assert (layer.in_channels, layer.out_channels) == (channels, channels)
                    assert layer.bias is None
                    assert torch.equal(layer.weight, old.weight[:, :channels])
                    copied_layers += 1

        attention = model.stage_modules[1].fine.attention.eval()
        channels = attention.channels
        feature = torch.randn(1, channels, 8, 8)
        memory = torch.randn_like(feature)
        phi_a = torch.randn_like(feature)
        phi_b = torch.randn_like(feature)
        with torch.no_grad():
            output_a = attention(feature, memory, phi_a)
            output_b = attention(feature, memory, phi_b)
        assert torch.equal(output_a, output_b)

        spectral = model.stage_modules[1].spectral.eval()
        image = torch.randn(2, 121, 16)
        spectral_memory = torch.randn_like(image)
        spectral_phi_a = torch.zeros_like(image)
        spectral_phi_b = torch.randn_like(image)
        with torch.no_grad():
            spectral_a = spectral._process_chunk(image, spectral_phi_a, spectral_memory)
            spectral_b = spectral._process_chunk(image, spectral_phi_b, spectral_memory)
        spectral_changes_with_phi = not torch.equal(spectral_a[0], spectral_b[0])
        if variant == "03_no_spatial_phi_qk":
            assert spectral.use_phi and spectral_changes_with_phi
        else:
            assert not spectral.use_phi and not spectral_changes_with_phi
        reports[variant] = {
            "condition_encoder_absent": True,
            "copied_spatial_qk_layers": copied_layers,
            "spatial_phi_invariant": True,
            "spectral_phi_changes_qk_output": spectral_changes_with_phi,
        }
    return reports


def check_shared_initialization() -> dict:
    reference = build_full_reference(20260729).state_dict()
    reports = {}
    for variant in VARIANTS:
        current = build_model(variant, 20260729).state_dict()
        shared = [name for name in current if name in reference and current[name].shape == reference[name].shape]
        assert shared and all(torch.equal(current[name], reference[name]) for name in shared)
        reports[variant] = len(shared)
    return reports


def check_forward_backward() -> dict:
    measurement, response, metadata = small_inputs()
    reports = {}
    for variant in VARIANTS:
        model = build_model(variant, 20260729).train()
        output = model(measurement, response, metadata, collect_diagnostics=True)
        loss = output.cube.square().mean()
        loss.backward()
        bad = [name for name, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        nonzero = [name for name, p in model.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
        assert output.cube.shape == (1, 121, 32, 32)
        assert torch.isfinite(output.cube).all() and torch.isfinite(loss) and not bad and nonzero
        if variant in {"01_no_spectral_phi_qk", "03_no_spatial_phi_qk", "04_no_spatial_and_spectral_phi_qk"}:
            assert any("spectral.query" in name for name in nonzero)
            assert any("spectral.memory_key" in name for name in nonzero)
        else:
            assert not any("spectral" in name for name in nonzero)
        assert any("fine.attention.query" in name for name in nonzero)
        if variant in {"03_no_spatial_phi_qk", "04_no_spatial_and_spectral_phi_qk"}:
            assert not any("condition_encoder" in name for name, _ in model.named_parameters())
        reports[variant] = {"loss": float(loss.detach()), "nonzero_gradient_tensors": len(nonzero)}
    return reports


def check_checkpoint_identity() -> dict:
    run_versions = {variant: f"check/{variant}" for variant in VARIANTS}
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "last.pt"
        first = VARIANTS[0]
        save_checkpoint(path, {"model": {}}, run_versions[first], VARIANT_IDENTITIES[first])
        load_checkpoint(path, run_versions[first], VARIANT_IDENTITIES[first])
        rejected = 0
        rejected_cases = [
            (VARIANT_IDENTITIES[variant], run_versions[first])
            for variant in VARIANTS[1:]
        ] + [
            (VARIANT_IDENTITIES[first], run_versions[variant])
            for variant in VARIANTS[1:]
        ] + [(FULL_REFERENCE_IDENTITY, run_versions[first])]
        for identity, run_version in rejected_cases:
            try:
                load_checkpoint(path, run_version, identity)
            except RuntimeError:
                rejected += 1
        assert rejected == len(rejected_cases)
    return {"same_identity_loaded": True, "cross_identity_rejections": rejected}


def check_training_loop_contract() -> dict:
    """防止正式训练在第一轮后提前返回，却误报完成200轮。"""

    source_path = ROOT / "01_代码" / "decoder_v9" / "training.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    train_function = next(
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "train_model"
    )
    epoch_loops = [
        node for node in ast.walk(train_function)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "epoch"
    ]
    assert len(epoch_loops) == 1
    completion_returns = [
        node for node in ast.walk(train_function)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Dict)
        and any(
            isinstance(key, ast.Constant) and key.value == "status"
            for key in node.value.keys
        )
    ]
    assert len(completion_returns) == 1
    epoch_return_ids = {id(node) for node in ast.walk(epoch_loops[0]) if isinstance(node, ast.Return)}
    assert id(completion_returns[0]) not in epoch_return_ids
    return {"completion_return_outside_epoch_loop": True}


def check_zero_baseline_loss() -> dict:
    payload = json.loads(
        (ROOT / "02_配置" / "运行数据" / "损失参考值_patch256_v9.json").read_text(encoding="utf-8")
    )
    assert payload["identity"] == "v9_loss_c_zerocharb_train162_center_v2"
    assert payload["sample_count"] == 162
    assert payload["validation_or_test_used"] is False
    assert payload["values"]["measurement"] > 0.1
    assert float(charbonnier(torch.zeros(8))) == 0.0
    metadata = SystemMetadata.from_config(
        ImagingConfig(),
        "v9_ablation_zero_loss_check",
        spatial_shape=(32, 32),
        batch_size=1,
        device=torch.device("cpu"),
    )
    target = torch.zeros(1, 121, 32, 32)
    response = torch.ones_like(target)
    measurement = torch.zeros(1, 1, 32, 32)
    references = LossReferences(payload["values"], payload["latent_reference"])
    total, details = normalized_core_loss(
        target, target, measurement, response, metadata, references, "C"
    )
    assert float(total) == 0.0 and float(details["measurement"]) == 0.0
    return {
        "perfect_reconstruction_loss_c": float(total),
        "measurement_reference": payload["values"]["measurement"],
        "training_center_patches": payload["sample_count"],
    }


def main() -> None:
    report = {
        "full_reference": check_full_reference(),
        "no_spectral_phi_qk": check_no_spectral_phi(),
        "no_spectral_branch": check_no_spectral_branch(),
        "spatial_phi_ablations": check_no_spatial_phi(),
        "shared_initialization": check_shared_initialization(),
        "forward_backward": check_forward_backward(),
        "checkpoint_identity": check_checkpoint_identity(),
        "training_loop_contract": check_training_loop_contract(),
        "zero_baseline_loss": check_zero_baseline_loss(),
    }
    target = ROOT / "04_检查报告" / "V9_Phi因子消融结构验收.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
