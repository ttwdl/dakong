"""V9 第10项结构、concat-Q/K、随机初始化和前后向验收。"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v9 import MODEL_IDENTITY, build_model  # noqa: E402
from decoder_v9.checkpoint import (  # noqa: E402
    CHECKPOINT_SCHEMA_VERSION,
    load_checkpoint,
    save_checkpoint,
)
from decoder_v9.contracts import (  # noqa: E402
    RELATION_PHI_REFERENCE,
    RELATION_PHI_REFERENCE_KIND,
)
from decoder_v9.evaluation import load_v9_weights  # noqa: E402
from decoder_v9.models import common_blocks  # noqa: E402
from decoder_v9.models.calibrated_spatial_spectral_lite import (  # noqa: E402
    SpectralSoftmaxAttention,
)
from decoder_v9.models.common_blocks import ImagingConfig, SystemMetadata  # noqa: E402
from decoder_v9.objectives import LossReferences, charbonnier, normalized_core_loss  # noqa: E402
from decoder_v9.models.strict_sensing_aligned import (  # noqa: E402
    PixelChannelLayerNorm,
    SlotwiseLinearDownsample,
    StrictCarrierPyramid,
    StrictSpatialSpectralStage,
)


def check_concat(model: nn.Module) -> dict:
    for index, stage in enumerate(model.stage_modules):
        spectral = stage.spectral
        assert (spectral.query.in_features, spectral.query.out_features) == (32, 16)
        assert (spectral.self_key.in_features, spectral.self_key.out_features) == (32, 16)
        assert spectral.query.bias is None and spectral.self_key.bias is None
        if index == 0:
            assert spectral.memory_key is None
        else:
            assert spectral.memory_key is not None
            assert (spectral.memory_key.in_features, spectral.memory_key.out_features) == (32, 16)
            assert spectral.memory_key.bias is None
    spectral = model.stage_modules[1].spectral
    forbidden = ("query_image", "query_phi", "self_key_image", "self_key_phi", "memory_key_hidden", "memory_key_phi")
    assert not any(hasattr(spectral, name) for name in forbidden)
    assert not hasattr(spectral, "wavelength_embedding")
    assert not hasattr(spectral, "_feature_map")
    image = torch.randn(3, 121, 16)
    phi = torch.randn_like(image)
    joined = torch.cat((image, phi), dim=-1)
    assert joined.shape == (3, 121, 32)
    assert spectral.query(joined).shape == (3, 121, 16)
    return {
        "qk_input": [3, 121, 32],
        "qk_output": [3, 121, 16],
        "all_five_stages_checked": True,
        "qk_projection_activation": "none",
        "all_paths_concat": True,
        "wavelength_embedding_absent": True,
        "elu_feature_map_absent": True,
    }


def check_phi_reference() -> dict:
    release = ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1"
    response = np.load(release / "phi_calibrated.npy", mmap_mode="r")
    valid = np.load(release / "valid_pixel_mask.npy", mmap_mode="r")
    values = np.asarray(response[:, valid], dtype=np.float64)
    observed = float(np.sqrt(np.mean(values * values)))
    assert RELATION_PHI_REFERENCE_KIND == "valid_pixel_global_rms"
    assert math.isclose(observed, RELATION_PHI_REFERENCE, rel_tol=0.0, abs_tol=1e-12)

    sample = torch.from_numpy(np.asarray(response[:, :8, :8], dtype=np.float32).copy())
    scaled = sample / RELATION_PHI_REFERENCE
    assert torch.allclose(
        scaled * RELATION_PHI_REFERENCE,
        sample,
        atol=1e-7,
        rtol=1e-7,
    )
    assert torch.equal(sample == 0, scaled == 0)
    return {
        "kind": RELATION_PHI_REFERENCE_KIND,
        "reference": RELATION_PHI_REFERENCE,
        "recomputed_reference": observed,
        "fixed_scaling_invertible": True,
    }


def check_window_rms_and_softmax() -> dict:
    spectral = build_model().stage_modules[1].spectral.eval()
    content = torch.randn(2, 121, 16)
    normalized = spectral.normalize_window_content(content)
    scaled = spectral.normalize_window_content(content * 37.0)
    zeros = spectral.normalize_window_content(torch.zeros_like(content))
    assert torch.allclose(normalized, scaled, atol=2e-6, rtol=2e-6)
    assert torch.equal(zeros, torch.zeros_like(zeros)) and torch.isfinite(zeros).all()
    rms = normalized.float().square().mean(dim=(-2, -1)).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=2e-5, rtol=2e-5)

    query = torch.randn(2, 121, 16)
    key = torch.randn_like(query)
    value = torch.randn(2, 121, 16)
    observed = spectral._softmax_attention(query, key, value)
    logits = query @ key.transpose(-2, -1) / math.sqrt(16)
    assert logits.shape == (2, 121, 121)
    weights = torch.softmax(logits, dim=-1)
    expected = weights @ value
    assert torch.allclose(observed, expected, atol=2e-5, rtol=2e-5)
    return {
        "normalization": "whole_window_rms",
        "softmax_matches_explicit_formula": True,
        "full_relation_shape": [2, 121, 121],
        "scale": "1/sqrt(16)",
        "global_positive_scale_invariant": True,
        "zero_content_finite": True,
    }


def check_value_isolation() -> bool:
    model = build_model().eval()
    spectral = model.stage_modules[0].spectral
    image = torch.zeros(1, 121, 8, 8)
    phi = torch.rand_like(image)
    with torch.no_grad():
        residual, hidden = spectral(image, None, phi)
    assert torch.equal(residual, torch.zeros_like(residual))
    assert torch.equal(hidden, torch.zeros_like(hidden))

    spectral_memory = model.stage_modules[1].spectral
    with torch.no_grad():
        residual, hidden = spectral_memory(image, torch.zeros_like(image), phi)
    assert torch.equal(residual, torch.zeros_like(residual))
    assert torch.equal(hidden, torch.zeros_like(hidden))

    spatial_memory = model.stage_modules[1].fine.attention
    feature = torch.zeros(1, 24, 8, 8)
    condition = torch.rand_like(feature)
    with torch.no_grad():
        update = spatial_memory(feature, torch.zeros_like(feature), condition)
    assert torch.equal(update, torch.zeros_like(update))
    return True


def check_spectral_memory_and_residuals() -> dict:
    spectral = build_model().stage_modules[1].spectral.eval()
    image = torch.randn(2, 121, 16)
    memory = torch.randn_like(image, requires_grad=True)
    phi = torch.rand_like(image)
    captured_values: list[torch.Tensor] = []
    original_attention = spectral._softmax_attention

    def capture_value(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        captured_values.append(value.detach().clone())
        return original_attention(query, key, value)

    spectral._softmax_attention = capture_value
    self_result, memory_result = spectral._process_chunk(image, phi, memory)
    spectral._softmax_attention = original_attention
    assert memory_result is not None and len(captured_values) == 2
    assert torch.allclose(captured_values[0], spectral.normalize_window_content(image))
    assert torch.allclose(captured_values[1], spectral.normalize_window_content(memory.detach()))
    (self_result.square().mean() + memory_result.square().mean()).backward()
    assert memory.grad is not None and torch.isfinite(memory.grad).all()
    assert float(memory.grad.abs().sum()) > 0

    zero_update = build_model().stage_modules[0].spectral.eval()
    with torch.no_grad():
        zero_update.fusion.weight.zero_()
        for module in zero_update.ffn.modules():
            if isinstance(module, nn.Conv2d):
                module.weight.zero_()
    cube = torch.randn(1, 121, 8, 8)
    response = torch.rand_like(cube)
    with torch.no_grad():
        residual, hidden = zero_update(cube, None, response)
    assert torch.equal(hidden, cube)
    assert torch.equal(residual, torch.zeros_like(residual))
    return {
        "self_value_uses_normalized_current": True,
        "memory_value_uses_normalized_history": True,
        "memory_gradient_nonzero": True,
        "zero_updates_hidden_equals_input": True,
        "zero_updates_residual_is_zero": True,
    }


def check_spectral_ffn() -> dict:
    spectral = build_model().stage_modules[0].spectral.eval()
    assert isinstance(spectral.norm_ffn, PixelChannelLayerNorm)
    convolutions = [module for module in spectral.ffn if isinstance(module, nn.Conv2d)]
    assert len(convolutions) == 2
    assert (convolutions[0].in_channels, convolutions[0].out_channels) == (121, 484)
    assert (convolutions[1].in_channels, convolutions[1].out_channels) == (484, 121)
    assert all(module.kernel_size == (1, 1) and module.bias is None for module in convolutions)

    impulse = torch.zeros(1, 121, 4, 4)
    impulse[:, 0, 1, 2] = 1.0
    with torch.no_grad():
        update = spectral.ffn(spectral.norm_ffn(impulse))
    occupied = update.abs().sum(dim=1).nonzero(as_tuple=False)
    assert occupied.shape[0] == 1
    assert tuple(occupied[0].tolist()) == (0, 1, 2)
    return {
        "shape": "121->484->121",
        "pointwise_1x1_only": True,
        "single_pixel_no_spatial_leakage": True,
    }


def check_windows() -> dict:
    model = build_model()
    spectral = model.stage_modules[0].spectral.eval()
    value = torch.arange(121 * 5 * 7, dtype=torch.float32).reshape(1, 121, 5, 7)
    windows, info = spectral.partition_windows(value)
    restored = spectral.restore_windows(windows, info)
    assert windows.shape == (4, 121, 16)
    assert torch.equal(restored, value)

    # Fine空间4×4窗口与光谱4×4描述必须使用完全相同的16位置顺序。
    aligned = torch.arange(8 * 8, dtype=torch.float32).reshape(1, 1, 8, 8)
    spectral_input = aligned.repeat(1, 121, 1, 1)
    spectral_windows, _ = spectral.partition_windows(spectral_input)
    spatial_windows = model.stage_modules[0].fine.attention._windows(aligned)
    assert torch.equal(spectral_windows[:, 0, :], spatial_windows[:, :, 0])
    return {
        "padded_shape": list(windows.shape),
        "restore_exact": True,
        "fine_spatial_spectral_16_positions_exactly_aligned": True,
    }


def check_slot_order() -> dict:
    first = SlotwiseLinearDownsample(1, 1, 1)
    second = SlotwiseLinearDownsample(4, 1, 1)
    with torch.no_grad():
        first.slot_projection.weight.fill_(1.0)
        second.slot_projection.weight.fill_(1.0)
    source = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    result = second(first(source))
    assert result.shape == (1, 16, 1, 1)
    expected = torch.tensor(
        [0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15],
        dtype=torch.float32,
    )
    assert torch.equal(result.flatten(), expected)

    # 图像和 Phi 使用两个独立实例，但必须采用完全相同的槽位算法。
    image_pyramid = StrictCarrierPyramid()
    phi_pyramid = StrictCarrierPyramid()
    phi_pyramid.load_state_dict(image_pyramid.state_dict())
    paired = torch.randn(1, 121, 32, 32)
    image_carriers = image_pyramid.carriers(paired)
    phi_carriers = phi_pyramid.carriers(paired)
    assert all(torch.equal(image, phi) for image, phi in zip(image_carriers, phi_carriers))
    assert [tuple(value.shape) for value in image_carriers] == [
        (1, 24, 32, 32),
        (1, 48, 16, 16),
        (1, 96, 8, 8),
    ]

    # 单个原始像素在 attention 前只能落到各尺度的一个空间坐标，不能泄漏
    # 到相邻 coarse token；通道增多仅表示该像素所属的槽位描述。
    impulse = torch.zeros(1, 121, 32, 32)
    impulse[:, 0, 7, 11] = 1.0
    with torch.no_grad():
        image_pyramid.fine_projection.weight.fill_(1.0)
        image_pyramid.to_middle.slot_projection.weight.fill_(1.0)
        image_pyramid.to_coarse.slot_projection.weight.fill_(1.0)
    for carrier in image_pyramid.carriers(impulse):
        occupied = carrier.abs().sum(dim=1).nonzero(as_tuple=False)
        assert occupied.shape[0] == 1
    return {
        "coarse_exact_slot_order": expected.int().tolist(),
        "image_phi_same_algorithm": True,
        "image_phi_weights_separate": True,
        "single_pixel_no_pre_attention_leakage": True,
    }


def check_spatial_contract(model: nn.Module) -> dict:
    assert isinstance(model.condition_encoder, StrictCarrierPyramid)
    phi_weight = model.condition_encoder.fine_projection.weight
    image_weight = model.stage_modules[0].image_pyramid.fine_projection.weight
    assert phi_weight.data_ptr() != image_weight.data_ptr()
    assert not torch.equal(phi_weight, image_weight)
    depthwise = []
    for stage_index, stage in enumerate(model.stage_modules):
        assert isinstance(stage, StrictSpatialSpectralStage)
        assert not any(
            hasattr(stage, name)
            for name in ("input_projection", "down_to_middle", "down_to_coarse")
        )
        for name, module in stage.named_modules():
            if isinstance(module, nn.Conv2d) and module.kernel_size == (3, 3):
                assert name in {
                    "fine.ffn.net.2",
                    "middle.ffn.net.2",
                    "coarse.ffn.net.2",
                }
                assert module.groups == module.in_channels == module.out_channels
        for owner in (stage.image_pyramid, stage.up_to_middle, stage.fuse_middle, stage.up_to_fine, stage.fuse_fine, stage.spatial_output):
            assert not any(isinstance(module, nn.GroupNorm) for module in owner.modules())
            for module in owner.modules():
                if isinstance(module, nn.Conv2d):
                    assert module.kernel_size == (1, 1)
        for scale in ("fine", "middle", "coarse"):
            block = getattr(stage, scale)
            assert isinstance(block.norm_current, PixelChannelLayerNorm)
            assert isinstance(block.norm_ffn, PixelChannelLayerNorm)
            if stage_index:
                assert isinstance(block.norm_memory, PixelChannelLayerNorm)
            for name, module in block.named_modules():
                if isinstance(module, nn.Conv2d) and module.kernel_size == (3, 3):
                    assert "ffn.net.2" in name
                    assert module.groups == module.in_channels == module.out_channels
                    depthwise.append(f"stage{stage_index}.{scale}.{name}")
    from decoder_v9.models import calibrated_spatial_spectral_lite as attention_core

    assert not any(
        hasattr(attention_core, name)
        for name in ("SpatialSpectralPrior", "FullV9Model", "build_v9_model")
    )
    return {
        "direct_strict_stage_construction": True,
        "legacy_model_entrypoints_absent": True,
        "image_phi_weights_separate": True,
        "allowed_depthwise_3x3": depthwise,
    }


def check_spatial_phi_visibility() -> dict:
    model = build_model(20260729).train()
    release = ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1"
    response_np = np.load(release / "phi_calibrated.npy", mmap_mode="r")
    response = torch.from_numpy(
        np.asarray(response_np[:, :32, :32], dtype=np.float32).copy()
    ).unsqueeze(0)
    relation_response = (response / RELATION_PHI_REFERENCE).requires_grad_()
    wavelengths = torch.linspace(100.0, 600.0, 121).reshape(1, 121, 1, 1)
    cube = wavelengths.expand(1, 121, 32, 32).contiguous()
    stage = model.stage_modules[1]
    features = stage.image_pyramid(cube)
    conditions = model.condition_encoder(relation_response)
    ratios = {}
    relation_loss = torch.zeros(())
    phi_side_parameters = []
    for scale, feature, condition in zip(("fine", "middle", "coarse"), features, conditions):
        block = getattr(stage, scale)
        normalized_current = block.norm_current(feature)
        normalized_memory = block.norm_memory(feature)
        attention = block.attention
        channels = feature.shape[1]
        query_content = F.conv2d(normalized_current, attention.query.weight[:, :channels])
        query_phi = F.conv2d(condition, attention.query.weight[:, channels:])
        ratio = query_content.square().mean().sqrt() / query_phi.square().mean().sqrt().clamp_min(1e-12)
        ratios[scale] = float(ratio.detach())
        assert ratios[scale] < 15.0
        for projection, content in (
            (attention.query, normalized_current),
            (attention.self_key, normalized_current),
            (attention.memory_key, normalized_memory),
        ):
            assert projection is not None
            relation = projection(torch.cat((content, condition), dim=1))
            relation_loss = relation_loss + relation.square().mean()
            phi_side_parameters.append(projection.weight)
    relation_loss.backward()
    assert relation_response.grad is not None and float(relation_response.grad.abs().sum()) > 0
    for parameter in phi_side_parameters:
        assert parameter.grad is not None
        half = parameter.shape[1] // 2
        assert torch.isfinite(parameter.grad[:, half:]).all()
        assert float(parameter.grad[:, half:].abs().sum()) > 0
    return {
        "query_content_to_phi_rms_ratio": ratios,
        "all_scales_below_15": True,
        "phi_relation_gradient_nonzero": True,
    }


def check_determinism() -> bool:
    before = torch.random.get_rng_state()
    first = build_model(20260729)
    after = torch.random.get_rng_state()
    second = build_model(20260729)
    different = build_model(20260730)
    assert torch.equal(before, after)
    assert all(torch.equal(first.state_dict()[key], second.state_dict()[key]) for key in first.state_dict())
    assert any(not torch.equal(value, different.state_dict()[key]) for key, value in first.state_dict().items())
    return True


def check_forward_backward(model: nn.Module) -> dict:
    metadata = SystemMetadata.from_config(
        ImagingConfig(), "v9_structure_check", batch_size=1,
        spatial_shape=(32, 32), device=torch.device("cpu"),
    )
    measurement = torch.rand(1, 1, 32, 32)
    response = torch.rand(1, 121, 32, 32).clamp_min(0.02)
    spectral_phi = []
    condition_phi = []
    raw_hqs_phi = []
    handles = [
        stage.spectral.register_forward_pre_hook(
            lambda _m, args: spectral_phi.append(args[2].detach().clone())
        )
        for stage in model.stage_modules
    ]
    handles.append(
        model.condition_encoder.register_forward_pre_hook(
            lambda _m, args: condition_phi.append(args[0].detach().clone())
        )
    )
    original_hqs = common_blocks.hqs_data_update

    def capture_hqs(prior, current_measurement, current_response, current_metadata, alpha):
        raw_hqs_phi.append(current_response.data_ptr())
        return original_hqs(prior, current_measurement, current_response, current_metadata, alpha)

    with patch.object(common_blocks, "hqs_data_update", capture_hqs):
        output = model(measurement, response, metadata, collect_diagnostics=True)
    loss = output.cube.square().mean()
    loss.backward()
    for handle in handles:
        handle.remove()
    expected_relation = response / RELATION_PHI_REFERENCE
    assert len(condition_phi) == 1 and torch.equal(condition_phi[0], expected_relation)
    assert len(spectral_phi) == 5 and all(torch.equal(value, expected_relation) for value in spectral_phi)
    assert raw_hqs_phi == [response.data_ptr()] * 5
    assert torch.isfinite(output.cube).all() and torch.isfinite(loss)
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())

    invalid_metadata = SystemMetadata.from_config(
        ImagingConfig(), "v9_invalid_shape_check", batch_size=1,
        spatial_shape=(48, 48), device=torch.device("cpu"),
    )
    try:
        model(
            torch.rand(1, 1, 48, 48),
            torch.rand(1, 121, 48, 48),
            invalid_metadata,
        )
    except ValueError as error:
        assert "32" in str(error)
    else:
        raise AssertionError("不能被32整除的整网输入没有在入口被拒绝")
    return {
        "output_shape": list(output.cube.shape),
        "finite_forward_backward": True,
        "raw_phi_in_hqs_all_stages": True,
        "fixed_scaled_phi_in_spatial_and_spectral_qk": True,
        "whole_model_requires_multiple_of_32": True,
    }


def check_checkpoint_contract() -> dict:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "legacy.pt"
        model = build_model()
        torch.save(
            {
                "checkpoint_schema_version": 1,
                "project_version": "v6_clean",
                "model_identity": "legacy",
                "run_version": "legacy",
                # 即使参数名称和形状全部匹配，旧身份也必须被拒绝。
                "model": model.state_dict(),
            },
            path,
        )
        try:
            load_checkpoint(path, "legacy")
        except RuntimeError:
            pass
        else:
            raise AssertionError("训练续训入口接受了旧 checkpoint")
        try:
            load_v9_weights(model, path, "legacy")
        except RuntimeError:
            pass
        else:
            raise AssertionError("评估入口接受了旧 checkpoint")

        old_v9_path = root / "old_v9_v2.pt"
        torch.save(
            {
                "checkpoint_schema_version": 3,
                "project_version": "v9_clean",
                "model_identity": "v9_tenth_strict_concat_qk_no_elambda",
                "run_version": "legacy_v9_v2",
                "model": model.state_dict(),
            },
            old_v9_path,
        )
        try:
            load_checkpoint(old_v9_path, "legacy_v9_v2")
        except RuntimeError:
            pass
        else:
            raise AssertionError("训练续训入口接受了schema 3的旧V9 checkpoint")

        rank24_path = root / "rank24_v9.pt"
        torch.save(
            {
                "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                "project_version": "v9_clean",
                "model_identity": "v9_tenth_strict_softmax_prenorm_spectral_ffn",
                "run_version": "v9_rank24",
                "model": model.state_dict(),
            },
            rank24_path,
        )
        try:
            load_checkpoint(rank24_path, "v9_rank24")
        except RuntimeError as error:
            assert "模型身份不匹配" in str(error)
        else:
            raise AssertionError("训练续训入口接受了旧 rank-24 V9 checkpoint")

        valid_path = root / "valid_v9.pt"
        run_version = "v9_clean/checkpoint_contract_test"
        save_checkpoint(valid_path, {"model": model.state_dict()}, run_version)
        payload = load_v9_weights(build_model(), valid_path, run_version)
        assert payload["model_identity"] == MODEL_IDENTITY
        assert payload["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION == 6
        return {
            "legacy_rejected": True,
            "old_v9_v2_rejected": True,
            "rank24_v9_rejected_by_identity": True,
            "valid_v9_loaded": True,
        }


def check_zero_baseline_loss() -> dict:
    payload = json.loads(
        (ROOT / "02_配置" / "运行数据" / "损失参考值_patch256_v9.json").read_text(encoding="utf-8")
    )
    assert payload["identity"] == "v9_loss_c_zerocharb_train162_center_v2"
    assert payload["sample_count"] == 162
    assert payload["validation_or_test_used"] is False
    assert payload["measurement_reference_kind"] == "train162_center_measurement_signal_scale"
    assert payload["values"]["measurement"] > 0.1
    assert float(charbonnier(torch.zeros(8))) == 0.0
    metadata = SystemMetadata.from_config(
        ImagingConfig(),
        "v9_zero_loss_check",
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
    assert float(total) == 0.0
    assert float(details["measurement"]) == 0.0
    return {
        "charbonnier_zero_is_zero": True,
        "perfect_reconstruction_loss_c": float(total),
        "measurement_reference": payload["values"]["measurement"],
        "training_center_patches": payload["sample_count"],
    }


def main() -> None:
    model = build_model().train()
    report = {
        "project_version": "v9_clean",
        "model_identity": MODEL_IDENTITY,
        "concat": check_concat(model),
        "phi_reference": check_phi_reference(),
        "window_rms_and_softmax": check_window_rms_and_softmax(),
        "value_phi_isolation": check_value_isolation(),
        "spectral_memory_and_residuals": check_spectral_memory_and_residuals(),
        "spectral_ffn": check_spectral_ffn(),
        "windows": check_windows(),
        "slot_order": check_slot_order(),
        "spatial_contract": check_spatial_contract(model),
        "spatial_phi_visibility": check_spatial_phi_visibility(),
        "same_seed_bitwise_equal": check_determinism(),
        "forward_backward": check_forward_backward(model),
        "checkpoint_contract": check_checkpoint_contract(),
        "zero_baseline_loss": check_zero_baseline_loss(),
    }
    target = ROOT / "04_检查报告" / "V9结构与合同验收.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
