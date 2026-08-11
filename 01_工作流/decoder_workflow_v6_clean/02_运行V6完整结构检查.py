"""第2步：执行对齐、禁止项、256 forward 和一次 backward 检查。

直接点击运行即可。脚本会让5阶段与7阶段在独立子进程中检查，避免显存残留。
它不创建优化器，也不会更新或保存模型权重。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "01_代码"
REPORT_DIR = ROOT / "03_检查报告"
sys.path.insert(0, str(CODE))

from decoder_v6.models import ImagingConfig, SystemMetadata, build_v6_model  # noqa: E402
from decoder_v6.models.calibrated_spatial_spectral_lite import (  # noqa: E402
    BANDS,
    LowRankSpectralAttention,
    PhiConditionPyramid,
)


FORBIDDEN = (
    "momentum", "memory_gate", "local_memory_gate", "shuffle_memory_gate",
    "self_gate", "query_condition_gate", "physical_residual_gate",
    "latent_48_attention", "middle_local_attention",
)


def check_alignment() -> dict[str, object]:
    spectral = LowRankSpectralAttention(use_memory=False)
    cube = torch.arange(BANDS * 16 * 16, dtype=torch.float32).reshape(1, BANDS, 16, 16)
    windows, shape_info = spectral.partition_windows(cube)
    restored = spectral.restore_windows(windows, shape_info)
    assert torch.equal(cube, restored), "光谱窗口划分与恢复没有保持槽位一一对应"

    encoder = PhiConditionPyramid()
    response = torch.zeros(1, BANDS, 16, 16)
    response[0, 7, 5, 6] = 1.0
    with torch.no_grad():
        fine, middle, coarse = encoder(response)
    # 1×1投影会改变通道，但不应让非零响应扩散到其他空间位置。
    assert fine[0, :, 5, 6].abs().sum() > 0
    fine_energy = fine.abs().sum(dim=1)
    assert torch.count_nonzero(fine_energy).item() == 1
    assert torch.count_nonzero(middle.abs().sum(dim=1)).item() == 1
    assert torch.count_nonzero(coarse.abs().sum(dim=1)).item() == 1

    # 精确检查顺序：输出通道必须按“位置槽位 -> 特征通道”排列。
    source = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(1, 2, 4, 4)
    reordered = encoder._position_major_unshuffle(source, 2)
    expected = torch.empty_like(reordered)
    for row_slot in range(2):
        for column_slot in range(2):
            slot = row_slot * 2 + column_slot
            for channel in range(2):
                expected[:, slot * 2 + channel] = source[
                    :, channel, row_slot::2, column_slot::2
                ]
    assert torch.equal(reordered, expected), "Phi 条件不是位置优先重排"

    # Coarse 特征经过两次 2× 重排，所以 Phi 也必须逐元素等于相同的两级重排，
    # 而不是仅仅形状相同的一次 4× 重排。
    coarse_source = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(1, 3, 8, 8)
    two_level_phi = encoder._position_major_unshuffle(
        encoder._position_major_unshuffle(coarse_source, 2), 2
    )
    two_level_feature_order = torch.empty_like(two_level_phi)
    channels = coarse_source.shape[1]
    for outer_row in range(2):
        for outer_column in range(2):
            outer_slot = outer_row * 2 + outer_column
            for inner_row in range(2):
                for inner_column in range(2):
                    inner_slot = inner_row * 2 + inner_column
                    for channel in range(channels):
                        output_channel = (
                            outer_slot * 4 * channels + inner_slot * channels + channel
                        )
                        two_level_feature_order[:, output_channel] = coarse_source[
                            :,
                            channel,
                            2 * outer_row + inner_row :: 4,
                            2 * outer_column + inner_column :: 4,
                        ]
    assert torch.equal(two_level_phi, two_level_feature_order), (
        "Coarse Phi 没有匹配特征的两级嵌套槽位顺序"
    )
    one_level_four = encoder._position_major_unshuffle(coarse_source, 4)
    assert not torch.equal(two_level_phi, one_level_four), (
        "测试样本未区分两级2×和一级4×槽位顺序"
    )
    return {
        "spectral_partition_roundtrip": True,
        "single_pixel_phi_no_spatial_spread": True,
        "phi_condition_position_major_order": True,
        "phi_coarse_matches_two_level_feature_order": True,
        "spectral_window_shape_at_256": [4096, 121, 16],
        "query_key_shape_at_256": [4096, 121, 24],
    }


def worker(stages: int, backward: bool) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    experiment = f"v6_{stages}stage_clean"
    model = build_v6_model(experiment).to(device)
    names = tuple(name.lower() for name, _ in model.named_modules()) + tuple(name.lower() for name in model.state_dict())
    for forbidden in FORBIDDEN:
        assert not any(forbidden in name for name in names), f"发现禁止项：{forbidden}"

    torch.manual_seed(20260729)
    response = torch.rand(1, BANDS, 256, 256, device=device, dtype=torch.float32).clamp_min_(0.02)
    measurement = torch.rand(1, 1, 256, 256, device=device, dtype=torch.float32)
    metadata = SystemMetadata.from_config(
        ImagingConfig(), "v6_structure_check", batch_size=1, spatial_shape=(256, 256), device=device
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train(backward)
    context = torch.autocast(device_type="cuda", dtype=dtype) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    with context:
        output = model(measurement, response, metadata)
        assert output.cube.shape == (1, BANDS, 256, 256)
        assert len(output.stage_outputs) == stages
        loss = output.cube.square().mean()
    gradient_summary: dict[str, float] = {}
    if backward:
        loss.backward()
        required_fragments = (
            "hypanet", "condition_encoder", "denoisers.0.fine", "denoisers.0.middle",
            "denoisers.0.coarse", "denoisers.0.spectral.query_image",
            "denoisers.1.spectral.memory_key_hidden", "denoisers.1.domain_fusion",
        )
        for fragment in required_fragments:
            values = [p.grad for name, p in model.named_parameters() if fragment in name and p.requires_grad]
            assert values and any(value is not None and torch.isfinite(value).all() and value.abs().sum() > 0 for value in values), f"缺少有效梯度：{fragment}"
            gradient_summary[fragment] = float(sum(value.abs().sum().item() for value in values if value is not None))
    peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    result = {
        "experiment": experiment,
        "device": str(device),
        "dtype": str(dtype),
        "forward": True,
        "backward": backward,
        "output_shape": list(output.cube.shape),
        "stage_outputs": len(output.stage_outputs),
        "peak_memory_bytes": peak,
        "spectral_debug_shapes": model.denoisers[-1].spectral.last_debug_shapes,
        "gradient_l1": gradient_summary,
    }
    (REPORT_DIR / f"worker_{stages}stage.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    alignment = check_alignment()
    for stages, backward in ((5, True), (7, False)):
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(stages)]
        if backward:
            command.append("--backward")
        completed = subprocess.run(command, cwd=ROOT, env=os.environ.copy(), text=True)
        if completed.returncode:
            raise SystemExit(f"{stages}阶段检查失败，返回码 {completed.returncode}")
    workers = [json.loads((REPORT_DIR / f"worker_{stage}stage.json").read_text(encoding="utf-8")) for stage in (5, 7)]
    summary = {"alignment": alignment, "workers": workers, "optimizer_step": False, "training": False}
    (REPORT_DIR / "V6结构与梯度检查.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n通过：对齐、5/7阶段 forward、5阶段 backward；没有优化器更新。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, choices=(5, 7))
    parser.add_argument("--backward", action="store_true")
    arguments = parser.parse_args()
    if arguments.worker:
        worker(arguments.worker, arguments.backward)
    else:
        main()
