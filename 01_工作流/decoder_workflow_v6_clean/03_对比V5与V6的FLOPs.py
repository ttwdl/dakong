"""第3步：同一GPU、同一256输入对比 V5/V6 的参数、FLOPs、显存和速度。

脚本不训练、不更新参数。四个待测模型在独立子进程中运行，默认预热10次、
正式计时30次，并额外做一次 backward 以记录峰值；全程没有 optimizer.step()。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
V6_CODE = ROOT / "01_代码"
V5_ROOT = Path(r"G:\dadian\01_工作流\decoder_workflow_v5_clean")
V5_CODE = V5_ROOT / "01_代码"
REPORT_DIR = ROOT / "03_检查报告"


def attention_core_macs(family: str, stages: int) -> dict[str, int]:
    """独立计算注意力关系核心 MACs；投影卷积由 profiler 统计。"""

    sources = 2 * stages - 1  # 第一阶段仅 Self，后续阶段 Self+Memory。

    def local(height: int, width: int, channels: int, window: int) -> int:
        return 2 * height * width * window * window * channels

    def shuffle(height: int, width: int, channels: int, slot: int) -> int:
        length = (height // slot) * (width // slot)
        return 2 * slot * slot * length * length * channels

    if family == "v5":
        spatial_per_source = (
            local(256, 256, 32, 8)
            + local(128, 128, 64, 8)
            + shuffle(128, 128, 64, 8)
            + local(64, 64, 128, 8)
        )
        windows, bands, embed, slots = 1024, 121, 32, 64
        spectral_per_source = windows * bands * bands * (embed + slots)
    else:
        spatial_per_source = (
            local(256, 256, 24, 4)
            + shuffle(128, 128, 48, 16)
            + local(64, 64, 96, 8)
        )
        windows, bands, rank, slots = 4096, 121, 24, 16
        spectral_per_source = 2 * windows * bands * rank * slots
    return {
        "self_memory_sources": sources,
        "spatial_relation_macs": spatial_per_source * sources,
        "spectral_relation_macs": spectral_per_source * sources,
        "attention_relation_macs": (spatial_per_source + spectral_per_source) * sources,
    }


def build_case(family: str, stages: int, device: torch.device):
    if family == "v6":
        sys.path.insert(0, str(V6_CODE))
        from decoder_v6.models import ImagingConfig, SystemMetadata, build_v6_model

        model = build_v6_model(f"v6_{stages}stage_clean")
        metadata = SystemMetadata.from_config(
            ImagingConfig(), "v6_flops", batch_size=1, spatial_shape=(256, 256), device=device
        )
    else:
        sys.path.insert(0, str(V5_CODE))
        from decoder_v5.imaging_physics import ImagingConfig, SystemMetadata
        from decoder_v5.models.maun_x_phi_spatial_spectral_shuffle_pyramid_direct_fusion_no_momentum import (
            build_five_stage_direct_fusion_no_momentum,
            build_seven_stage_direct_fusion_no_momentum,
        )

        model = (
            build_five_stage_direct_fusion_no_momentum()
            if stages == 5
            else build_seven_stage_direct_fusion_no_momentum()
        )
        config = ImagingConfig()
        metadata = SystemMetadata.from_config(
            config,
            "v5_flops",
            spatial_shape=(256, 256),
            batch_size=1,
        )
        # V5 工厂在 CPU 创建元数据，显式移动其张量字段。
        metadata = SystemMetadata(
            **{
                **metadata.__dict__,
                "filter_index_map": metadata.filter_index_map.to(device),
                "phase_origin_rc": metadata.phase_origin_rc.to(device),
            }
        )
    return model.to(device).eval(), metadata


def worker(family: str, stages: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata = build_case(family, stages, device)
    torch.manual_seed(20260729)
    measurement = torch.rand(1, 1, 256, 256, device=device)
    response = torch.rand(1, 121, 256, 256, device=device).clamp_min_(0.02)
    context = (
        lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast("cpu", enabled=False)
    )
    warmup = int(os.environ.get("V6_FLOPS_WARMUP", "10"))
    repeats = int(os.environ.get("V6_FLOPS_REPEATS", "30"))

    with torch.inference_mode():
        for _ in range(warmup):
            with context():
                model(measurement, response, metadata)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(repeats):
            with context():
                model(measurement, response, metadata)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None

        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, with_flops=True) as profile:
            with context():
                model(measurement, response, metadata)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        profiler_flops = int(sum(int(item.flops or 0) for item in profile.key_averages()))

    # 单独测 forward+backward 峰值；只生成梯度，不创建优化器、不更新权重。
    model.train()
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with context():
        backward_output = model(measurement, response, metadata)
        backward_loss = backward_output.cube.square().mean()
    backward_loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    backward_peak = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    model.zero_grad(set_to_none=True)

    result = {
        "family": family,
        "stages": stages,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "warmup": warmup,
        "repeats": repeats,
        "mean_inference_ms": elapsed * 1000.0 / repeats,
        "peak_forward_memory_bytes": peak,
        "peak_forward_backward_memory_bytes": backward_peak,
        "optimizer_step": False,
        "profiler_reported_flops": profiler_flops,
        "mac_flop_convention": "1 MAC = 2 FLOPs",
        "analytical_attention_core": attention_core_macs(family, stages),
    }
    output = REPORT_DIR / f"performance_{family}_{stages}stage.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for family, stages in (("v5", 5), ("v6", 5), ("v5", 7), ("v6", 7)):
        command = [sys.executable, str(Path(__file__).resolve()), "--family", family, "--stages", str(stages)]
        completed = subprocess.run(command, cwd=ROOT, env=os.environ.copy(), text=True)
        if completed.returncode:
            raise SystemExit(f"{family} {stages}阶段性能检查失败，返回码 {completed.returncode}")
    records = [
        json.loads((REPORT_DIR / f"performance_{family}_{stages}stage.json").read_text(encoding="utf-8"))
        for family, stages in (("v5", 5), ("v6", 5), ("v5", 7), ("v6", 7))
    ]
    by_key = {(item["family"], item["stages"]): item for item in records}
    comparisons = {}
    for stages in (5, 7):
        old, new = by_key[("v5", stages)], by_key[("v6", stages)]
        comparisons[str(stages)] = {
            "parameter_reduction": 1.0 - new["parameters"] / old["parameters"],
            "profiler_flops_reduction": 1.0 - new["profiler_reported_flops"] / old["profiler_reported_flops"] if old["profiler_reported_flops"] else None,
            "attention_core_macs_reduction": 1.0 - new["analytical_attention_core"]["attention_relation_macs"] / old["analytical_attention_core"]["attention_relation_macs"],
            "latency_reduction": 1.0 - new["mean_inference_ms"] / old["mean_inference_ms"],
        }
    summary = {"records": records, "comparisons": comparisons}
    (REPORT_DIR / "V5_V6_FLOPs对比.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("v5", "v6"))
    parser.add_argument("--stages", type=int, choices=(5, 7))
    arguments = parser.parse_args()
    if arguments.family:
        worker(arguments.family, arguments.stages)
    else:
        main()
