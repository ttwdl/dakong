"""用真实 ICVL、V6 固定 Phi 和 Loss B 检查一次光谱 Memory 梯度。

该脚本使用训练协议中的 micro batch=4，但不创建优化器、不更新权重、不保存
checkpoint。输出只写入03_检查报告。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v6.data import move_batch, set_experiment_random_state  # noqa: E402
from decoder_v6.experiment import load_runtime_config, make_loaders  # noqa: E402
from decoder_v6.models import build_v6_model  # noqa: E402
from decoder_v6.training import total_loss  # noqa: E402


def gradient_stats(parameter: torch.nn.Parameter) -> dict[str, float | bool]:
    gradient = parameter.grad
    if gradient is None:
        return {"present": False, "l1": 0.0, "rms": 0.0}
    return {
        "present": True,
        "finite": bool(torch.isfinite(gradient).all()),
        "l1": float(gradient.detach().abs().sum()),
        "rms": float(gradient.detach().float().square().mean().sqrt()),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("真实 V6 梯度检查需要 CUDA GPU")
    # 梯度有效性与 Clean/Mixed 身份无关；固定使用无噪声五阶段，便于重复检查。
    experiment = __import__("decoder_v6.experiment", fromlist=["direct_fusion_clean_rows"]).direct_fusion_clean_rows()[0]
    if int(experiment["micro_batch_size"]) != 4:
        raise RuntimeError("当前协议要求 micro batch 固定为4")
    set_experiment_random_state(int(experiment["seed"]))
    loaders = make_loaders(experiment)
    _, references = load_runtime_config(experiment)
    raw = next(iter(loaders["train"]))
    batch = move_batch(raw, torch.device("cuda"))
    model = build_v6_model(experiment["model"], int(experiment["seed"])).cuda().train()

    hidden_stats: list[dict[str, float | int]] = []
    handles = []
    for stage, denoiser in enumerate(model.denoisers):
        def record(_module, inputs, outputs, stage=stage):
            cube, _memory, _phi = inputs
            _residual, hidden = outputs
            hidden_stats.append({
                "stage": stage,
                "physical_std": float(cube.detach().float().std()),
                "hidden_std": float(hidden.detach().float().std()),
                "hidden_to_physical_std_ratio": float(hidden.detach().float().std() / cube.detach().float().std().clamp_min(1e-12)),
            })
        handles.append(denoiser.spectral.register_forward_hook(record))

    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"])
        loss, details = total_loss(model, output, batch, references, "B")
    if not torch.isfinite(loss):
        raise RuntimeError("真实 Loss B 出现 NaN 或 Inf")
    loss.backward()
    for handle in handles:
        handle.remove()

    stages: dict[str, dict] = {}
    for stage in range(model.stages):
        spectral = model.denoisers[stage].spectral
        row = {
            "query_image": gradient_stats(spectral.query_image.weight),
            "query_phi": gradient_stats(spectral.query_phi.weight),
            "self_key_image": gradient_stats(spectral.self_key_image.weight),
            "self_key_phi": gradient_stats(spectral.self_key_phi.weight),
        }
        if stage > 0:
            row["memory_key_hidden"] = gradient_stats(spectral.memory_key_hidden.weight)
            row["memory_key_phi"] = gradient_stats(spectral.memory_key_phi.weight)
            self_l1 = row["self_key_image"]["l1"] + row["self_key_phi"]["l1"]
            memory_l1 = row["memory_key_hidden"]["l1"] + row["memory_key_phi"]["l1"]
            row["memory_to_self_key_l1_ratio"] = memory_l1 / max(self_l1, 1e-30)
        stages[str(stage)] = row

    report = {
        "data": "real_icvl_121_cache",
        "calibration": str(experiment["calibration_release"]),
        "loss": "Loss B",
        "batch_size": int(batch["target"].shape[0]),
        "optimizer_created": False,
        "optimizer_step": False,
        "loss_total": float(loss.detach()),
        "loss_components": {name: float(value.detach()) for name, value in details.items()},
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "hidden_statistics": hidden_stats,
        "spectral_gradient_statistics": stages,
    }
    report_path = ROOT / "03_检查报告" / "真实ICVL_V6Phi_LossB光谱Memory梯度.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    model.zero_grad(set_to_none=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n只读梯度检查完成，没有优化器更新：{report_path}")


if __name__ == "__main__":
    main()
