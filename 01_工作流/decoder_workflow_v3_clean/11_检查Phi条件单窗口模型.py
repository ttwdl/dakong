"""第 11 步：检查 exp008 的 Phi 条件单窗口5/7阶段模型。

本脚本读取一个真实 128x128 ICVL 训练块，验证前向、正式损失、反向、
跨阶段 Memory 梯度以及零初始化 Phi 门是否能被梯度打开。它不创建训练结果。
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "01_代码"))

from script_environment import ensure_cuda_torch_python

ensure_cuda_torch_python(__file__)

import torch


def main() -> None:
    from decoder_v3.data import move_batch
    from decoder_v3.experiment import load_runtime_config, make_loaders, phi_unet_memory_rows
    from decoder_v3.models import build_model, count_parameters
    from decoder_v3.training import total_loss

    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU；检查没有创建训练结果。")

    device = torch.device("cuda")
    experiments = phi_unet_memory_rows()
    _imaging_config, references = load_runtime_config()
    raw_batch = next(iter(make_loaders(experiments[0])["train"]))
    batch = move_batch(raw_batch, device)

    expected_models = (
        "maun_x_5stage_phi_unet_memory_no_momentum",
        "maun_x_7stage_phi_unet_memory_no_momentum",
    )
    if tuple(row["model"] for row in experiments) != expected_models:
        raise RuntimeError("exp008 的5/7阶段模型映射不正确")

    print(f"真实 measurement：{tuple(batch['measurement'].shape)}")
    print(f"真实 target：{tuple(batch['target'].shape)}")
    for experiment in experiments:
        name = experiment["model"]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = build_model(name).to(device).train()

        if hasattr(model, "momentum") or any(
            key.startswith("momentum.") for key in model.state_dict()
        ):
            raise RuntimeError(f"{name} 不应包含动量模块或动量 checkpoint 键")

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(
                batch["measurement"],
                batch["calibrated_response"],
                batch["metadata"],
            )
            loss, details = total_loss(
                model, output, batch, references, experiment["loss_profile"]
            )
        loss.backward()

        expected_stages = 5 if "5stage" in name else 7
        if tuple(output.cube.shape) != (1, 121, 128, 128):
            raise RuntimeError(f"{name} 输出形状错误：{tuple(output.cube.shape)}")
        if len(output.stage_outputs) != expected_stages:
            raise RuntimeError(f"{name} 阶段数量错误：{len(output.stage_outputs)}")
        diagnostics = output.diagnostics
        required = {
            "momentum": False,
            "fista": False,
            "cross_stage_memory": "previous_denoiser_features",
            "conditioned_qk_only": True,
            "coarse_attention_fusion": "parallel_concat_1x1_residual",
        }
        for key, expected in required.items():
            if diagnostics.get(key) != expected:
                raise RuntimeError(f"{name} diagnostics[{key!r}] 不正确")
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{name} 正式损失出现 NaN/Inf")

        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        if not gradients or any(g is None for g in gradients):
            raise RuntimeError(f"{name} 存在没有进入计算图的可训练参数")
        if not all(bool(torch.isfinite(g).all()) for g in gradients):
            raise RuntimeError(f"{name} 梯度出现 NaN/Inf")

        # 第2阶段必须真实读取第1阶段隐藏特征，而不是只保留模块名称。
        memory_grad = model.denoisers[1].fine.attention.memory_key_value.weight.grad
        if not bool(memory_grad.abs().sum() > 0):
            raise RuntimeError(f"{name} 第二阶段 Memory K/V 没有有效梯度")

        # Phi 门虽以0初始化，但门自身必须在首个反向中获得非零梯度，训练后才能打开。
        phi_gate = model.denoisers[0].fine.attention.query_condition_gate
        latent_gate = model.denoisers[0].latent_channel_attention.output_gate
        fusion_weight = model.denoisers[0].coarse_parallel_fusion.weight
        if phi_gate.grad is None or not bool(phi_gate.grad.abs().sum() > 0):
            raise RuntimeError(f"{name} Phi 空间注意力门没有有效梯度")
        if latent_gate.grad is None or not bool(latent_gate.grad.abs().sum() > 0):
            raise RuntimeError(f"{name} Phi 潜通道注意力门没有有效梯度")
        if fusion_weight.grad is None or not bool(fusion_weight.grad.abs().sum() > 0):
            raise RuntimeError(f"{name} coarse 并行注意力融合层没有有效梯度")

        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        print(
            f"通过：{name}；参数={count_parameters(model):,}；"
            f"loss={float(loss.detach()):.6f}；峰值显存={peak_gb:.2f} GB"
        )
        del model, output, loss, details, gradients, memory_grad, phi_gate, latent_gate, fusion_weight
        gc.collect()
        torch.cuda.empty_cache()

    print("exp008 两个模型的真实前向、正式损失、反向和 Phi/Memory 梯度全部通过。")
    print("检查通过只证明代码链完整，不代表已经收敛或一定优于现有模型。")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n检查失败：{error}")
        raise SystemExit(1)
