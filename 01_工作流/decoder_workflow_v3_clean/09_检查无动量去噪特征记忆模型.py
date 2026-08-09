"""第 09 步：检查 exp007 两个无动量新模型的真实 patch、损失和反向。

直接打开并点击“运行”。本脚本只读数据和固定标定，不创建训练结果。它还会确认
模型中不存在 momentum 模块，并验证第二阶段去噪 Memory K/V 确实获得梯度。
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_cuda_torch_python

ensure_cuda_torch_python(__file__)

import torch


def main() -> None:
    from decoder_v3.data import move_batch
    from decoder_v3.experiment import (
        denoiser_memory_no_momentum_rows,
        load_runtime_config,
        make_loaders,
    )
    from decoder_v3.models import build_model, count_parameters
    from decoder_v3.training import total_loss

    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU；本脚本没有创建任何训练结果。")

    device = torch.device("cuda")
    experiments = denoiser_memory_no_momentum_rows()
    _imaging_config, references = load_runtime_config()

    print("[1/3] 从真实 ICVL 数据和固定标定建立 micro batch 1")
    raw_batch = next(iter(make_loaders(experiments[0])["train"]))
    batch = move_batch(raw_batch, device)
    print(f"      measurement：{tuple(batch['measurement'].shape)}")
    print(f"      target：{tuple(batch['target'].shape)}")

    print("[2/3] 依次检查5阶段和7阶段无动量模型")
    for index, experiment in enumerate(experiments, start=1):
        model_name = experiment["model"]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = build_model(model_name).to(device).train()

        if hasattr(model, "momentum"):
            raise RuntimeError(f"{model_name} 不应注册 momentum 模块")
        if any(key.startswith("momentum.") for key in model.state_dict()):
            raise RuntimeError(f"{model_name} checkpoint 中不应存在 momentum 参数键")

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            output = model(
                batch["measurement"],
                batch["calibrated_response"],
                batch["metadata"],
            )
            loss, details = total_loss(
                model,
                output,
                batch,
                references,
                experiment["loss_profile"],
            )
        loss.backward()

        expected_stages = 5 if "5stage" in model_name else 7
        if tuple(output.cube.shape) != (1, 121, 128, 128):
            raise RuntimeError(f"{model_name} 输出形状错误：{tuple(output.cube.shape)}")
        if len(output.stage_outputs) != expected_stages:
            raise RuntimeError(
                f"{model_name} 阶段数错误："
                f"expected={expected_stages}, actual={len(output.stage_outputs)}"
            )
        if output.diagnostics.get("fista") is not False:
            raise RuntimeError(f"{model_name} diagnostics 没有明确声明 fista=False")
        if output.diagnostics.get("momentum") is not False:
            raise RuntimeError(f"{model_name} diagnostics 没有明确声明 momentum=False")
        if output.diagnostics.get("cross_stage_memory") != "previous_denoiser_features":
            raise RuntimeError(f"{model_name} 没有使用上一阶段去噪隐藏特征记忆")
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{model_name} 正式损失不是有限值：{loss}")

        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.requires_grad
        ]
        if not gradients or any(gradient is None for gradient in gradients):
            raise RuntimeError(f"{model_name} 存在没有梯度的可训练参数")
        if not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
            raise RuntimeError(f"{model_name} 梯度包含 NaN/Inf")

        memory_gradient = (
            model.csformer[1]
            .fine.cross_stage_attention.memory_key_value.weight.grad
        )
        if memory_gradient is None or not bool(memory_gradient.abs().sum() > 0):
            raise RuntimeError(f"{model_name} 第二阶段 Memory K/V 没有有效梯度")

        peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
        print(
            f"  {index}/2 {model_name}：通过；"
            f"参数 {count_parameters(model):,}；"
            f"loss={float(loss.detach()):.6f}；峰值显存 {peak_gb:.2f} GB"
        )
        del model, output, loss, details, gradients, memory_gradient
        gc.collect()
        torch.cuda.empty_cache()

    print("[3/3] 两个无动量模型全部通过")
    print("提示：检查通过不代表模型已经收敛、精度更高或科研结论成立。")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n检查失败：{error}")
        raise SystemExit(1)
