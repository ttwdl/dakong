"""V3 Clean 运行检查。

只检查真正影响运行的条件：CUDA、数据、标定、真实 patch 前向、损失和梯度。
源码版本、参数变化和文档变化只记录为警告，不再阻塞研究迭代。
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = next(
    path for path in PROJECT_ROOT.iterdir()
    if path.is_dir() and (path / "decoder_v3").is_dir()
)
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_cuda_torch_python  # noqa: E402

ensure_cuda_torch_python(__file__)

import torch  # noqa: E402

from decoder_v3.data import move_batch  # noqa: E402
from decoder_v3.experiment import (  # noqa: E402
    calibration_release,
    load_runtime_config,
    load_user_settings,
    make_loaders,
    selected_experiment,
)
from decoder_v3.models import build_model, count_parameters  # noqa: E402
from decoder_v3.training import total_loss  # noqa: E402


def main() -> None:
    settings = load_user_settings()
    experiment = selected_experiment()
    print(f"V3 Clean {settings.PROJECT_VERSION} / {settings.EXPERIMENT_VERSION}")
    print("[1/4] 检查 CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU；训练需要在 CUDA 环境运行。")
    device = torch.device("cuda")
    print(f"      GPU：{torch.cuda.get_device_name(device)}")

    print("[2/4] 检查数据、标定和运行配置")
    release = calibration_release(experiment["calibration_release"])
    _imaging_config, references = load_runtime_config()
    print(f"      标定 release：{release.release_id}")
    print("[3/4] 从真实 ICVL patch 建立一次训练 batch")
    loaders = make_loaders(experiment)
    raw_batch = next(iter(loaders["train"]))
    batch = move_batch(raw_batch, device)
    print(f"      measurement：{tuple(batch['measurement'].shape)}")
    print(f"      target：{tuple(batch['target'].shape)}")

    print(f"[4/4] 检查当前模型 {settings.SELECTED_MODEL} 的真实前向、正式损失和反向")
    for index, model_name in enumerate((settings.SELECTED_MODEL,), start=1):
        torch.cuda.empty_cache()
        model = build_model(model_name).to(device).train()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"])
            loss, _details = total_loss(model, output, batch, references, experiment["loss_profile"])
        expected_shape = (batch["target"].shape[0], 121, settings.PATCH_SIZE, settings.PATCH_SIZE)
        if tuple(output.cube.shape) != expected_shape:
            raise RuntimeError(f"{model_name} 输出形状错误：expected={expected_shape}, actual={tuple(output.cube.shape)}")
        if not torch.isfinite(loss):
            raise RuntimeError(f"{model_name} 的损失不是有限值：{loss}")
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if not gradients or not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
            raise RuntimeError(f"{model_name} 的梯度缺失或包含 NaN/Inf")
        latent_attention = getattr(model, "latent_attention", None)
        attention_gate = getattr(latent_attention, "gate", None)
        if attention_gate is not None:
            if attention_gate.grad is None or not bool(torch.isfinite(attention_gate.grad).all()):
                raise RuntimeError(f"{model_name} 的潜空间注意力门控没有有限梯度")
        peak = torch.cuda.max_memory_allocated(device) / 1024**3
        print(
            f"  {index:02d}/1 {model_name}：通过；"
            f"参数 {count_parameters(model):,}；峰值显存 {peak:.2f} GB"
        )
        del model, output, loss, gradients
        gc.collect()

    print("\nV3 Clean 运行检查全部通过。")
    print("提示：检查只证明当前代码可以运行，不代表模型已经收敛或指标优秀。")


if __name__ == "__main__":
    main()
