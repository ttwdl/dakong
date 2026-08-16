#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/activate_env.sh"

python - <<'PY'
import json
from pathlib import Path
import torch

from decoder_v9.models import build_model
from decoder_v9.objectives import charbonnier

root = Path.cwd()
cache = Path("/project/zhaoxiaona/dadian/01_工作流/decoder_workflow/03_运行数据/icvl_121_float32_cache")
manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
loss_reference = json.loads(
    Path("02_配置/运行数据/损失参考值_patch256_v9.json").read_text(encoding="utf-8")
)
scenes = manifest.get("scenes", {})
files = sum((cache / row["cache_file"]).is_file() for row in scenes.values())
spatial_model = build_model("03_no_spatial_phi_qk")
combined_model = build_model("04_no_spatial_and_spectral_phi_qk")
spatial_qk_shapes = sorted({
    tuple(block.attention.query.weight.shape)
    for stage in spatial_model.stage_modules
    for block in (stage.fine, stage.middle, stage.coarse)
})
combined_spectral_qk_shapes = sorted({
    tuple(stage.spectral.query.weight.shape) for stage in combined_model.stage_modules
})
condition_names = {
    variant: [name for name, _ in model.named_parameters() if "condition_encoder" in name]
    for variant, model in {
        "03_no_spatial_phi_qk": spatial_model,
        "04_no_spatial_and_spectral_phi_qk": combined_model,
    }.items()
}
banned = [
    str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
    and (path.suffix.lower() in {".pt", ".pth", ".ckpt"} or "events.out.tfevents" in path.name)
]
report = {
    "torch": torch.__version__,
    "cuda_available_on_login": torch.cuda.is_available(),
    "icvl_manifest": len(scenes),
    "icvl_files": files,
    "array_2": "03_no_spatial_phi_qk",
    "array_3": "04_no_spatial_and_spectral_phi_qk",
    "spatial_qk_shapes": spatial_qk_shapes,
    "combined_spectral_qk_shapes": combined_spectral_qk_shapes,
    "condition_encoder_parameters": condition_names,
    "banned_uploaded_files": banned,
    "loss_reference_identity": loss_reference.get("identity"),
    "loss_reference_samples": loss_reference.get("sample_count"),
    "measurement_reference": loss_reference.get("values", {}).get("measurement"),
    "charbonnier_zero": float(charbonnier(torch.zeros(8))),
}
print(json.dumps(report, ensure_ascii=False))
if torch.__version__ != "2.7.1+cu126":
    raise RuntimeError(f"远端 PyTorch 版本不符合合同：{torch.__version__}")
if len(scenes) != 202 or files != 202:
    raise RuntimeError("远端 ICVL 缓存不是完整 202/202")
if spatial_qk_shapes != [(24, 24, 1, 1), (48, 48, 1, 1), (96, 96, 1, 1)]:
    raise RuntimeError(f"数组2/3空间Q/K形状错误：{spatial_qk_shapes}")
if combined_spectral_qk_shapes != [(16, 16)]:
    raise RuntimeError(f"数组3光谱Q/K形状错误：{combined_spectral_qk_shapes}")
if any(condition_names.values()):
    raise RuntimeError(f"空间Phi消融仍含条件编码器参数：{condition_names}")
if banned:
    raise RuntimeError(f"上传包混入 checkpoint 或 TensorBoard：{banned}")
if loss_reference.get("identity") != "v9_loss_c_zerocharb_train162_center_v2":
    raise RuntimeError("远端 Loss C 参考身份不是零基线新版")
if loss_reference.get("sample_count") != 162 or loss_reference.get("validation_or_test_used") is not False:
    raise RuntimeError("远端 Loss C 参考不是 162 个纯训练中心 patch")
if loss_reference.get("values", {}).get("measurement", 0.0) <= 0.1:
    raise RuntimeError("远端 measurement 参考仍疑似旧 epsilon 常数")
if float(charbonnier(torch.zeros(8))) != 0.0:
    raise RuntimeError("远端 Charbonnier 零误差不为零")
PY
