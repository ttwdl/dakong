#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/activate_env.sh"

python - <<'PY'
import json
import pathlib
import torch

from decoder_v9 import MODEL_IDENTITY, build_model
from decoder_v9.objectives import charbonnier

cache = pathlib.Path("/project/zhaoxiaona/dadian/01_工作流/decoder_workflow/03_运行数据/icvl_121_float32_cache")
manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
loss_reference = json.loads(
    pathlib.Path("02_配置/运行数据/损失参考值_patch256_v9.json").read_text(encoding="utf-8")
)
scenes = manifest.get("scenes", {})
files = sum((cache / row["cache_file"]).is_file() for row in scenes.values())
model = build_model()
query_shape = tuple(model.stage_modules[0].spectral.query.weight.shape)
print(json.dumps({
    "python_torch": torch.__version__,
    "model_identity": MODEL_IDENTITY,
    "query_weight_shape": query_shape,
    "icvl_manifest_scenes": len(scenes),
    "icvl_existing_files": files,
    "loss_reference_identity": loss_reference.get("identity"),
    "loss_reference_samples": loss_reference.get("sample_count"),
    "measurement_reference": loss_reference.get("values", {}).get("measurement"),
    "charbonnier_zero": float(charbonnier(torch.zeros(8))),
}, ensure_ascii=False))
if len(scenes) != 202 or files != 202:
    raise RuntimeError("远端 ICVL 缓存不是完整 202/202")
if torch.__version__ != "2.7.1+cu126":
    raise RuntimeError(f"远端 PyTorch 版本不符合合同：{torch.__version__}")
if query_shape != (16, 32):
    raise RuntimeError(f"远端模型不是原生16槽 Q/K：{query_shape}")
if loss_reference.get("identity") != "v9_loss_c_zerocharb_train162_center_v2":
    raise RuntimeError("远端 Loss C 参考身份不是零基线新版")
if loss_reference.get("sample_count") != 162 or loss_reference.get("validation_or_test_used") is not False:
    raise RuntimeError("远端 Loss C 参考不是 162 个纯训练中心 patch")
if loss_reference.get("values", {}).get("measurement", 0.0) <= 0.1:
    raise RuntimeError("远端 measurement 参考仍疑似旧 epsilon 常数")
if float(charbonnier(torch.zeros(8))) != 0.0:
    raise RuntimeError("远端 Charbonnier 零误差不为零")
PY
