"""真实 ICVL、CUDA BF16、micro=4 的一次性显存和梯度验收。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v9.data import move_batch  # noqa: E402
from decoder_v9.experiment import load_runtime_config, make_loaders  # noqa: E402
from decoder_v9.models import build_model  # noqa: E402
from decoder_v9.training import total_loss  # noqa: E402


def load_settings():
    spec = importlib.util.spec_from_file_location("v9_settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.validate_user_settings()
    return module


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("真实 ICVL BF16 验收需要 CUDA")
    settings = load_settings()
    row = settings.experiment_row()
    model = build_model(row["seed"]).cuda().train()
    loaders = make_loaders(row)
    _, references = load_runtime_config(row)
    batch = move_batch(next(iter(loaders["train"])), torch.device("cuda"))
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"])
        loss, _details = total_loss(model, output, batch, references, "B")
    loss.backward()
    assert torch.isfinite(output.cube).all() and torch.isfinite(loss)
    bad = [name for name, parameter in model.named_parameters() if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
    if bad:
        raise RuntimeError(f"出现非有限梯度：{bad[:12]}")
    report = {
        row["model_identity"]: {
            "loss": float(loss.detach()),
            "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "finite": True,
            "optimizer_created": False,
            "training_purpose": row["training_purpose"],
        }
    }
    target = ROOT / "04_检查报告" / "V9真实ICVL_BF16_micro4验收.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

