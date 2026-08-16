"""对 V9 光谱/Phi 消融执行真实 ICVL、BF16、micro=4 的可选验收。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v9.data import move_batch  # noqa: E402
from decoder_v9.experiment import experiment_rows, load_runtime_config, make_loaders  # noqa: E402
from decoder_v9.models import build_model  # noqa: E402
from decoder_v9.training import total_loss  # noqa: E402


def selected_rows() -> list[dict]:
    rows = experiment_rows()
    raw = os.environ.get("V9_ABLATION_INDEX")
    return rows if raw is None else [rows[int(raw)]]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("真实 ICVL BF16 验收需要 CUDA")
    report = {}
    for row in selected_rows():
        model = build_model(row["variant"], row["seed"]).cuda().train()
        loaders = make_loaders(row)
        _, references = load_runtime_config(row)
        batch = move_batch(next(iter(loaders["train"])), torch.device("cuda"))
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch["measurement"], batch["calibrated_response"], batch["metadata"])
            loss, _ = total_loss(model, output, batch, references, "C")
        loss.backward()
        bad = [name for name, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        nonzero = [name for name, p in model.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
        if bad or not nonzero or not torch.isfinite(output.cube).all() or not torch.isfinite(loss):
            raise RuntimeError(f"{row['variant']} 的 BF16 前后向或梯度异常：{bad[:8]}")
        spectral_qk_nonzero = [name for name in nonzero if ".spectral." in name and any(key in name for key in ("query", "self_key", "memory_key"))]
        spatial_qk_nonzero = [
            name for name in nonzero
            if ".attention." in name
            and any(level in name for level in (".fine.", ".middle.", ".coarse."))
            and any(key in name for key in ("query", "self_key", "memory_key"))
        ]
        if row["variant"] != "02_no_spectral_branch" and not spectral_qk_nonzero:
            raise RuntimeError("光谱 Q/K 没有非零梯度")
        if not spatial_qk_nonzero:
            raise RuntimeError("空间 Q/K 没有非零梯度")
        report[row["variant"]] = {
            "model_identity": row["model_identity"],
            "loss_profile": "C",
            "loss": float(loss.detach()),
            "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "nonzero_gradient_tensors": len(nonzero),
            "spectral_qk_nonzero_gradient_tensors": len(spectral_qk_nonzero),
            "spatial_qk_nonzero_gradient_tensors": len(spatial_qk_nonzero),
            "finite": True,
        }
        del model, loaders, batch, output, loss
        torch.cuda.empty_cache()
    suffix = "全部" if os.environ.get("V9_ABLATION_INDEX") is None else next(iter(report))
    target = ROOT / "04_检查报告" / f"V9最小消融真实ICVL_BF16_micro4验收_{suffix}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
