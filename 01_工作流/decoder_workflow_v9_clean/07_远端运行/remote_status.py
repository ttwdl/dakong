"""在远端只读汇总预检、checkpoint 和完成状态。"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_settings():
    spec = importlib.util.spec_from_file_location("v9_remote_settings", ROOT / "00_实验设置.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.validate_user_settings()
    return module


def main() -> None:
    settings = load_settings()
    row = settings.experiment_row()
    run = (
        Path(settings.RESULT_ROOT)
        / row["experiment_version"]
        / row["model_identity"]
        / f"seed{row['seed']}"
        / row["noise_mode"]
    )
    report: dict = {
        "remote_directory": str(ROOT),
        "execution_site": row["execution_site"],
        "model_identity": row["model_identity"],
        "run_directory": str(run),
    }

    preflight = ROOT / "04_检查报告" / "V9真实ICVL_BF16_micro4验收.json"
    if preflight.is_file():
        report["a100_preflight"] = json.loads(preflight.read_text(encoding="utf-8"))
    else:
        report["a100_preflight"] = "尚未完成"

    checkpoint = run / "last.pt"
    if checkpoint.is_file():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        history = payload.get("history", [])
        report["checkpoint"] = {
            "epoch": int(payload.get("epoch", 0)),
            "batch_cursor": int(payload.get("batch_cursor", 0)),
            "optimizer_step": int(payload.get("optimizer_step", 0)),
            "last_history": history[-1] if history else None,
            "size_gib": checkpoint.stat().st_size / 1024**3,
        }
    else:
        report["checkpoint"] = "尚未生成"

    completed = run / "training_completed.json"
    report["training_completed"] = (
        json.loads(completed.read_text(encoding="utf-8")) if completed.is_file() else False
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

