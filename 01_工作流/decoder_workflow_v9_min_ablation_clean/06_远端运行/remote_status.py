"""在远端只读汇总两个数组子任务的预检、checkpoint和TensorBoard速度。"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from decoder_v9.experiment import experiment_rows, run_directory


ROOT = Path(__file__).resolve().parents[1]


def latest_scalars(run: Path) -> dict:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        accumulator = EventAccumulator(str(run / "tensorboard"), size_guidance={"scalars": 0})
        accumulator.Reload()
        wanted = {
            "runtime/epoch_seconds": "epoch_seconds",
            "runtime/patches_per_second": "patches_per_second",
            "runtime/eta_hours": "eta_hours",
            "runtime/peak_memory_gb": "peak_memory_gib",
        }
        values = {}
        available = set(accumulator.Tags().get("scalars", []))
        for tag, name in wanted.items():
            events = accumulator.Scalars(tag) if tag in available else []
            if events:
                values[name] = events[-1].value
        return values
    except Exception as error:
        return {"tensorboard_status": f"尚不可读：{type(error).__name__}"}


def main() -> None:
    report = {"remote_directory": str(ROOT), "variants": {}}
    for row in experiment_rows():
        variant = row["variant"]
        run = run_directory(row)
        item = {
            "model_identity": row["model_identity"],
            "run_directory": str(run),
        }
        preflight = ROOT / "04_检查报告" / f"V9最小消融真实ICVL_BF16_micro4验收_{variant}.json"
        item["a100_preflight"] = json.loads(preflight.read_text(encoding="utf-8"))[variant] if preflight.is_file() else "按用户要求未执行"
        checkpoint = run / "last.pt"
        if checkpoint.is_file():
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            history = payload.get("history", [])
            last = history[-1] if history else {}
            latest_validation = next((entry for entry in reversed(history) if "validation_metrics" in entry), {})
            item["checkpoint"] = {
                "epoch": int(payload.get("epoch", 0)),
                "optimizer_step": int(payload.get("optimizer_step", 0)),
                "loss": last.get("loss"),
                "validation": latest_validation.get("validation_metrics"),
                "checkpoint_gib": checkpoint.stat().st_size / 1024**3,
                **latest_scalars(run),
            }
        else:
            item["checkpoint"] = "尚未生成"
        completed = run / "training_completed.json"
        item["training_completed_200_epochs"] = json.loads(completed.read_text(encoding="utf-8")) if completed.is_file() else False
        report["variants"][variant] = item
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
