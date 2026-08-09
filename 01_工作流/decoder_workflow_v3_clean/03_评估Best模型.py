"""第 03 步：一次性评估当前模型的三个种子 best.pt。

训练完成后运行一次；已有 test_summary.json 时只读复用，不重复测试。
"""

from __future__ import annotations

import sys
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from script_environment import ensure_cuda_torch_python

ensure_cuda_torch_python(__file__)

import numpy as np
import torch


def main() -> None:
    print("[1/4] 读取实验设置")
    from decoder_v3.experiment import load_user_settings

    settings = load_user_settings()
    experiment_root = (
        Path(settings.RESULT_ROOT).resolve() / settings.PROJECT_VERSION
        / settings.EXPERIMENT_VERSION / settings.SELECTED_MODEL
    )
    checkpoints = {
        int(seed): experiment_root / f"seed{int(seed)}" / "best.pt"
        for seed in settings.ALL_SEEDS
    }
    missing = [str(path) for path in checkpoints.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("三个种子尚未全部完成，缺少 best.pt：\n" + "\n".join(missing))
    print("[2/4] 检查 CUDA GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("正式评估需要 CUDA GPU；尚未写入任何评估结果。")
    print("[3/4] 加载三个种子权重和固定300案例测试集")
    from decoder_v3.evaluation import evaluate_test_checkpoint

    print("[4/4] 计算测试指标和三种子汇总")
    rows = []
    for seed, checkpoint in checkpoints.items():
        output = evaluate_test_checkpoint(settings.SELECTED_MODEL, checkpoint, seed)
        rows.append(json.loads(output.read_text(encoding="utf-8")))
    metric_names = ("J", "rmse", "psnr", "ssim", "sam", "rmse_dark", "period_abs")
    values = {
        name: np.asarray([
            row["test"]["J"] if name == "J" else row["test"]["values"][name]
            for row in rows
        ], dtype=np.float64)
        for name in metric_names
    }
    historical = {"J": 0.118930, "rmse": 0.012486, "sam": 2.9187}
    means = {name: float(array.mean()) for name, array in values.items()}
    summary = {
        "model": settings.SELECTED_MODEL,
        "seeds": [int(seed) for seed in settings.ALL_SEEDS],
        "seed_count": len(rows),
        "test_mean": means,
        "test_sample_std": {name: float(array.std(ddof=1)) for name, array in values.items()},
        "historical_maun_test_reference": historical,
        "relative_improvement_percent": {
            name: float((historical[name] - means[name]) / historical[name] * 100.0)
            for name in historical
        },
        "note": "历史 MAUN 只作为旧远端测试参考；本文件未用测试指标继续训练或选结构。",
        "source_files": [str(experiment_root / f"seed{seed}" / "test_summary.json") for seed in settings.ALL_SEEDS],
    }
    combined = experiment_root.parent / "测试结果汇总.json"
    combined.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"三种子测试汇总完成：{combined}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n评估没有开始或已经安全停止：{error}")
        raise SystemExit(1)
