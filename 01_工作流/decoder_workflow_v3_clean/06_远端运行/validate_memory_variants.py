"""提交 exp006/exp007 数组前的只读结构与映射检查。"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "01_代码"))

from decoder_v3.models import build_model, count_parameters
from remote_memory_variants_train import memory_variant_rows


EXPECTED = (
    ("exp006", "maun_x_5stage_denoiser_feature_memory", 5, True),
    ("exp006", "maun_x_7stage_denoiser_feature_memory", 7, True),
    ("exp007", "maun_x_5stage_denoiser_feature_memory_no_momentum", 5, False),
    ("exp007", "maun_x_7stage_denoiser_feature_memory_no_momentum", 7, False),
)


def main() -> None:
    rows = memory_variant_rows()
    if len(rows) != len(EXPECTED):
        raise RuntimeError(f"数组应有4项，实际为{len(rows)}项")
    for index, (row, expected) in enumerate(zip(rows, EXPECTED)):
        expected_exp, expected_model, expected_stages, expected_momentum = expected
        model = build_model(row["model"])
        observed = (
            row["experiment_version"],
            row["model"],
            model.stages,
            hasattr(model, "momentum"),
        )
        if observed != expected:
            raise RuntimeError(
                f"数组{index}映射错误：expected={expected}, actual={observed}"
            )
        print(
            f"array={index} exp={row['experiment_version']} model={row['model']} "
            f"stages={model.stages} momentum={hasattr(model, 'momentum')} "
            f"parameters={count_parameters(model):,}"
        )
    print("REMOTE_MEMORY_VARIANTS_CHECK=PASS")


if __name__ == "__main__":
    main()
