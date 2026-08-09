"""提交 exp008 前检查数组映射、阶段数、Phi 条件门与无动量合同。"""

from __future__ import annotations

import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "01_代码"))

from decoder_v3.experiment import phi_unet_memory_rows
from decoder_v3.models import build_model, count_parameters


EXPECTED = (
    ("exp008", "maun_x_5stage_phi_unet_memory_no_momentum", 5),
    ("exp008", "maun_x_7stage_phi_unet_memory_no_momentum", 7),
)


def main() -> None:
    rows = phi_unet_memory_rows()
    if len(rows) != 2:
        raise RuntimeError(f"exp008 数组应有2项，实际为{len(rows)}项")
    for index, (row, expected) in enumerate(zip(rows, EXPECTED)):
        model = build_model(row["model"])
        observed = (row["experiment_version"], row["model"], model.stages)
        if observed != expected:
            raise RuntimeError(
                f"数组{index}映射错误：expected={expected}, actual={observed}"
            )
        if hasattr(model, "momentum"):
            raise RuntimeError(f"数组{index}错误注册了 momentum 模块")
        if any(key.startswith("momentum.") for key in model.state_dict()):
            raise RuntimeError(f"数组{index}包含 momentum checkpoint 键")
        if not hasattr(model.denoisers[0], "coarse_parallel_fusion"):
            raise RuntimeError(f"数组{index}缺少 coarse 并行融合层")
        if not any("coarse_parallel_fusion.weight" in key for key in model.state_dict()):
            raise RuntimeError(f"数组{index}的 checkpoint 合同缺少 coarse 并行融合权重")
        gates = [
            parameter
            for name, parameter in model.named_parameters()
            if "condition_gate" in name or name.endswith("output_gate")
        ]
        if not gates or not all(torch.count_nonzero(gate) == 0 for gate in gates):
            raise RuntimeError(f"数组{index}的 Phi 稳定门没有全部零初始化")
        print(
            f"array={index} exp={row['experiment_version']} model={row['model']} "
            f"stages={model.stages} momentum=False parameters={count_parameters(model):,} "
            f"zero_phi_gates={len(gates)}"
        )
    print("REMOTE_PHI_UNET_MEMORY_CHECK=PASS")


if __name__ == "__main__":
    main()
