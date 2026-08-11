"""只读验收 V6 的训练、验证、checkpoint 和 TensorBoard 协议。

本脚本不会创建优化器、不会反向传播、不会更新模型，也不会写入 ``05_结果``。
它只读取一个真实训练 batch 和一个固定验证案例，并在系统临时目录中测试
checkpoint 身份保护与 TensorBoard 事件写入。
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v6.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from decoder_v6.evaluation import evaluate_bank  # noqa: E402
from decoder_v6.experiment import (  # noqa: E402
    calibration_release,
    direct_fusion_remote_rows,
    load_runtime_config,
    make_loaders,
)
from decoder_v6.models.common_blocks import (  # noqa: E402
    ReconstructionOutput,
    physical_initial,
)
from decoder_v6.training import close_writer, create_writer  # noqa: E402


class PhysicalInitialProbe(torch.nn.Module):
    """仅用于跑通验证指标入口，不代表 V6 网络或训练结果。"""

    def __init__(self) -> None:
        super().__init__()
        self.device_anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, measurement, calibrated_response, metadata):
        cube = physical_initial(measurement, calibrated_response, metadata)
        return ReconstructionOutput(cube=cube, stage_outputs=[cube])


def main() -> None:
    rows = direct_fusion_remote_rows()
    if [row["model"] for row in rows] != [
        "v6_5stage_clean",
        "v6_7stage_clean",
        "v6_5stage_mixed",
        "v6_7stage_mixed",
    ]:
        raise RuntimeError("四实验顺序或身份错误")
    if any(row["micro_batch_size"] != 4 or row["effective_batch_size"] != 4 for row in rows):
        raise RuntimeError("V6 必须固定 micro/effective batch=4")

    experiment = rows[0]
    release = calibration_release(experiment["calibration_release"])
    _, references = load_runtime_config(experiment)
    loaders = make_loaders(experiment)
    train_batch = next(iter(loaders["train"]))
    validation_batch = next(iter(loaders["validation_accurate"]))

    if tuple(train_batch["target"].shape) != (4, 121, 256, 256):
        raise RuntimeError(f"真实训练 batch 尺寸错误：{tuple(train_batch['target'].shape)}")
    if tuple(validation_batch["target"].shape) != (1, 121, 256, 256):
        raise RuntimeError("固定验证必须 batch=1")
    if not torch.equal(
        train_batch["calibrated_response"][0],
        train_batch["calibrated_response"][1],
    ):
        raise RuntimeError("单块固定 Phi 在同一 batch 内不一致")

    # 只用一个真实 clean 案例跑通指标协议；不会读独立测试集。
    probe = PhysicalInitialProbe().eval()
    validation_j, validation_report = evaluate_bank(
        probe,
        [validation_batch],
        [validation_batch],
        subset_only=True,
        selection_split="protocol_probe_one_real_case",
    )

    with tempfile.TemporaryDirectory(prefix="v6_protocol_check_") as temporary:
        temporary_path = Path(temporary)
        checkpoint_path = temporary_path / "last.pt"
        run_version = "v6_protocol_roundtrip_only"
        save_checkpoint(
            checkpoint_path,
            {"model": {"probe": torch.tensor([1.0])}, "epoch": 0},
            run_version,
        )
        loaded = load_checkpoint(checkpoint_path, run_version)
        if float(loaded["model"]["probe"][0]) != 1.0:
            raise RuntimeError("checkpoint 往返内容错误")
        wrong_identity_rejected = False
        try:
            load_checkpoint(checkpoint_path, "wrong_experiment_identity")
        except RuntimeError:
            wrong_identity_rejected = True
        if not wrong_identity_rejected:
            raise RuntimeError("checkpoint 未拒绝错误实验身份")

        writer = create_writer(temporary_path, panel_title="V6 protocol check")
        writer.add_scalar("protocol/value", 1.0, 0)
        close_writer(writer)
        event_files = list((temporary_path / "tensorboard").glob("events.out.tfevents.*"))
        if not event_files:
            raise RuntimeError("TensorBoard 未生成事件文件")

    payload = {
        "status": "passed",
        "training_started": False,
        "optimizer_created": False,
        "independent_test_read": False,
        "micro_batch_size": 4,
        "effective_batch_size": 4,
        "real_training_batch_shape": list(train_batch["target"].shape),
        "fixed_validation_batch_shape": list(validation_batch["target"].shape),
        "calibration_shape": list(release.response.shape),
        "loss_b_reference_count": len(references.values),
        "one_case_validation_protocol_j": float(validation_j),
        "one_case_validation_protocol_j_note": "physical_initial_vs_itself_protocol_probe_not_model_score",
        "one_case_validation_noise_keys": sorted(validation_report["per_noise"]),
        "checkpoint_roundtrip": True,
        "wrong_checkpoint_identity_rejected": True,
        "tensorboard_event_write": True,
        "result_directory_written": False,
    }
    output = ROOT / "03_检查报告" / "V6本地训练协议验收.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\n协议验收完成，没有启动训练：{output}")


if __name__ == "__main__":
    main()
