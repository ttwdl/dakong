"""只读检查 V9 的 Phi 尺度和关系路径可见性。

本脚本只读取 V9 标定 release，并在内存中构造一个 scratch 模型。
它不读取 checkpoint、不创建优化器、不启动训练，也不修改模型参数。
输出写入 04_检查报告，便于判断是否需要未来建立形状+强度双路 Phi 版本。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
try:
    import torch
except ModuleNotFoundError as error:  # pragma: no cover - 依赖缺失时给出中文入口提示
    if error.name == "torch":
        raise SystemExit(
            "当前 Python 没有安装 PyTorch，未执行诊断。请在 V9 原有训练环境中运行本脚本；"
            "脚本不会自行安装依赖，也不会生成伪造报告。"
        ) from error
    raise


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "01_代码"))

from decoder_v9 import build_model  # noqa: E402
from decoder_v9.calibration import load_calibration_release  # noqa: E402
from decoder_v9.contracts import RELATION_PHI_REFERENCE  # noqa: E402


REPORT_DIR = ROOT / "04_检查报告"
JSON_PATH = REPORT_DIR / "V9_Phi尺度诊断.json"
MARKDOWN_PATH = REPORT_DIR / "V9_Phi尺度诊断.md"


def rms(value: torch.Tensor) -> float:
    return float(value.float().square().mean().sqrt().item())


def finite(value: torch.Tensor) -> bool:
    return bool(torch.isfinite(value).all().item())


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(values.min()),
        "p01": float(np.percentile(values, 1)),
        "median": float(np.median(values)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "coefficient_of_variation": float(values.std() / max(values.mean(), 1e-12)),
    }


def capture_input(store: list[torch.Tensor]):
    def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        store.append(inputs[0].detach().float().cpu())

    return hook


def relative_difference(first: torch.Tensor, second: torch.Tensor) -> float:
    denominator = first.float().square().mean().sqrt().item()
    return float((first.float() - second.float()).abs().mean().item() / max(denominator, 1e-12))


def run_attention_visibility(model: torch.nn.Module, conditions: tuple[torch.Tensor, ...]) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(20260729)
    # StrictCarrierPyramid 和 StrictSpatialSpectralStage 都固定使用
    # Fine -> Middle -> Coarse 顺序；这里不能按显示习惯改成 Coarse 开始，
    # 否则会把 [B,24,256,256] 的 Fine 条件传给 Coarse attention。
    scale_specs = (
        ("fine", "fine", 24, 256, 256),
        ("middle", "middle", 48, 128, 128),
        ("coarse", "coarse", 96, 64, 64),
    )
    rows: dict[str, dict] = {}

    for stage_index, stage in enumerate(model.stage_modules):
        for condition_index, (name, block_name, channels, height, width) in enumerate(scale_specs):
            block = getattr(stage, block_name)
            feature = torch.randn(
                (1, channels, height, width), generator=generator, dtype=torch.float32
            )
            memory = (
                torch.randn(
                    (1, channels, height, width), generator=generator, dtype=torch.float32
                )
                if stage.use_memory
                else None
            )
            current = block.norm_current(feature)
            normalized_memory = block.norm_memory(memory) if memory is not None else None
            condition = conditions[condition_index]

            query_inputs: list[torch.Tensor] = []
            self_key_inputs: list[torch.Tensor] = []
            memory_key_inputs: list[torch.Tensor] = []
            handles = [
                block.attention.query.register_forward_pre_hook(capture_input(query_inputs)),
                block.attention.self_key.register_forward_pre_hook(capture_input(self_key_inputs)),
            ]
            if block.attention.memory_key is not None:
                handles.append(
                    block.attention.memory_key.register_forward_pre_hook(
                        capture_input(memory_key_inputs)
                    )
                )
            with torch.no_grad():
                normal_output = block.attention(current, normalized_memory, condition)
                zero_output = block.attention(current, normalized_memory, torch.zeros_like(condition))
            for handle in handles:
                handle.remove()

            row = {
                "normal_feature_rms": rms(current),
                "phi_condition_rms": rms(condition),
                "attention_output_rms": rms(normal_output),
                "phi_zero_output_relative_difference": relative_difference(
                    normal_output, zero_output
                ),
                "query_input_relative_difference": relative_difference(
                    query_inputs[0], query_inputs[1]
                ),
                "self_key_input_relative_difference": relative_difference(
                    self_key_inputs[0], self_key_inputs[1]
                ),
                "finite": all(
                    finite(value)
                    for value in (normal_output, zero_output, query_inputs[0], self_key_inputs[0])
                ),
            }
            if memory_key_inputs:
                row["memory_key_input_relative_difference"] = relative_difference(
                    memory_key_inputs[0], memory_key_inputs[1]
                )
            rows[f"stage_{stage_index + 1}/{name}"] = row
    return rows


def run_phi_gradient_check(model: torch.nn.Module, response: np.ndarray) -> dict:
    model.zero_grad(set_to_none=True)
    relation = torch.from_numpy(response[None].copy()).float()
    relation = (relation / RELATION_PHI_REFERENCE).requires_grad_(True)
    conditions = model.condition_encoder(relation)
    stage = model.stage_modules[0]
    feature = torch.zeros((1, 96, 64, 64), dtype=torch.float32)
    output = stage.coarse.attention(
        stage.coarse.norm_current(feature),
        None,
        conditions[2],
    )
    output.square().mean().backward()
    parameter_gradients = [
        parameter.grad.detach().float().abs().mean()
        for parameter in model.condition_encoder.parameters()
        if parameter.grad is not None
    ]
    return {
        "relation_phi_gradient_rms": rms(relation.grad),
        "condition_encoder_parameter_gradient_mean": float(
            torch.stack(parameter_gradients).mean().item()
        )
        if parameter_gradients
        else 0.0,
        "finite": relation.grad is not None and finite(relation.grad),
    }


def main() -> None:
    settings_path = ROOT / "00_实验设置.py"
    namespace: dict = {}
    exec(compile(settings_path.read_text(encoding="utf-8"), str(settings_path), "exec"), namespace)
    calibration_path = Path(namespace["CALIBRATION_RELEASE"])
    release = load_calibration_release(calibration_path)
    response = np.asarray(release.response, dtype=np.float32)
    valid = np.asarray(release.valid_pixel_mask, dtype=bool)
    relation = response / RELATION_PHI_REFERENCE
    pixel_rms = np.sqrt(np.mean(relation.astype(np.float64) ** 2, axis=0))
    valid_values = pixel_rms[valid]

    model = build_model(seed=int(namespace["SEED"])).cpu().eval()
    relation_tensor = torch.from_numpy(relation[None]).float()
    with torch.no_grad():
        raw_carriers = model.condition_encoder.carriers(relation_tensor)
        conditions = model.condition_encoder(relation_tensor)

    carrier_rows = {}
    for name, raw_value, condition in zip(
        ("fine", "middle", "coarse"), raw_carriers, conditions
    ):
        carrier_rows[name] = {
            "raw_shape": list(raw_value.shape),
            "condition_shape": list(condition.shape),
            "raw_rms": rms(raw_value),
            "condition_rms": rms(condition),
            "finite": finite(raw_value) and finite(condition),
        }

    visibility = run_attention_visibility(model, conditions)
    gradient = run_phi_gradient_check(model, response)
    payload = {
        "project_version": namespace["PROJECT_VERSION"],
        "experiment_version": namespace["EXPERIMENT_VERSION"],
        "model_identity": namespace["MODEL_IDENTITY"],
        "calibration_release": str(calibration_path),
        "relation_phi_reference": RELATION_PHI_REFERENCE,
        "valid_pixel_count": int(valid.sum()),
        "bad_pixel_count": int((~valid).sum()),
        "zero_response_pixel_count": int(np.count_nonzero(pixel_rms == 0.0)),
        "valid_pixel_rms": percentile_summary(valid_values),
        "carrier_scales": carrier_rows,
        "attention_phi_zero_visibility": visibility,
        "gradient_check": gradient,
        "interpretation_boundary": (
            "Phi置零反事实和梯度只能证明关系路径中的数值影响，不能单独证明训练收益或科研结论。"
        ),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# V9 Phi 尺度诊断",
        "",
        "本报告由 `06_只读Phi尺度诊断.py` 生成。脚本只读取标定 release，在内存中构造 scratch 模型，不读取 checkpoint、不创建优化器、不启动训练。",
        "",
        f"- 标定 release：`{calibration_path}`",
        f"- 固定关系参考 RMS：`{RELATION_PHI_REFERENCE}`",
        f"- 有效像素：`{valid.sum()}`，坏像素：`{(~valid).sum()}`",
        f"- 零响应像素：`{np.count_nonzero(pixel_rms == 0.0)}`",
        "",
        "## 逐像素关系响应 RMS",
        "",
        "```json",
        json.dumps(payload["valid_pixel_rms"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 三尺度 Phi carrier",
        "",
    ]
    for name, row in carrier_rows.items():
        lines.append(
            f"- `{name}`：raw shape `{row['raw_shape']}`，condition shape `{row['condition_shape']}`，"
            f"raw RMS `{row['raw_rms']:.6g}`，GELU 后 RMS `{row['condition_rms']:.6g}`。"
        )
    lines.extend(["", "## Phi 置零反事实", ""])
    for name, row in visibility.items():
        lines.append(
            f"- `{name}`：Q/K 输入差异 "
            f"`{row['query_input_relative_difference']:.6g}` / "
            f"`{row['self_key_input_relative_difference']:.6g}`，"
            f"Attention 输出差异 `{row['phi_zero_output_relative_difference']:.6g}`。"
        )
    lines.extend(
        [
            "",
            "## 边界",
            "",
            "Phi 置零只替换关系路径；物理 raw Phi 没有置零。差异和梯度证明 Phi 在当前计算图中有数值作用，但不能替代训练收益、收敛或论文结论。",
            "",
        ]
    )
    MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"已写入：{JSON_PATH}")
    print(f"已写入：{MARKDOWN_PATH}")


if __name__ == "__main__":
    main()
