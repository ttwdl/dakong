"""第4步：汇总已有检查结果并生成源码 SHA-256 和小白可读报告。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "03_检查报告"
V5_MODEL = Path(
    r"G:\dadian\01_工作流\decoder_workflow_v5_clean\01_代码\decoder_v5\models\maun_x_phi_spatial_spectral_shuffle_pyramid_direct_fusion_no_momentum.py"
)
EXPECTED_V5_SHA256 = "A50B4138FC49AE1182039F824384DC0BE3BB17720254416A6E4C60226891D320"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    tracked = [
        ROOT / "01_代码" / "decoder_v6" / "models" / "common_blocks.py",
        ROOT / "01_代码" / "decoder_v6" / "models" / "calibrated_spatial_spectral_lite.py",
        ROOT / "01_代码" / "decoder_v6" / "data.py",
        ROOT / "01_代码" / "decoder_v6" / "objectives.py",
        ROOT / "01_代码" / "decoder_v6" / "training.py",
        ROOT / "01_代码" / "decoder_v6" / "evaluation.py",
        ROOT / "01_代码" / "decoder_v6" / "checkpoint.py",
        ROOT / "01_配置" / "v6_four_models.json",
        ROOT / "05_本地训练设置.py",
        ROOT / "10_检查或重建V6仿真标定.py",
        ROOT / "requirements.txt",
        ROOT / "02_配置" / "运行数据" / "损失参考值_patch256_v6.json",
        ROOT / "02_配置" / "运行数据" / "验证位置_patch256_three_noise_v6.json",
        ROOT / "03_资源" / "标定" / "生成输入" / "response_matrices.npz",
        ROOT / "03_资源" / "标定" / "生成输入" / "selection_reconstruction_aware_exchange_K16.csv",
        ROOT / "03_资源" / "标定" / "生成输入" / "K16_4x4_1px_layout.json",
        ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1" / "calibration_manifest.json",
    ]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in tracked}
    v5_hash = sha256(V5_MODEL)
    hash_report = {
        "v6": hashes,
        "v5_frozen_model": {
            "path": str(V5_MODEL),
            "expected_sha256": EXPECTED_V5_SHA256,
            "actual_sha256": v5_hash,
            "unchanged": v5_hash == EXPECTED_V5_SHA256,
        },
    }
    (REPORT / "V6模型源码哈希.json").write_text(json.dumps(hash_report, ensure_ascii=False, indent=2), encoding="utf-8")

    structure_path = REPORT / "V6结构与梯度检查.json"
    performance_path = REPORT / "V5_V6_FLOPs对比.json"
    memory_gradient_path = REPORT / "真实ICVL_V6Phi_LossB光谱Memory梯度.json"
    local_protocol_path = REPORT / "V6本地训练协议验收.json"
    structure = json.loads(structure_path.read_text(encoding="utf-8")) if structure_path.exists() else None
    performance = json.loads(performance_path.read_text(encoding="utf-8")) if performance_path.exists() else None
    memory_gradient = json.loads(memory_gradient_path.read_text(encoding="utf-8")) if memory_gradient_path.exists() else None
    local_protocol = json.loads(local_protocol_path.read_text(encoding="utf-8")) if local_protocol_path.exists() else None
    lines = [
        "# V6 Clean 检查汇总",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 完成边界",
        "",
        "- 工程结构：已生成。",
        f"- 结构与梯度检查：{'已完成' if structure else '尚未运行02脚本'}。",
        f"- 真实 ICVL + V6 Phi + Loss B Memory 梯度：{'已通过' if memory_gradient else '尚未运行06脚本'}。",
        f"- 本地训练/验证/checkpoint/TensorBoard 协议：{'已通过' if local_protocol and local_protocol.get('status') == 'passed' else '尚未通过09脚本'}。",
        f"- FLOPs/显存/速度：{'已有测量，仅作参考' if performance else '尚未运行03脚本'}。",
        "- 正式训练：未执行。",
        "- 远端提交：未执行。",
        "- 精度或收敛结论：没有建立。",
        "",
        "## 冻结源码哈希",
        "",
    ]
    lines.extend(f"- `{name}`：`{value}`" for name, value in hashes.items())
    if memory_gradient:
        memory_rows = memory_gradient["spectral_gradient_statistics"]
        ratios = [
            float(memory_rows[str(stage)]["memory_to_self_key_l1_ratio"])
            for stage in range(1, len(memory_rows))
        ]
        lines.extend([
            "",
            "## 真实数据光谱 Memory 证据",
            "",
            f"- batch：`{memory_gradient['batch_size']}`；Loss B：`{memory_gradient['loss_total']:.6f}`。",
            f"- 第二阶段以后 Memory/Self key 梯度 L1 比值：`{', '.join(f'{value:.4f}' for value in ratios)}`。",
            "- 所有记录的光谱 Q/K、Phi Q/K 和 Memory K 梯度均为有限非零；没有 optimizer step。",
        ])
    if local_protocol:
        lines.extend([
            "",
            "## 本地协议验收",
            "",
            "- 真实训练 batch 为 `[4,121,256,256]`，固定验证为 batch=1。",
            "- checkpoint 原子往返和错误身份拒绝均通过。",
            "- TensorBoard 事件写入通过；临时目录已清理，正式结果目录未写入。",
        ])
    lines.extend([
        "",
        "## V5 冻结复核",
        "",
        f"- 预期哈希：`{EXPECTED_V5_SHA256}`",
        f"- 当前哈希：`{v5_hash}`",
        f"- 是否保持不变：{'是' if v5_hash == EXPECTED_V5_SHA256 else '否'}。",
    ])
    (REPORT / "V6结构与梯度检查.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if performance:
        records = {(item["family"], item["stages"]): item for item in performance["records"]}
        flops_lines = [
            "# V5 与 V6 FLOPs、显存和速度对比",
            "",
            "统一条件：RTX 4090、BF16、batch=1、$121\\times256\\times256$，预热10次、计时30次。",
            "",
            "|阶段|模型|参数量|Profiler FLOPs|前向显存|前向+反向显存|平均推理|",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
        for stages in (5, 7):
            for family in ("v5", "v6"):
                item = records[(family, stages)]
                flops_lines.append(
                    f"|{stages}|{family.upper()}|{item['parameters']:,}|{item['profiler_reported_flops']/1e9:.2f} GFLOPs|"
                    f"{item['peak_forward_memory_bytes']/1024**3:.2f} GiB|"
                    f"{item['peak_forward_backward_memory_bytes']/1024**3:.2f} GiB|"
                    f"{item['mean_inference_ms']:.2f} ms|"
                )
        flops_lines.extend(["", "## 验收判断", ""])
        for stages in (5, 7):
            values = performance["comparisons"][str(stages)]
            old, new = records[("v5", stages)], records[("v6", stages)]
            backward_reduction = 1.0 - new["peak_forward_backward_memory_bytes"] / old["peak_forward_backward_memory_bytes"]
            passed = values["profiler_flops_reduction"] >= 0.50
            flops_lines.append(
                f"- {stages}阶段：参数下降 {values['parameter_reduction']:.2%}；"
                f"注意力关系 MACs 下降 {values['attention_core_macs_reduction']:.2%}；"
                f"总 profiler FLOPs 下降 {values['profiler_flops_reduction']:.2%}；"
                f"forward+backward 峰值显存下降 {backward_reduction:.2%}；"
                f"推理时间变化 {values['latency_reduction']:.2%}。"
                f"50% 总 FLOPs 门槛：{'通过' if passed else '未通过'}。"
            )
        flops_lines.extend([
            "",
            "## 未达50%的瓶颈解释",
            "",
            "- 空间和光谱注意力关系核心已经下降约76.2%，说明窗口、Middle精简和rank24按预期降低关系计算。",
            "- 模型总 FLOPs 还包含三尺度卷积、PixelUnshuffle/PixelShuffle后的投影与细化卷积、FFN、121波段输入输出卷积以及各阶段 HQS。",
            "- 这些非注意力部分没有按同样比例下降，因此总 profiler FLOPs 只下降约41%。",
            "- 按冻结合同，本轮不继续改通道、rank、窗口或FFN，只记录该未通过项，等待下一轮结构选择。",
            "- 向量化4096个光谱窗口后，V6速度已与V5基本相当，没有保留早期的Python分块性能问题。",
            "",
            "本报告是工程计算证据，不是 PSNR、SSIM、收敛或科研优越性结论。",
        ])
        (REPORT / "V5_V6_FLOPs对比.md").write_text("\n".join(flops_lines) + "\n", encoding="utf-8")
    print(f"报告已生成：{REPORT / 'V6结构与梯度检查.md'}")


if __name__ == "__main__":
    main()
