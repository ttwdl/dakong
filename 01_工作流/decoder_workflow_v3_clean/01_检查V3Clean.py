"""第 01 步：V3 Clean 的只读完整性检查。

使用方法：
1. 直接打开本文件，从上到下阅读中文注释。
2. 点击编辑器的“运行”按钮；如果当前 Python 没有 torch，脚本会尝试使用本机已有的 Miniconda Python。

本脚本不会训练模型、保存 checkpoint、修改标定 release 或改写冻结清单。
它只能证明文件合同、模型结构、前向和反向传播仍然正常，不能证明模型收敛或效果优秀。
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path


def ensure_torch_python() -> None:
    """编辑器选错 Python 时，自动换到本机已有的 PyTorch 环境。"""

    if importlib.util.find_spec("torch") is not None:
        return

    fallback_python = Path(r"C:\ProgramData\miniconda3\python.exe")
    if fallback_python.exists() and Path(sys.executable).resolve() != fallback_python.resolve():
        print("当前 Python 没有 torch，正在自动改用 Miniconda Python。", flush=True)
        result = subprocess.run([str(fallback_python), str(Path(__file__).resolve())], check=False)
        raise SystemExit(result.returncode)

    raise SystemExit(
        "没有找到 torch。请在编辑器中把 Python 解释器选择为："
        r"C:\ProgramData\miniconda3\python.exe"
    )


ensure_torch_python()

import torch


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PROJECT_ROOT / "01_代码"
sys.path.insert(0, str(CODE_ROOT))

from decoder_v3.calibration import load_calibration_release  # noqa: E402
from decoder_v3.experiment import load_user_settings  # noqa: E402
from decoder_v3.models import MODEL_BUILDERS, build_model, count_parameters  # noqa: E402
from decoder_v3.protocol import (  # noqa: E402
    ProtocolConfig,
    SystemMetadata,
    forward_operator,
    make_filter_index_map,
)


FREEZE_MANIFEST = PROJECT_ROOT / "02_配置" / "模型与讲解冻结清单_逐代码教材深入版_20260805.json"
MODEL_REFERENCE = PROJECT_ROOT / "02_配置" / "model_reference.json"
NUMERICAL_BASELINE = PROJECT_ROOT / "02_配置" / "重构前模型数值基线_20260804.json"


def sha256_file(path: Path) -> str:
    """分块计算文件 SHA-256。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_schema_sha256(model: torch.nn.Module) -> str:
    """只哈希参数名称和形状，不读取训练权重数值。"""
    rows = [(name, list(value.shape)) for name, value in model.state_dict().items()]
    encoded = json.dumps(rows, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """连同 dtype 和 shape 一起计算张量哈希。"""
    array = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def png_size(path: Path) -> tuple[int, int]:
    """只读取 PNG 文件头获得宽高，避免额外安装图像库。"""
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"不是有效 PNG 文件：{path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def require(condition: bool, message: str) -> None:
    """条件不成立时打印具体期望和实际情况。"""
    if not condition:
        raise RuntimeError(message)


def check_frozen_files(freeze: dict) -> None:
    """检查模型源码、历史证据和当前逐参数深入教材版。"""
    print("[2/5] 检查模型源码、历史冻结证据和逐参数深入教材版")

    # 模型源码合同仍来自“小白源码版”清单。审校文档升级不能改变这些哈希。
    for relative_name, expected_hash in freeze["model_source_sha256"].items():
        path = PROJECT_ROOT / relative_name
        require(path.is_file(), f"缺少冻结模型源码：{path}")
        observed_hash = sha256_file(path)
        require(observed_hash == expected_hash, f"模型源码已变化：{relative_name}\n期望：{expected_hash}\n实际：{observed_hash}")

    # 两份前代清单必须保持字节级不变；它们是重构前和小白源码版的历史证据。
    for predecessor in freeze["predecessor_manifests"]:
        path = PROJECT_ROOT / predecessor["path"]
        require(path.is_file(), f"缺少前代冻结清单：{path}")
        require(sha256_file(path) == predecessor["sha256"], f"前代冻结清单已变化：{path}")

    # 旧文档和旧图继续按旧哈希验证，但不再作为 README 的当前技术入口。
    legacy_document = freeze["legacy_document"]
    legacy_document_path = PROJECT_ROOT / legacy_document["path"]
    require(legacy_document_path.is_file(), f"缺少旧冻结模型文档：{legacy_document_path}")
    require(
        sha256_file(legacy_document_path) == legacy_document["sha256"],
        f"旧冻结模型文档已变化：{legacy_document_path}",
    )

    for item in freeze["legacy_figures"]:
        path = PROJECT_ROOT / item["path"]
        require(path.is_file(), f"缺少旧冻结模型图：{path}")
        require(sha256_file(path) == item["sha256"], f"旧冻结模型图哈希已变化：{path}")
        require(list(png_size(path)) == item["size"], f"旧冻结模型图尺寸已变化：{path}")

    # 当前技术入口是逐代码文档，以及与源码对应的 PNG 和可编辑 drawio。
    audited_document = freeze["audited_document"]
    audited_document_path = PROJECT_ROOT / audited_document["path"]
    require(audited_document_path.is_file(), f"缺少逐代码审校文档：{audited_document_path}")
    require(
        sha256_file(audited_document_path) == audited_document["sha256"],
        f"逐代码审校文档已变化：{audited_document_path}",
    )

    require(len(freeze["audited_figures"]) == 12, "逐代码审校图数量必须是 12")
    for item in freeze["audited_figures"]:
        png_path = PROJECT_ROOT / item["png_path"]
        drawio_path = PROJECT_ROOT / item["drawio_path"]
        require(png_path.is_file(), f"缺少逐代码审校 PNG：{png_path}")
        require(drawio_path.is_file(), f"缺少可编辑 drawio：{drawio_path}")
        require(sha256_file(png_path) == item["png_sha256"], f"审校 PNG 哈希已变化：{png_path}")
        require(list(png_size(png_path)) == item["png_size"], f"审校 PNG 尺寸已变化：{png_path}")
        require(sha256_file(drawio_path) == item["drawio_sha256"], f"drawio 源文件哈希已变化：{drawio_path}")

    # 当前默认教学入口拆成 13 份 Markdown：1 份公共基础和 12 份模型教材。
    require(len(freeze["textbook_documents"]) == 13, "逐代码教材文档数量必须是 13")
    for item in freeze["textbook_documents"]:
        path = PROJECT_ROOT / item["path"]
        require(path.is_file(), f"缺少逐代码教材文档：{path}")
        require(sha256_file(path) == item["sha256"], f"逐代码教材文档哈希已变化：{path}")

    textbook_entry = PROJECT_ROOT / freeze["textbook_entry"]
    require(textbook_entry.is_file(), f"缺少逐代码教材默认入口：{textbook_entry}")

    # 每个模型必须同时具有整体流程、核心模块和张量尺寸三组 PNG/drawio。
    require(len(freeze["textbook_figures"]) == 36, "逐代码教材图数量必须是 36 组")
    layers_by_model: dict[str, set[int]] = {}
    for item in freeze["textbook_figures"]:
        png_path = PROJECT_ROOT / item["png_path"]
        drawio_path = PROJECT_ROOT / item["drawio_path"]
        require(png_path.is_file(), f"缺少逐代码教材 PNG：{png_path}")
        require(drawio_path.is_file(), f"缺少逐代码教材 drawio：{drawio_path}")
        require(sha256_file(png_path) == item["png_sha256"], f"教材 PNG 哈希已变化：{png_path}")
        require(list(png_size(png_path)) == item["png_size"], f"教材 PNG 尺寸已变化：{png_path}")
        require(sha256_file(drawio_path) == item["drawio_sha256"], f"教材 drawio 哈希已变化：{drawio_path}")
        layers_by_model.setdefault(item["model"], set()).add(int(item["layer"]))

    require(set(layers_by_model) == set(freeze["model_order"]), "教材图没有覆盖全部 12 个模型")
    for model_name, layers in layers_by_model.items():
        require(layers == {1, 2, 3}, f"{model_name} 的教材图层不完整，实际为：{sorted(layers)}")

    # 2026-08-05 深入版增加符号词典、12 份深入教材和每模型第 4 张参数流图。
    require(len(freeze["deep_documents"]) == 14, "逐代码教材深入版必须有 14 份 Markdown")
    deep_model_documents: dict[str, Path] = {}
    for item in freeze["deep_documents"]:
        path = PROJECT_ROOT / item["path"]
        require(path.is_file(), f"缺少深入版教材：{path}")
        require(sha256_file(path) == item["sha256"], f"深入版教材哈希已变化：{path}")
        observed_lines = int(item["lines"])
        if path.name[:2] in {f"{index:02d}" for index in range(1, 13)}:
            require(450 <= observed_lines <= 700, f"模型深入教材应约 450-700 行：{path}，实际 {observed_lines}")
            deep_model_documents[path.name[:2]] = path

    require(len(freeze["deep_figures"]) == 48, "逐代码教材深入版必须有 48 组 PNG/drawio")
    deep_layers: dict[str, set[int]] = {}
    for item in freeze["deep_figures"]:
        png_path = PROJECT_ROOT / item["png_path"]
        drawio_path = PROJECT_ROOT / item["drawio_path"]
        require(png_path.is_file(), f"缺少深入版 PNG：{png_path}")
        require(drawio_path.is_file(), f"缺少深入版 drawio：{drawio_path}")
        require(sha256_file(png_path) == item["png_sha256"], f"深入版 PNG 哈希已变化：{png_path}")
        require(list(png_size(png_path)) == item["png_size"], f"深入版 PNG 尺寸已变化：{png_path}")
        require(sha256_file(drawio_path) == item["drawio_sha256"], f"深入版 drawio 哈希已变化：{drawio_path}")
        deep_layers.setdefault(item["model"], set()).add(int(item["layer"]))

    require(set(deep_layers) == set(freeze["model_order"]), "深入版图片没有覆盖全部 12 个模型")
    for model_name, layers in deep_layers.items():
        require(layers == {1, 2, 3, 4}, f"{model_name} 的深入版图层不完整：{sorted(layers)}")

    for index, model_name in enumerate(freeze["model_order"], start=1):
        document = deep_model_documents[f"{index:02d}"]
        text = document.read_text(encoding="utf-8-sig")
        for symbol in freeze["required_symbols"][model_name]:
            require(symbol in text, f"{model_name} 深入教材缺少必讲符号：{symbol}")
        for required_heading in ("身份证", "人工数值例子", "state_dict", "训练损失", "参数与条件流"):
            require(required_heading in text, f"{model_name} 深入教材缺少章节关键词：{required_heading}")
        for anchor in freeze["source_anchors"][model_name]:
            file_name, stable_name = anchor.split("::", maxsplit=1)
            candidates = [CODE_ROOT / "decoder_v3" / "models" / file_name, CODE_ROOT / "decoder_v3" / file_name]
            source_path = next((candidate for candidate in candidates if candidate.is_file()), None)
            require(source_path is not None, f"源码依据文件不存在：{anchor}")
            source_text = source_path.read_text(encoding="utf-8")
            class_name, _, method_name = stable_name.partition(".")
            require(f"class {class_name}" in source_text or f"def {class_name}" in source_text, f"源码依据类或函数不存在：{anchor}")
            if method_name:
                require(f"def {method_name}(" in source_text, f"源码依据方法不存在：{anchor}")


def check_models(
    freeze: dict,
    measurement: torch.Tensor,
    response: torch.Tensor,
    metadata: SystemMetadata,
) -> None:
    """逐个检查 12 个模型的结构、前向、损失和反向梯度。"""
    print("[4/5] 检查 12 个模型的参数量和状态结构")
    reference = json.loads(MODEL_REFERENCE.read_text(encoding="utf-8"))
    numerical = json.loads(NUMERICAL_BASELINE.read_text(encoding="utf-8"))["models"]
    require(list(MODEL_BUILDERS) == freeze["model_order"], "模型注册顺序与冻结清单不一致")

    print("[5/5] 使用固定响应块逐个执行前向和反向")
    for index, name in enumerate(MODEL_BUILDERS, start=1):
        torch.manual_seed(20260804)
        model = build_model(name).cpu().train()
        expected = reference[name]
        frozen = freeze["models"][name]
        parameters = count_parameters(model)
        state_items = len(model.state_dict())
        schema_hash = state_schema_sha256(model)
        require(parameters == expected["parameters"] == frozen["parameters"], f"{name} 参数量不一致：{parameters}")
        require(state_items == expected["state_items"] == frozen["state_items"], f"{name} 状态项数不一致：{state_items}")
        require(
            schema_hash == expected["state_schema_sha256"] == frozen["state_schema_sha256"],
            f"{name} 状态结构哈希不一致：{schema_hash}",
        )

        local_measurement = measurement.detach().clone().requires_grad_(True)
        output = model(local_measurement, response, metadata).cube
        require(output.shape == (1, 121, 16, 16), f"{name} 输出应为 [1,121,16,16]，实际为 {list(output.shape)}")
        require(bool(torch.isfinite(output).all()), f"{name} 前向输出含 NaN 或 Inf")
        loss = output.square().mean()
        require(bool(torch.isfinite(loss)), f"{name} 测试损失不是有限数值")
        loss.backward()
        named_gradients = [
            (parameter_name, tensor_sha256(parameter.grad))
            for parameter_name, parameter in model.named_parameters()
            if parameter.grad is not None
        ]
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        require(gradients, f"{name} 没有产生任何梯度")
        require(all(bool(torch.isfinite(gradient).all()) for gradient in gradients), f"{name} 梯度含 NaN 或 Inf")
        baseline = numerical[name]
        require(tensor_sha256(output) == baseline["output_sha256"], f"{name} 前向输出与重构前不一致")
        require(float(loss.detach()) == baseline["loss_float64"], f"{name} 损失与重构前不一致")
        require(tensor_sha256(local_measurement.grad) == baseline["measurement_gradient_sha256"], f"{name} 测量梯度与重构前不一致")
        gradient_summary = hashlib.sha256(json.dumps(named_gradients, separators=(",", ":")).encode()).hexdigest()
        require(gradient_summary == baseline["parameter_gradients_sha256"], f"{name} 参数梯度与重构前不一致")
        print(f"  {index:02d}/12 {name}：通过，参数 {parameters:,}，有梯度张量 {len(gradients)}")
        del model, output, loss, gradients, named_gradients, local_measurement
        gc.collect()


def main() -> None:
    print("[1/5] 读取冻结清单和实验配置")
    require(FREEZE_MANIFEST.is_file(), f"缺少冻结清单：{FREEZE_MANIFEST}")
    freeze = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    experiment = load_user_settings().experiment_dict()
    require((experiment["chip_height"], experiment["chip_width"]) == (512, 512), "芯片尺寸必须是 512x512")

    check_frozen_files(freeze)

    print("[3/5] 加载固定标定 release，并用真实响应块生成 measurement")
    release_path = Path(experiment["calibration_release"]).resolve()
    require(
        release_path.is_dir(),
        "缺少完整的本地标定 release："
        f"{release_path}\n"
        "如果这是刚从 Git 克隆的目录，请先打开 calibration_workflow/标定设置.py，"
        "设置新的 release 名称，再依次运行 生成模拟标定Release.py 和 检查标定Release.py；"
        "不要手动创建只有 manifest 的半成品目录。",
    )
    release = load_calibration_release(release_path)
    require(release.release_hash == freeze["calibration_manifest_sha256"], "标定 release hash 与冻结清单不一致")

    # 使用 release 左上角的 16x16 真实响应块，避免用纯随机响应掩盖接口错误。
    response = torch.from_numpy(release.response[:, :16, :16].copy()).unsqueeze(0)
    uncertainty = torch.from_numpy(release.uncertainty[:, :16, :16].copy()).unsqueeze(0)
    torch.manual_seed(424242)
    target = torch.rand(1, 121, 16, 16)
    origin = torch.tensor([[0, 0]], dtype=torch.long)
    metadata = SystemMetadata.from_config(
        ProtocolConfig(),
        "frozen_calibration_release",
        uncertainty_map=uncertainty,
        uncertainty_source="calibration_release",
        filter_index_map=make_filter_index_map(1, 16, 16, origin),
        phase_origin_rc=origin,
        release_hash=release.release_hash,
    )
    measurement = forward_operator(target, response, metadata)
    require(measurement.shape == (1, 1, 16, 16), f"measurement 形状错误：{list(measurement.shape)}")
    require(bool(torch.isfinite(measurement).all()), "measurement 含 NaN 或 Inf")

    check_models(freeze, measurement, response, metadata)

    print("\nV3 Clean 完整性检查全部通过。")
    print("输入合同：Y [B,1,H,W]，Phi_cal [B,121,H,W]")
    print("输出合同：X_hat [B,121,H,W]")
    print("注意：本结果不证明模型收敛、指标优秀或任何模型优于其他模型。")


if __name__ == "__main__":
    main()
