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
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote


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


MODEL_CONTRACT = PROJECT_ROOT / "02_配置" / "模型源码与接口冻结合同.json"
ACTIVE_DOCUMENT_RULES = PROJECT_ROOT / "02_配置" / "活动文档完整性规则.json"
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


def markdown_without_code(text: str) -> str:
    """去掉代码块和行内代码，避免把示例字符串误判成公式或链接。"""

    without_fences = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return re.sub(r"`[^`\n]*`", "", without_fences)


def check_formula_delimiters(path: Path, text: str) -> int:
    """检查 Markdown 只使用配对的 $...$ 与 $$...$$，并返回公式数量。"""

    prose = markdown_without_code(text)
    require("\\[" not in prose and "\\]" not in prose, f"Markdown 禁止使用 \\[...\\]：{path}")
    require("\\(" not in prose and "\\)" not in prose, f"Markdown 禁止使用 \\(...\\)：{path}")
    mode: str | None = None
    formula_start = 0
    formulas = 0
    index = 0
    while index < len(prose):
        if prose[index] != "$" or (index > 0 and prose[index - 1] == "\\"):
            index += 1
            continue
        token = "$$" if prose[index:index + 2] == "$$" else "$"
        if mode is None:
            mode = token
            formula_start = index + len(token)
        else:
            require(mode == token, f"公式分隔符嵌套或错配：{path}，字符位置 {index}")
            content = prose[formula_start:index]
            require(content.strip(), f"发现空公式：{path}，字符位置 {index}")
            if token == "$":
                require("\n" not in content, f"行内公式跨行：{path}，字符位置 {index}")
            formulas += 1
            mode = None
        index += len(token)
    require(mode is None, f"公式分隔符没有闭合：{path}")
    return formulas


def find_obsidian_vault_root(start: Path, marker: str) -> Path:
    """寻找 Obsidian vault；干净 Git worktree 用仓库根目录模拟相同内部路径。"""

    for candidate in (start, *start.parents):
        if (candidate / marker).is_dir():
            return candidate
    repository_root = start.parents[1]
    require((repository_root / "01_工作流" / "decoder_workflow_v3_clean").is_dir(), f"无法确定 vault 或仓库根目录：{start}")
    return repository_root


def markdown_heading_ids(text: str) -> set[str]:
    """生成当前文档标题的稳定锚点，用于发现存在文件但章节不存在的链接。"""

    identifiers: set[str] = set()
    for match in re.finditer(r"^#{1,6}\s+(.+?)\s*$", markdown_without_code(text), flags=re.MULTILINE):
        heading = re.sub(r"[*_~`]", "", match.group(1)).strip().lower()
        heading = re.sub(r"[^\w\-\s]", "", heading, flags=re.UNICODE)
        identifiers.add(re.sub(r"[\s\-]+", "-", heading).strip("-"))
    return identifiers


def require_link_target(source: Path, target: Path, fragment: str, raw_target: str) -> None:
    """检查链接文件和可选章节锚点。"""

    require(target.exists(), f"本地链接失效：{source} -> {raw_target}")
    if not fragment:
        return
    require(target.is_file() and target.suffix.lower() == ".md", f"带章节锚点的链接必须指向 Markdown 文件：{source} -> {raw_target}")
    target_text = target.read_text(encoding="utf-8-sig")
    require(fragment.lower() in markdown_heading_ids(target_text), f"Markdown 章节锚点失效：{source} -> {raw_target}")


def check_local_links(path: Path, text: str, vault_root: Path) -> tuple[int, list[str]]:
    """检查普通 Markdown 链接和 Obsidian Wiki 链接，并返回图片嵌入。"""

    checked = 0
    prose = markdown_without_code(text)
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", prose):
        raw_target = match.group(1).strip().strip("<>")
        if " " in raw_target and not raw_target.startswith(("http://", "https://")):
            raw_target = raw_target.split(" ", maxsplit=1)[0]
        if not raw_target or raw_target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        target_text, _, fragment = raw_target.partition("#")
        relative_target = unquote(target_text)
        target = (path.parent / relative_target).resolve()
        require_link_target(path, target, fragment, raw_target)
        checked += 1

    image_embeds: list[str] = []
    for match in re.finditer(r"(!?)\[\[([^\]]+)\]\]", prose):
        is_embed = bool(match.group(1))
        raw_target = match.group(2).strip()
        target_with_fragment = raw_target.split("|", maxsplit=1)[0].strip()
        target_text, _, fragment = target_with_fragment.partition("#")
        target_text = unquote(target_text).replace("\\", "/")
        target = (vault_root / target_text).resolve()
        if not target.suffix:
            target = target.with_suffix(".md")
        require(target.is_relative_to(vault_root), f"Obsidian 链接越出 vault：{path} -> {raw_target}")
        require_link_target(path, target, fragment, raw_target)
        if is_embed:
            image_embeds.append(target_text)
        checked += 1
    return checked, image_embeds


def check_source_anchor(anchor: str) -> None:
    """确认“文件名::类名.方法名”稳定锚点在当前源码中真实存在。"""

    file_name, stable_name = anchor.split("::", maxsplit=1)
    candidates = [CODE_ROOT / "decoder_v3" / "models" / file_name, CODE_ROOT / "decoder_v3" / file_name]
    source_path = next((candidate for candidate in candidates if candidate.is_file()), None)
    require(source_path is not None, f"源码依据文件不存在：{anchor}")
    source_text = source_path.read_text(encoding="utf-8")
    owner_name, _, method_name = stable_name.partition(".")
    require(
        f"class {owner_name}" in source_text or f"def {owner_name}(" in source_text,
        f"源码依据类或函数不存在：{anchor}",
    )
    if method_name:
        require(f"def {method_name}(" in source_text, f"源码依据方法不存在：{anchor}")


def check_drawio_structure(path: Path) -> None:
    """确认技术图是可编辑的原生节点与绑定连接器，不是整页位图。"""

    try:
        root = ET.fromstring(path.read_text(encoding="utf-8-sig"))
    except ET.ParseError as error:
        raise RuntimeError(f"draw.io XML 无法解析：{path} -> {error}") from error
    cells = root.findall(".//mxCell")
    vertices = {cell.get("id") for cell in cells if cell.get("vertex") == "1"}
    edges = [cell for cell in cells if cell.get("edge") == "1"]
    require(len(vertices) >= 5, f"技术图主节点过少：{path}")
    require(edges, f"技术图没有原生连接器：{path}")
    for edge in edges:
        require(edge.get("source") in vertices and edge.get("target") in vertices, f"技术图存在未绑定连接器：{path} -> {edge.get('id')}")
    xml_text = path.read_text(encoding="utf-8-sig")
    require("shape=image" not in xml_text, f"技术图不能用整页位图冒充可编辑结构：{path}")
    require(not re.search(r"(?<!\$)\$(?!\$)", xml_text), f"draw.io 公式禁止使用单美元分隔符：{path}")


def check_frozen_files(contract: dict, rules: dict) -> None:
    """严格检查模型源码合同，并对唯一的当前教材执行语义检查。"""
    print("[2/5] 检查冻结模型源码合同和当前活动教材")

    for relative_name, expected_hash in contract["model_source_sha256"].items():
        path = PROJECT_ROOT / relative_name
        require(path.is_file(), f"缺少冻结模型源码：{path}")
        observed_hash = sha256_file(path)
        require(observed_hash == expected_hash, f"模型源码已变化：{relative_name}\n期望：{expected_hash}\n实际：{observed_hash}")

    document_root = PROJECT_ROOT / rules["active_document_root"]
    resource_root = PROJECT_ROOT / rules["active_resource_root"]
    vault_root = find_obsidian_vault_root(PROJECT_ROOT, rules["obsidian_vault_root_marker"])
    require(len(rules["documents"]) == 16, "活动教材必须恰好包含 16 份 Markdown")
    active_paths = [document_root / name for name in rules["documents"]]
    require(all(path.is_file() for path in active_paths), "活动教材文件清单不完整")

    formula_count = 0
    link_count = 0
    forbidden = re.compile(r"System\.Collections\.Hashtable\.Source|\bTODO\b|\bTBD\b|占位(?:文本|内容)|待补充", re.IGNORECASE)
    for path in active_paths:
        text = path.read_text(encoding="utf-8-sig")
        illegal = sorted({ord(character) for character in text if ord(character) < 32 and character not in "\r\n"})
        require(not illegal, f"活动教材含非法控制字符：{path}，码点 {illegal}")
        match = forbidden.search(text)
        require(match is None, f"活动教材含模板占位或损坏文本：{path} -> {match.group(0) if match else ''}")
        for phrase in rules["forbidden_active_phrases"]:
            require(phrase not in text, f"当前教材仍含历史阅读干扰“{phrase}”：{path}")
        formula_count += check_formula_delimiters(path, text)
        checked_links, _ = check_local_links(path, text, vault_root)
        link_count += checked_links

    for path in (PROJECT_ROOT / "README.md", PROJECT_ROOT / "02_文档" / "00_先看这里_文档总导航.md"):
        require(path.is_file(), f"缺少活动导航：{path}")
        text = path.read_text(encoding="utf-8-sig")
        illegal = sorted({ord(character) for character in text if ord(character) < 32 and character not in "\r\n"})
        require(not illegal, f"活动导航含非法控制字符：{path}，码点 {illegal}")
        formula_count += check_formula_delimiters(path, text)
        checked_links, _ = check_local_links(path, text, vault_root)
        link_count += checked_links

    loss_document = document_root / "00B_损失与评估指标完整讲解.md"
    loss_text = loss_document.read_text(encoding="utf-8-sig")
    for required in rules["required_loss_anchors"] + rules["required_auxiliary_losses"]:
        require(required in loss_text, f"00B 缺少公共或专用损失说明：{required}")
    for required in rules["required_metric_fields"] + rules["required_evaluation_anchors"]:
        require(required in loss_text, f"00B 缺少正式指标或 JSON 字段说明：{required}")
    for required in ("J_{\\mathrm{final}}", "J_{\\mathrm{no\\ noise}}", "J_{40000}", "J_{10000}"):
        require(required in loss_text, f"00B 缺少三噪声档等权排名公式：{required}")

    require(set(rules["model_documents"]) == set(contract["model_order"]), "活动规则没有覆盖冻结的 12 个模型")
    long_paragraph_documents: dict[str, set[str]] = {}
    for model_name, model_rule in rules["model_documents"].items():
        document = document_root / model_rule["file"]
        text = document.read_text(encoding="utf-8-sig")
        for heading in rules["required_model_sections"]:
            require(heading in text, f"{model_name} 教材缺少必讲章节：{heading}")
        for module_name in model_rule["required_module_cards"]:
            require(re.search(rf"^###\s+\d+\.\s+{re.escape(module_name)}(?:：|:)", text, flags=re.MULTILINE) is not None, f"{model_name} 缺少独立模块卡：{module_name}")
        for field in rules["required_module_card_fields"]:
            require(field in text, f"{model_name} 模块卡缺少固定字段：{field}")
        require("normalized_core_loss" in text, f"{model_name} 没有说明公共七项损失入口")
        category = model_rule["update_category"]
        if category == "HQS 更新":
            require("HQS" in text and "hqs_data_update" in text, f"{model_name} 的 HQS 路径说明不完整")
        elif category == "受限梯度步":
            require("bounded_step" in text, f"{model_name} 的受限梯度路径说明不完整")
        elif category == "模型专用更新":
            require("GCGAP" in text and "不调用 HQS" in text, f"{model_name} 的模型专用更新说明不完整")
        else:
            markers = ("没有逐阶段", "没有展开阶段", "不是九阶段展开网络")
            require(any(marker in text for marker in markers), f"{model_name} 没有明确说明它不是逐阶段物理更新")
        for anchor in model_rule["required_anchors"]:
            require(anchor in text, f"{model_name} 教材缺少源码锚点：{anchor}")
            check_source_anchor(anchor)

        _, image_embeds = check_local_links(document, text, vault_root)
        expected_embeds = {
            f"{rules['obsidian_resource_prefix']}{model_rule['asset_prefix']}_{figure}.png"
            for figure in model_rule["figure_inventory"]
        }
        require(set(image_embeds) == expected_embeds, f"{model_name} 图片嵌入清单与活动规则不一致")
        require(len(image_embeds) == len(expected_embeds), f"{model_name} 图片嵌入数量不一致")

        for figure in model_rule["figure_inventory"]:
            stem = f"{model_rule['asset_prefix']}_{figure}"
            png_path = resource_root / f"{stem}.png"
            require(png_path.is_file(), f"缺少活动教材 PNG：{png_path}")
            width, height = png_size(png_path)
            if not figure.startswith("0_"):
                drawio_path = resource_root / f"{stem}.drawio"
                require(drawio_path.is_file(), f"缺少活动教材 drawio：{drawio_path}")
                check_drawio_structure(drawio_path)
                require(width >= 2000 and height >= 1000, f"技术图 PNG 分辨率过低：{png_path} -> {width}x{height}")
            else:
                require(width >= 512 and height >= 512, f"概念图 PNG 分辨率过低：{png_path} -> {width}x{height}")
        for figure, anchors in model_rule.get("technical_figure_sources", {}).items():
            for anchor in anchors:
                require(anchor in text, f"{model_name} 技术图对应源码锚点未写入教材：{anchor}")
                check_source_anchor(anchor)
        for paragraph in re.split(r"\n\s*\n", markdown_without_code(text)):
            normalized = re.sub(r"\s+", " ", paragraph).strip()
            allowed = any(
                marker in normalized
                for marker in rules.get("duplicate_paragraph_allow_contains", [])
            )
            if len(normalized) >= rules["duplicate_paragraph_min_chars"] and not allowed:
                long_paragraph_documents.setdefault(normalized, set()).add(model_name)

    repeated = {
        paragraph: names
        for paragraph, names in long_paragraph_documents.items()
        if len(names) > rules["duplicate_paragraph_max_documents"]
    }
    require(not repeated, f"模型教材仍含跨文档模板化长段落：{next(iter(repeated.values())) if repeated else ''}")

    expected_png_stems = {
        f"{model_rule['asset_prefix']}_{figure}"
        for model_rule in rules["model_documents"].values()
        for figure in model_rule["figure_inventory"]
    }
    expected_drawio_stems = {stem for stem in expected_png_stems if not stem.endswith("_0_小白直觉")}
    require({path.stem for path in resource_root.glob("*.png")} == expected_png_stems, "活动 PNG 清单不是按模型图册规则生成")
    require({path.stem for path in resource_root.glob("*.drawio")} == expected_drawio_stems, "活动 drawio 清单不是按技术图规则生成")
    print(f"  活动教材：16 份 Markdown，{formula_count} 个公式，{link_count} 个本地链接，{len(expected_drawio_stems)} 组技术图和 {len(expected_png_stems) - len(expected_drawio_stems)} 张概念图")


def check_models(
    contract: dict,
    measurement: torch.Tensor,
    response: torch.Tensor,
    metadata: SystemMetadata,
) -> None:
    """逐个检查 12 个模型的结构、前向、损失和反向梯度。"""
    print("[4/5] 检查 12 个模型的参数量和状态结构")
    reference = json.loads(MODEL_REFERENCE.read_text(encoding="utf-8"))
    numerical = json.loads(NUMERICAL_BASELINE.read_text(encoding="utf-8"))["models"]
    require(list(MODEL_BUILDERS) == contract["model_order"], "模型注册顺序与冻结合同不一致")

    print("[5/5] 使用固定响应块逐个执行前向和反向")
    for index, name in enumerate(MODEL_BUILDERS, start=1):
        torch.manual_seed(20260804)
        model = build_model(name).cpu().train()
        expected = reference[name]
        frozen = contract["models"][name]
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
    print("[1/5] 读取模型冻结合同、活动文档规则和实验配置")
    require(MODEL_CONTRACT.is_file(), f"缺少模型冻结合同：{MODEL_CONTRACT}")
    require(ACTIVE_DOCUMENT_RULES.is_file(), f"缺少活动文档规则：{ACTIVE_DOCUMENT_RULES}")
    contract = json.loads(MODEL_CONTRACT.read_text(encoding="utf-8"))
    rules = json.loads(ACTIVE_DOCUMENT_RULES.read_text(encoding="utf-8"))
    experiment = load_user_settings().experiment_dict()
    require((experiment["chip_height"], experiment["chip_width"]) == (512, 512), "芯片尺寸必须是 512x512")

    check_frozen_files(contract, rules)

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
    require(release.release_hash == contract["calibration_manifest_sha256"], "标定 release hash 与冻结合同不一致")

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

    check_models(contract, measurement, response, metadata)

    print("\nV3 Clean 完整性检查全部通过。")
    print("输入合同：Y [B,1,H,W]，Phi_cal [B,121,H,W]")
    print("输出合同：X_hat [B,121,H,W]")
    print("注意：本结果不证明模型收敛、指标优秀或任何模型优于其他模型。")


if __name__ == "__main__":
    main()
