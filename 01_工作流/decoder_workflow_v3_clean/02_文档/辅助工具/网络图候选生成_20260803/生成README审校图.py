"""生成十二张带源码审校标注的候选 PNG。

脚本只读取放在 G:\\dadian 根目录的原始生图结果，并且只写入候选图目录。
它不会覆盖 ``十二模型_Full冻结版_20260804`` 中的正式冻结图片。
所有标注都是阅读提示；模型的最终解释以冻结文档和当前 Python 源码为准。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(r"G:\dadian")
PROJECT = ROOT / "01_工作流" / "decoder_workflow_v3_clean"
OUTPUT_DIR = Path(__file__).resolve().parent / "生成候选图_不要覆盖冻结版"


@dataclass(frozen=True)
class AuditNote:
    number: int
    boxes: tuple[tuple[int, int, int, int], ...]
    text: str


@dataclass(frozen=True)
class FigureSpec:
    source: str
    output: str
    notes: tuple[AuditNote, ...] = ()


FIGURES = (
    FigureSpec(
        "Pasted image 20260803184325.png",
        "model_01_dauhst_cal_full_audited.png",
        (AuditNote(1, ((385, 137, 1495, 220),), "上方括号表示顺序执行 9 个展开阶段，不表示 Stage 9 回到 Stage 1。"),),
    ),
    FigureSpec(
        "Pasted image 20260803184707.png",
        "model_02_rdluf_cal_full_audited.png",
        (AuditNote(1, ((370, 35, 980, 165),), "回弯线只表示同类阶段重复 9 次，不是网络输出回流到第一阶段。"),),
    ),
    FigureSpec(
        "Pasted image 20260803190029.png",
        "model_03_maun_cal_full_audited.png",
        (AuditNote(1, ((175, 570, 470, 875),), "图中 40/80/160 通道标注与当前代码不符；三个 CSFormer 尺度都保持 40 通道，仅空间尺寸改变。"),),
    ),
    FigureSpec(
        "Pasted image 20260803190100.png",
        "model_04_herosnet_cal_full_audited.png",
        (
            AuditNote(1, ((255, 230, 405, 410), (720, 230, 890, 410), (1195, 230, 1380, 410)), "DCOM 应为 DGDM；步长由阶段静态项和当前重建的通道注意力共同产生。"),
            AuditNote(2, ((10, 215, 230, 520),), "Y 与 Phi_cal 都是物理初始化的输入；Phi_cal 不是初始化模块的输出。"),
            AuditNote(3, ((1015, 530, 1625, 930),), "SAM 的真实路径为：F 同时进入 ImageConv 和 FeatureConv；X_t=X_0+ImageConv(F)，再由 X_t 生成门控。"),
        ),
    ),
    FigureSpec(
        "Pasted image 20260803191208.png",
        "model_05_cpg_rdluf_cal_full_audited.png",
        (
            AuditNote(1, ((285, 285, 785, 670),), "当前 RDLGD 没有图中 lambda_d D(X) 额外项；数据步只使用学习响应下的前向残差、伴随和有界步长。"),
            AuditNote(2, ((1320, 555, 1560, 785),), "当前邻接矩阵使用逐行归一化 A_ij=S_ij/sum_k S_ik，不是 D^(-1/2) A D^(-1/2)。"),
            AuditNote(3, ((995, 150, 1535, 505),), "投影范围来自 metadata.response_bounds；当前默认是 [0,1]，图中的 [0,1] 不是不可更改的数学常量。"),
        ),
    ),
    FigureSpec(
        "Pasted image 20260803190123.png",
        "model_06_lade_dun_cal_full_audited.png",
        (
            AuditNote(1, ((500, 150, 705, 280),), "这里应理解为最小范数物理初始化；GCGAP 是后续每个展开阶段中的数据更新。"),
            AuditNote(2, ((1415, 135, 1670, 345),), "学习响应的真实形状是 [B,121,H,W]，不是 121x121 波长矩阵。"),
            AuditNote(3, ((1215, 355, 1395, 590),), "gradient_learning 直接返回更新后的 121 通道张量；源码没有在其外部再加一次 X_(t-1)。"),
        ),
    ),
    FigureSpec(
        "Pasted image 20260803190154.png",
        "model_07_srnet_cal_full_audited.png",
        (
            AuditNote(1, ((500, 710, 1085, 850),), "物理初值由未填充的 Y 与 Phi_cal 计算，形状是 [B,121,H,W]；只有学习分支使用 H'、W'。"),
            AuditNote(2, ((1325, 250, 1670, 570),), "注意力沿展平后的 HW 维建立分头通道关系；不是为每个像素单独生成一套通道注意力矩阵。"),
        ),
    ),
    FigureSpec("Pasted image 20260803190245.png", "model_08_specat_cal_full_audited.png"),
    FigureSpec("Pasted image 20260803190310.png", "model_09_residual_unet_cal_full_audited.png"),
    FigureSpec(
        "Pasted image 20260803190756.png",
        "model_10_pixel_calibrated_full_audited.png",
        (AuditNote(1, ((735, 160, 1140, 690),), "F6-F9 在源码中位于每个完整 Up 模块之后；Up 已包含上采样、skip 拼接、卷积融合和两个残差瓶颈。"),),
    ),
    FigureSpec(
        "Pasted image 20260803190357.png",
        "model_11_dauhst_sa_latent_full_audited.png",
        (AuditNote(1, ((555, 330, 735, 470),), "Stage 2 送往 Stage 3 的主流张量应标为 X_2；图中的 X_3 是阶段标签笔误。"),),
    ),
    FigureSpec(
        "Pasted image 20260803190414.png",
        "model_12_dauhst_sa_121_full_audited.png",
        (AuditNote(1, ((900, 600, 1190, 880),), "该热图只是 121x121 行列含义的概念示意，不是训练结果、实测相关性或已学习注意力。"),),
    ),
)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        Path(r"C:\Windows\Fonts\msyhbd.ttc") if bold else Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    )
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def scaled_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    """标注坐标以 1683x935 为参考画布，按每张原图比例换算。"""
    x1, y1, x2, y2 = box
    return (
        round(x1 * width / 1683),
        round(y1 * height / 935),
        round(x2 * width / 1683),
        round(y2 * height / 935),
    )


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for character in text:
        candidate = current + character
        if current and draw.textbbox((0, 0), candidate, font=font)[2] > max_width:
            lines.append(current)
            current = character
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or list(wrap(text, 50))


def annotate(spec: FigureSpec) -> None:
    source_path = ROOT / spec.source
    output_path = OUTPUT_DIR / spec.output
    if not source_path.exists():
        raise FileNotFoundError(f"找不到原图：{source_path}")

    with Image.open(source_path) as opened:
        source = opened.convert("RGB")

    if not spec.notes:
        source.save(output_path, format="PNG", dpi=(300, 300), optimize=True)
        print(f"[OK] {output_path.name}（源码核对未发现需在图内标注的问题）")
        return

    width, height = source.size
    title_font = load_font(max(22, width // 65), bold=True)
    note_font = load_font(max(19, width // 78))
    badge_font = load_font(max(22, width // 65), bold=True)
    margin = max(24, width // 55)
    note_gap = max(12, width // 130)
    line_height = note_font.size + 10
    text_width = width - 2 * margin - 42

    wrapped_notes = [wrap_text(ImageDraw.Draw(source), note.text, note_font, text_width) for note in spec.notes]
    footer_height = margin * 2 + title_font.size + 12 + sum(len(lines) * line_height + note_gap for lines in wrapped_notes)
    canvas = Image.new("RGB", (width, height + footer_height), "white")
    canvas.paste(source, (0, 0))
    draw = ImageDraw.Draw(canvas)

    red = (190, 35, 45)
    pale_red = (255, 244, 244)
    dark = (35, 35, 35)
    line_width = max(3, width // 500)
    badge_radius = max(15, width // 65)

    for note in spec.notes:
        for raw_box in note.boxes:
            x1, y1, x2, y2 = scaled_box(raw_box, width, height)
            draw.rounded_rectangle((x1, y1, x2, y2), radius=8, outline=red, width=line_width)
            cx, cy = x1 + badge_radius, y1 + badge_radius
            draw.ellipse((cx - badge_radius, cy - badge_radius, cx + badge_radius, cy + badge_radius), fill=red)
            label = str(note.number)
            bbox = draw.textbbox((0, 0), label, font=badge_font)
            draw.text((cx - (bbox[2] - bbox[0]) / 2, cy - (bbox[3] - bbox[1]) / 2 - 2), label, font=badge_font, fill="white")

    footer_top = height
    draw.rectangle((0, footer_top, width, height + footer_height), fill=pale_red)
    draw.line((0, footer_top, width, footer_top), fill=red, width=line_width)
    y = footer_top + margin
    draw.text((margin, y), "源码审校注（以当前 Full 模型代码为准）", font=title_font, fill=red)
    y += title_font.size + 16

    for note, lines in zip(spec.notes, wrapped_notes):
        badge_x = margin + 14
        badge_y = y + note_font.size // 2
        draw.ellipse((badge_x - 13, badge_y - 13, badge_x + 13, badge_y + 13), fill=red)
        label = str(note.number)
        bbox = draw.textbbox((0, 0), label, font=note_font)
        draw.text((badge_x - (bbox[2] - bbox[0]) / 2, badge_y - (bbox[3] - bbox[1]) / 2 - 2), label, font=note_font, fill="white")
        text_y = y
        for line in lines:
            draw.text((margin + 38, text_y), line, font=note_font, fill=dark)
            text_y += line_height
        y = text_y + note_gap

    canvas.save(output_path, format="PNG", dpi=(300, 300), optimize=True)
    print(f"[OK] {output_path.name}  {canvas.width}x{canvas.height}  审校注 {len(spec.notes)} 条")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for figure in FIGURES:
        annotate(figure)


if __name__ == "__main__":
    main()
