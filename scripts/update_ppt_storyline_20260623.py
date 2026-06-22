from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dist" / "final_team_handoff_611" / "00_ppt" / "ppt+photos.pptx"
OUT = ROOT / "outputs" / "ppt_storyline_20260623" / "ppt+photos.storyline_20260623.pptx"
TOPK_FIG = ROOT / "outputs" / "topk_screening_611" / "topk_bottomk_screening.png"


GREEN = RGBColor(44, 95, 45)
MOSS = RGBColor(151, 188, 98)
LIGHT_GREEN = RGBColor(238, 246, 238)
PALE = RGBColor(247, 250, 247)
DARK = RGBColor(30, 55, 35)
GRAY = RGBColor(88, 100, 91)
ORANGE = RGBColor(184, 109, 44)
WHITE = RGBColor(255, 255, 255)


def remove_slide(prs: Presentation, index: int) -> None:
    """Remove slide by zero-based index."""
    slide_id = prs.slides._sldIdLst[index]
    rel_id = slide_id.rId
    prs.part.drop_rel(rel_id)
    prs.slides._sldIdLst.remove(slide_id)


def move_last_slide_to(prs: Presentation, index: int) -> None:
    sld_id_lst = prs.slides._sldIdLst
    last = sld_id_lst[-1]
    sld_id_lst.remove(last)
    sld_id_lst.insert(index, last)


def add_textbox(slide, text, x, y, w, h, font_size=16, color=DARK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = "Microsoft YaHei"
    r.font.size = Pt(font_size)
    r.font.color.rgb = color
    r.font.bold = bold
    return box


def add_multiline(slide, lines, x, y, w, h, font_size=14, color=DARK, bold_first=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(3)
        r = p.add_run()
        r.text = line
        r.font.name = "Microsoft YaHei"
        r.font.size = Pt(font_size)
        r.font.color.rgb = color
        r.font.bold = bool(bold_first and i == 0)
    return box


def add_rect(slide, x, y, w, h, fill=WHITE, line=RGBColor(215, 226, 215), radius=False):
    shape_type = 5 if not radius else 16  # MSO_SHAPE.RECTANGLE / ROUNDED_RECTANGLE numeric constants
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = line
    shp.line.width = Pt(0.8)
    return shp


def add_header(slide, title, page_no=None):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = PALE
    slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.42)).fill.solid()
    slide.shapes[-1].fill.fore_color.rgb = GREEN
    slide.shapes[-1].line.fill.background()
    add_textbox(slide, "华中农业大学", 0.48, 0.10, 1.5, 0.24, 8.5, WHITE, bold=True)
    add_textbox(slide, "NUtE image phenotyping", 10.85, 0.10, 1.8, 0.24, 8.5, WHITE, align=PP_ALIGN.RIGHT)
    add_textbox(slide, title, 0.62, 0.78, 11.5, 0.50, 25, DARK, bold=True)
    slide.shapes.add_shape(1, Inches(0.62), Inches(1.38), Inches(1.15), Inches(0.055)).fill.solid()
    slide.shapes[-1].fill.fore_color.rgb = MOSS
    slide.shapes[-1].line.fill.background()
    if page_no:
        add_textbox(slide, str(page_no), 12.38, 6.92, 0.35, 0.18, 8, GRAY, align=PP_ALIGN.RIGHT)


def add_pain_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "NUtE 测定成本高，育种早期需要低成本初筛工具")

    cards = [
        ("01", "传统测定链条长", "NUtE 需要结合产量和植株总吸氮量计算，依赖取样、制样和氮含量测定。"),
        ("02", "早期材料数量大", "育种早期材料多，若全部精确测定，工作量和测定压力较高。"),
        ("03", "图像适合前置筛查", "标准化叶片 RGB 图像可先筛查高/低潜力材料，再进入后续理化测定。"),
    ]
    x0 = 0.72
    for i, (num, head, body) in enumerate(cards):
        x = x0 + i * 4.12
        add_rect(slide, x, 1.83, 3.65, 2.45, WHITE)
        add_textbox(slide, num, x + 0.18, 2.03, 0.55, 0.30, 14, MOSS, bold=True)
        add_textbox(slide, head, x + 0.82, 1.98, 2.45, 0.38, 18, DARK, bold=True)
        add_multiline(slide, [body], x + 0.35, 2.64, 2.95, 1.0, 13, GRAY)

    add_rect(slide, 0.82, 4.95, 11.65, 0.9, LIGHT_GREEN, RGBColor(198, 220, 198))
    add_multiline(
        slide,
        [
            "本项目定位：把标准化叶片 RGB 图像作为实验室测定前的前置筛查工具，",
            "优先识别 NUtE 高/低潜力材料，而不是替代精确测定。",
        ],
        1.05,
        5.14,
        11.0,
        0.5,
        15,
        DARK,
    )
    return slide


def add_topk_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Top-K 筛查显示模型更适合优先识别两端材料")

    if TOPK_FIG.exists():
        slide.shapes.add_picture(str(TOPK_FIG), Inches(0.72), Inches(1.62), width=Inches(6.45))

    metrics = [
        ("Top 20%", "真实 high 比例 0.750", "平均真实 NUtE 40.94"),
        ("Bottom 20%", "真实 low 比例 0.782", "平均真实 NUtE 34.22"),
        ("两端差异", "NUtE 均值差 6.71", "说明排序两端更清晰"),
    ]
    for i, (head, val, sub) in enumerate(metrics):
        y = 1.67 + i * 1.28
        add_rect(slide, 7.72, y, 4.78, 1.02, WHITE)
        add_textbox(slide, head, 7.98, y + 0.16, 1.25, 0.22, 12, MOSS, bold=True)
        add_textbox(slide, val, 9.10, y + 0.13, 3.10, 0.24, 15.5, DARK, bold=True)
        add_textbox(slide, sub, 9.10, y + 0.54, 3.0, 0.18, 10.5, GRAY)

    add_rect(slide, 0.82, 6.06, 11.65, 0.52, LIGHT_GREEN, RGBColor(198, 220, 198))
    add_textbox(
        slide,
        "汇报口径：模型更适合优先挑出高分/低分两端材料；中间样本保留为不确定区，进入后续复测。",
        1.02,
        6.20,
        11.15,
        0.20,
        12.5,
        DARK,
    )
    return slide


def add_baseline_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "多模型基线比较支持 Linear SVM 作为稳健筛查模型")

    add_textbox(
        slide,
        "相同数据、相同 V10/PL1 hand_701 特征、相同无泄漏 group split 下比较传统机器学习基线。",
        0.78,
        1.38,
        11.5,
        0.25,
        12.8,
        GRAY,
    )

    rows = [
        ("SVM Linear", "0.687", "0.728", "0.066", "正式模型；accuracy 与稳定性更平衡"),
        ("SVM RBF", "0.687", "0.746", "0.087", "AUC 略高，但 gap 更大"),
        ("Logistic", "0.671", "0.721", "0.078", "线性基线，略低于正式模型"),
        ("RandomForest", "0.655", "0.722", "0.319", "树模型 gap 明显偏大"),
        ("ExtraTrees", "0.676", "0.733", "0.322", "接近但过拟合 gap 较大"),
        ("Boosting", "0.645-0.661", "0.691-0.715", "0.214-0.305", "未稳定超过正式模型"),
    ]
    headers = ["Method", "Test Acc", "Test AUC", "AUC gap", "说明"]
    x0, y0 = 0.78, 1.92
    widths = [2.05, 1.35, 1.35, 1.35, 5.65]
    row_h = 0.55
    add_rect(slide, x0, y0, sum(widths), row_h, GREEN, GREEN)
    x = x0
    for h, w in zip(headers, widths):
        add_textbox(slide, h, x + 0.08, y0 + 0.16, w - 0.12, 0.15, 10.5, WHITE, bold=True)
        x += w

    for r, row in enumerate(rows, 1):
        y = y0 + r * row_h
        fill = LIGHT_GREEN if r == 1 else WHITE
        add_rect(slide, x0, y, sum(widths), row_h, fill, RGBColor(211, 224, 211))
        x = x0
        for value, w in zip(row, widths):
            color = GREEN if r == 1 else DARK
            bold = r == 1
            add_textbox(slide, value, x + 0.08, y + 0.14, w - 0.12, 0.16, 9.5, color, bold=bold)
            x += w

    add_rect(slide, 0.82, 5.92, 11.65, 0.60, LIGHT_GREEN, RGBColor(198, 220, 198))
    add_textbox(
        slide,
        "口径：不是说 Linear SVM 全面超过所有模型，而是它在 accuracy 相同或接近时，过拟合 gap 更小，更适合作为正式筛查模型。",
        1.05,
        6.08,
        10.9,
        0.22,
        12,
        DARK,
    )
    return slide


def add_reliability_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "重复划分与未见品种验证共同支持筛查可信度")

    cards = [
        ("固定 group split", "0.687", "全样本 high/low accuracy；leakage groups = 0"),
        ("30 次重复划分", "0.676 ± 0.029", "说明不是单次 split 偶然结果"),
        ("高置信筛查", "0.700-0.701", "repeated 40%-50% 覆盖率下平均 accuracy"),
        ("未见品种", "0.674 ± 0.024", "high/low accuracy；AUC 约 0.697"),
    ]
    positions = [(0.82, 1.75), (6.90, 1.75), (0.82, 3.65), (6.90, 3.65)]
    for (head, val, sub), (x, y) in zip(cards, positions):
        add_rect(slide, x, y, 5.45, 1.35, WHITE)
        add_textbox(slide, head, x + 0.25, y + 0.18, 2.1, 0.25, 13, MOSS, bold=True)
        add_textbox(slide, val, x + 0.25, y + 0.53, 2.6, 0.34, 22, DARK, bold=True)
        add_textbox(slide, sub, x + 2.55, y + 0.42, 2.45, 0.42, 11.5, GRAY)

    add_rect(slide, 0.82, 5.75, 11.65, 0.72, LIGHT_GREEN, RGBColor(198, 220, 198))
    add_textbox(
        slide,
        "结论：结果不是简单数据泄漏或品种记忆造成；但信号强度有限，适合作为初筛，不适合作为精确测量。",
        1.05,
        5.98,
        10.9,
        0.22,
        13,
        DARK,
    )
    return slide


def add_final_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = GREEN
    add_textbox(slide, "结论与下一步", 0.72, 0.70, 4.2, 0.45, 29, WHITE, bold=True)
    add_textbox(slide, "从 RGB 初筛走向更稳的田间表型工具", 0.78, 1.22, 6.2, 0.28, 16, RGBColor(224, 241, 224))

    cols = [
        (
            "主要结论",
            [
                "连续 NUtE 数值预测有限，但存在排序信号",
                "high/low 初筛更符合当前育种筛查场景",
                "模型主要依赖叶色、绿度、黄化和部分纹理",
            ],
        ),
        (
            "当前边界",
            [
                "不替代实验室测定，也不输出单株精确 NUtE",
                "0N / LN 场景更难，中间材料需要复测",
                "当前输入仍是标准化黑底叶片图像",
            ],
        ),
        (
            "下一步",
            [
                "补充跨年份、跨地点和更多品种验证",
                "强化样品袋/小区级多图聚合与复测策略",
                "探索高光谱/多光谱相机、UAV 与移动端采集",
                "尝试农业领域预训练模型，但保持严格验证",
            ],
        ),
    ]
    for i, (head, lines) in enumerate(cols):
        x = 0.72 + i * 4.15
        add_rect(slide, x, 2.05, 3.55, 3.75, RGBColor(250, 253, 250), RGBColor(190, 217, 190))
        add_textbox(slide, head, x + 0.28, 2.32, 2.6, 0.3, 16, GREEN, bold=True)
        add_multiline(slide, [f"- {line}" for line in lines], x + 0.28, 2.88, 2.95, 2.25, 12.5, DARK)

    add_textbox(
        slide,
        "最终定位：低成本前置筛查工具，而不是精确测量模型。",
        0.78,
        6.58,
        9.5,
        0.25,
        14,
        WHITE,
        bold=True,
    )
    return slide


def find_slide_index(prs: Presentation, needle: str) -> int | None:
    for i, slide in enumerate(prs.slides):
        for shape in slide.shapes:
            if hasattr(shape, "text") and needle in shape.text:
                return i
    return None


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation(str(SRC))

    # Delete old final conclusion and rebuild it with stronger "next steps".
    final_idx = find_slide_index(prs, "结论：图像可用于 NUtE 高/低初筛")
    if final_idx is not None:
        remove_slide(prs, final_idx)

    add_pain_slide(prs)
    move_last_slide_to(prs, 3)  # after PART 01 divider

    highlow_idx = find_slide_index(prs, "high/low 初筛更接近材料筛选问题")
    add_baseline_slide(prs)
    if highlow_idx is not None:
        move_last_slide_to(prs, highlow_idx + 1)

    highlow_idx = find_slide_index(prs, "high/low 初筛更接近材料筛选问题")
    add_topk_slide(prs)
    if highlow_idx is not None:
        move_last_slide_to(prs, highlow_idx + 2)

    unseen_idx = find_slide_index(prs, "未见品种仍有正相关")
    add_reliability_slide(prs)
    if unseen_idx is not None:
        move_last_slide_to(prs, unseen_idx + 1)

    add_final_slide(prs)

    prs.save(str(OUT))
    print(OUT)


if __name__ == "__main__":
    main()
