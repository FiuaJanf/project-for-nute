"""Build the Word project report for the corn nitrogen AI project."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


OUT_DIR = Path("deliverables")
OUT_PATH = OUT_DIR / "玉米叶片氮浓度AI预测项目说明书.docx"

ACCENT = RGBColor(23, 107, 93)
BLUE = RGBColor(45, 98, 136)
GOLD = RGBColor(164, 102, 24)
MUTED = RGBColor(92, 108, 112)
LIGHT_GREEN = "E8F3EF"
LIGHT_BLUE = "EAF2F7"
LIGHT_GOLD = "FFF3DB"
LIGHT_GRAY = "F6F8F7"
BORDER = "D9E2DF"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, bold: bool = False, color: RGBColor | None = None) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.12
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_table_borders(table, color: str = BORDER) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_margins(table, top=100, start=100, bottom=100, end=100) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_cell_mar = tbl_pr.first_child_found_in("w:tblCellMar")
    if tbl_cell_mar is None:
        tbl_cell_mar = OxmlElement("w:tblCellMar")
        tbl_pr.append(tbl_cell_mar)
    for m, v in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = tbl_cell_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tbl_cell_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.1)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.25)
    section.right_margin = Cm(2.25)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.22
    normal.paragraph_format.space_after = Pt(5)

    for name, size, color in [
        ("Title", 24, ACCENT),
        ("Heading 1", 16, ACCENT),
        ("Heading 2", 13, BLUE),
        ("Heading 3", 11.5, GOLD),
    ]:
        style = styles[name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(10 if name != "Title" else 0)
        style.paragraph_format.space_after = Pt(6)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_run = footer.add_run("玉米叶片氮浓度 AI 预测项目说明书")
    footer_run.font.name = "Microsoft YaHei"
    footer_run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    footer_run.font.size = Pt(8.5)
    footer_run.font.color.rgb = MUTED


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_para(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    if bold_prefix and text.startswith(bold_prefix):
        r = p.add_run(bold_prefix)
        r.bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        p.add_run(item)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(3)
        p.add_run(item)


def add_note(doc: Document, title: str, body: str, fill: str = LIGHT_GOLD) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.3)
    p.paragraph_format.right_indent = Cm(0.3)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.18
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    p._p.get_or_add_pPr().append(shd)
    title_run = p.add_run(title)
    title_run.bold = True
    title_run.font.color.rgb = GOLD
    title_run.font.name = "Microsoft YaHei"
    title_run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    p.add_run("\n" + body)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float] | None = None) -> None:
    header = doc.add_paragraph()
    header.paragraph_format.space_before = Pt(4)
    header.paragraph_format.space_after = Pt(3)
    run = header.add_run(" / ".join(headers))
    run.bold = True
    run.font.color.rgb = ACCENT
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), LIGHT_GREEN)
    header._p.get_or_add_pPr().append(shd)
    for row_values in rows:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.15
        first = p.add_run(str(row_values[0]))
        first.bold = True
        if len(row_values) == 2:
            p.add_run(f"：{row_values[1]}")
        else:
            details = []
            for idx, value in enumerate(row_values[1:], start=1):
                label = headers[idx] if idx < len(headers) else f"字段{idx + 1}"
                details.append(f"{label}={value}")
            p.add_run("：" + "；".join(details))
    doc.add_paragraph()


def add_code_block(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.right_indent = Cm(0.2)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.line_spacing = 1.1
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), LIGHT_GRAY)
    p._p.get_or_add_pPr().append(shd)
    run = p.add_run(text)
    run.font.name = "Consolas"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    run.font.size = Pt(9.5)


def add_cover(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(30)
    r = p.add_run("玉米叶片氮浓度 AI 预测项目说明书")
    r.bold = True
    r.font.name = "Microsoft YaHei"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    r.font.size = Pt(24)
    r.font.color.rgb = ACCENT

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    r = p.add_run("基于 RGB 图像特征与机器学习的叶片氮素状态估计")
    r.font.name = "Microsoft YaHei"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    r.font.size = Pt(13)
    r.font.color.rgb = MUTED

    add_table(
        doc,
        ["项目项", "说明"],
        [
            ["项目定位", "课程项目 / 研究原型 / 趋势筛查工具"],
            ["核心目标", "输入玉米叶片图片，预测真实叶片氮浓度或判断低/中/高氮状态"],
            ["主要数据", "9896 张匹配图片，1259 个生物学分组，约 200 个品种"],
            ["当前主结果", "真实氮浓度回归 R²≈0.207；真实三档分类 Accuracy≈0.521"],
            ["文档日期", "2026 年 5 月 30 日"],
        ],
        widths=[3.2, 11.2],
    )
    add_note(
        doc,
        "重要声明",
        "本项目目前不能替代实验室化学测定。模型更适合作为课程展示、方法验证和氮素状态趋势筛查工具。",
        fill=LIGHT_GOLD,
    )
    doc.add_page_break()


def build_doc() -> Document:
    doc = Document()
    style_document(doc)
    add_cover(doc)

    add_heading(doc, "摘要", 1)
    add_para(
        doc,
        "本项目围绕玉米叶片氮浓度的快速、无损估计展开，尝试利用标准化黑色背景 RGB 图像和机器学习模型预测表型数据中的 Leaf nitrogen concentration。项目已经完成从图片命名解析、Excel 表型匹配、无泄漏数据划分、图像特征提取、传统机器学习建模、五折验证、残差分析、CNN 对照实验到本地网页 demo 的完整流程。当前最好回归结果为 RMSE≈0.221、R²≈0.207；真实叶片氮浓度低/中/高三档分类经 SVM 集成优化后 Accuracy≈0.521；0N/LN/HN 处理状态识别 Accuracy≈0.884。结果说明 RGB 图像确实包含一定氮素状态信号，但真实氮浓度精确预测仍然困难。",
    )
    add_table(
        doc,
        ["关键词", "内容"],
        [["研究对象", "玉米叶片、叶片氮浓度、氮素状态"], ["方法", "RGB 图像、图像特征、机器学习、五折验证"], ["应用定位", "精准农业课程原型、趋势筛查、辅助展示"]],
        widths=[3.0, 11.4],
    )

    add_heading(doc, "1. 项目背景与研究目的", 1)
    add_para(
        doc,
        "玉米叶片氮含量是评价植株营养状态、施肥水平和品种氮效率的重要指标。传统检测通常需要田间采样、烘干、粉碎和实验室化学测定，流程慢、成本高、破坏植株，难以满足实时筛查和课程演示需求。"
    )
    add_para(
        doc,
        "本项目希望验证一个更轻量的思路：从玉米叶片 RGB 图像中提取颜色、黄化、纹理、形态和植被指数特征，再用机器学习模型估计真实叶片氮浓度，或判断叶片处于低氮、中氮、高氮状态。"
    )
    add_note(
        doc,
        "项目目标",
        "主任务是预测真实叶片氮浓度，即 Excel 表型数据中的 Leaf nitrogen concentration。0N/LN/HN 处理状态识别只是辅助分析，不能和真实氮浓度预测混淆。",
        fill=LIGHT_BLUE,
    )

    add_heading(doc, "2. 数据来源与总体规模", 1)
    add_para(doc, "项目数据由玉米叶片图片和表型 Excel 两部分组成。图片位于 image/ 目录，表型数据来自 表型数据最终版.xlsx。")
    add_table(
        doc,
        ["项目", "当前数据情况"],
        [
            ["图片目录", "image/"],
            ["表型文件", "表型数据最终版.xlsx"],
            ["默认目标列", "Leaf nitrogen concentration"],
            ["有效匹配图片", "9896 张"],
            ["生物学分组", "1259 个 group_plot_rep_n 分组"],
            ["品种数量", "约 200 个"],
            ["氮处理", "0N / LN / HN"],
            ["叶片氮浓度范围", "约 0.620% - 2.280%，均值约 1.324%"],
        ],
        widths=[4.0, 10.4],
    )

    add_heading(doc, "3. 图片命名规则", 1)
    add_para(doc, "图片文件名中已经编码了实验信息。典型文件名如下：")
    add_code_block(doc, "2024_XY_R1_0N_P001_R3_PL1.png")
    add_table(
        doc,
        ["片段", "含义", "解析结果"],
        [
            ["2024", "年份", "year = 2024"],
            ["XY", "试验地点或项目代号", "襄阳相关数据标记"],
            ["R1", "重复编号", "rep = 1"],
            ["0N", "氮处理", "nitrogen = 0N"],
            ["P001", "小区编号", "plot_id = 1；前导零会去掉"],
            ["R3", "拍摄视角", "view = R3"],
            ["PL1", "植株编号", "plant = 1"],
        ],
        widths=[2.5, 5.0, 6.8],
    )
    add_para(doc, "程序使用正则表达式从文件名中解析这些字段：")
    add_code_block(doc, r"(?P<year>\d{4})_XY_R(?P<rep>\d+)_(?P<nitrogen>HN|LN|0N)_P(?P<plot_id>\d+)_(?P<view>[A-Za-z0-9]+)_PL(?P<plant>\d+)")
    add_para(doc, "因此示例图片会被解析为：")
    add_code_block(doc, "year=2024, rep=1, nitrogen=0N, plot_id=1, view=R3, plant=1")

    add_heading(doc, "4. 图片与 Excel 表型数据如何匹配", 1)
    add_para(doc, "图片不是和 Excel 逐张一一对应，而是通过三个共同字段匹配：")
    add_code_block(doc, "plot_id + rep + nitrogen")
    add_para(doc, "例如图片 2024_XY_R1_0N_P001_R3_PL1.png 解析得到 plot_id=1、rep=1、nitrogen=0N。如果 Excel 中存在 plot_id=1、rep=1、nitrogen=0N 的一行，则该图片会继承这一行的 Leaf nitrogen concentration 作为真实标签。")
    add_table(
        doc,
        ["来源", "字段", "示例"],
        [
            ["图片文件名", "plot_id, rep, nitrogen, view, plant", "plot_id=1, rep=1, nitrogen=0N, view=R3, plant=1"],
            ["Excel 表型", "plot_id, rep, nitrogen, Leaf nitrogen concentration", "plot_id=1, rep=1, nitrogen=0N, concentration=1.23"],
            ["合并结果", "图片标签", "该图片 target=1.23"],
        ],
        widths=[3.0, 5.7, 5.7],
    )
    add_para(doc, "代码层面的合并逻辑如下：")
    add_code_block(doc, 'key_cols = ["plot_id", "rep", "nitrogen"]\nmerged = images.merge(labels, on=key_cols, how="inner", validate="many_to_one")')
    add_note(
        doc,
        "为什么是 many_to_one",
        "同一个 plot_id + rep + nitrogen 生物学样本可能拍摄了多个视角和多个植株位置，例如 R1/R3/V5/V10、PL1/PL2，因此多张图片可以对应 Excel 中同一行表型数据。",
        fill=LIGHT_BLUE,
    )

    add_heading(doc, "5. 数据划分与泄漏控制", 1)
    add_para(doc, "项目没有简单随机打散图片，而是按生物学分组进行划分。分组键为：")
    add_code_block(doc, "group_plot_rep_n = plot_id + rep + nitrogen")
    add_para(doc, "同一个小区、同一个重复、同一个氮处理下的所有图片必须整体进入训练集、验证集或测试集，不能拆开。这样可以避免同一生物学样本的不同视角图片同时出现在训练集和测试集中。")
    add_table(
        doc,
        ["划分项", "设置"],
        [
            ["训练集", "75%"],
            ["验证集", "15%"],
            ["测试集", "10%，五折共享固定测试集"],
            ["划分工具", "GroupShuffleSplit"],
            ["泄漏检查", "leaking_group_count，每折均为 0"],
        ],
        widths=[4.0, 10.4],
    )
    add_table(
        doc,
        ["Fold", "Train rows", "Val rows", "Test rows", "Train groups", "Val groups", "Test groups", "Leaking groups"],
        [
            ["1", "7415", "1490", "991", "944", "189", "126", "0"],
            ["2", "7418", "1487", "991", "944", "189", "126", "0"],
            ["3", "7427", "1478", "991", "944", "189", "126", "0"],
            ["4", "7424", "1481", "991", "944", "189", "126", "0"],
            ["5", "7414", "1491", "991", "944", "189", "126", "0"],
        ],
        widths=[1.4, 2.0, 1.8, 1.8, 2.2, 1.9, 1.9, 2.0],
    )

    add_heading(doc, "6. 图像预处理与特征工程", 1)
    add_para(doc, "图片已经进行了黑色背景统一、去噪和曝光标准化。程序首先利用黑色背景生成叶片 mask，再只在叶片区域计算特征。")
    add_table(
        doc,
        ["特征类别", "主要内容", "可能反映的生物学信息"],
        [
            ["颜色特征", "RGB / HSV / Lab 的均值、标准差、分位数、偏度、峰度等", "叶色深浅、绿度、黄化倾向"],
            ["植被指数", "ExG、ExR、ExGR、VARI、GLI、NGRDI、MGRVI、RGBVI 等", "可见光下的绿色强度和植被响应"],
            ["黄化比例", "黄色区域比例、绿色区域比例、暗色区域比例", "缺氮导致的黄化趋势"],
            ["形态特征", "面积、长宽比、圆形度、坚实度、轮廓数量", "叶片大小和形态状态"],
            ["纹理特征", "灰度统计、GLCM、LBP、边缘梯度", "叶面纹理、斑驳和局部不均匀性"],
        ],
        widths=[2.6, 6.0, 5.8],
    )
    add_note(
        doc,
        "重要假设",
        "mask 依赖黑色背景。若上传白背景、复杂田间背景或强反光图片，叶片分割可能错误，预测结果也会不可靠。",
        fill=LIGHT_GOLD,
    )

    add_heading(doc, "7. 模型路线", 1)
    add_heading(doc, "7.1 真实叶片氮浓度回归", 2)
    add_para(doc, "主任务是从单张玉米叶片图片预测连续的 Leaf nitrogen concentration。模型池包括 Ridge、BayesianRidge、RandomForest、ExtraTrees、GradientBoosting、HistGradientBoosting、tree_vote、hybrid_vote 以及校准五折集成。")
    add_code_block(doc, "输入：玉米叶片 RGB 图片\n输出：真实叶片氮浓度预测值，例如 1.37%")
    add_heading(doc, "7.2 真实氮浓度三档分类", 2)
    add_para(doc, "为了降低任务难度，项目进一步将真实叶片氮浓度按三分位数划分为低/中/高三档。当前阈值为：")
    add_code_block(doc, "低氮：Leaf nitrogen concentration < 1.205%\n中氮：1.205% ≤ Leaf nitrogen concentration < 1.442%\n高氮：Leaf nitrogen concentration ≥ 1.442%")
    add_para(doc, "该任务仍然以真实化学测定值为依据，符合项目主目标。")
    add_heading(doc, "7.3 0N/LN/HN 处理状态识别", 2)
    add_para(doc, "项目还做了一个辅助分类任务：判断图片来自 0N、LN、HN 哪个施氮处理组。该任务展示效果较好，但不能代表真实氮浓度预测。")

    add_heading(doc, "8. 实验结果", 1)
    add_heading(doc, "8.1 视角与植株位置对比", 2)
    add_table(
        doc,
        ["排名", "View", "Plant", "特征", "模型", "MAE", "RMSE", "R²"],
        [
            ["1", "R3", "PL1", "all", "Ridge", "0.186", "0.232", "0.205"],
            ["2", "R3", "PL2", "all", "Ridge", "0.193", "0.240", "0.129"],
            ["3", "R1", "PL2", "all", "Ridge", "0.193", "0.241", "0.142"],
            ["4", "V10", "PL1", "all", "Ridge", "0.202", "0.243", "0.088"],
        ],
        widths=[1.3, 1.6, 1.7, 2.0, 3.0, 1.6, 1.6, 1.6],
    )
    add_para(doc, "当前最稳的单图主线选择 R3 / PL1，原因是该视角和植株位置在叶片氮浓度任务中表现相对最好。")
    add_heading(doc, "8.2 真实氮浓度回归结果", 2)
    add_table(
        doc,
        ["模型/设置", "MAE", "RMSE", "R²", "说明"],
        [
            ["早期 all features 五折", "0.172", "0.228", "0.159", "初始固定测试五折结果"],
            ["enhanced all + hybrid_vote", "0.170", "0.224", "0.190", "增强特征和稳定模型池"],
            ["hybrid 五折集成", "0.169", "0.222", "0.201", "五折模型平均"],
            ["校准五折集成", "0.168", "0.221", "0.207", "当前 demo 默认回归模型"],
        ],
        widths=[4.5, 1.5, 1.6, 1.4, 5.4],
    )
    add_para(doc, "R²≈0.207 表示模型大约能解释 20.7% 的真实叶片氮浓度变异。这个结果说明 RGB 图像中确实有一部分与氮素相关的叶色和纹理信号，但不足以实现精确定量。")
    add_heading(doc, "8.3 真实氮浓度三档分类结果", 2)
    add_table(
        doc,
        ["任务", "定义", "Accuracy", "Balanced Accuracy", "Macro-F1"],
        [
            ["初始真实浓度三档", "真实 Leaf nitrogen concentration 三分位数", "0.483", "0.482", "0.477"],
            ["单 SVM 优化", "color_texture + F 检验前 60 特征 + RBF-SVM", "0.511", "0.508", "0.502"],
            ["SVM 集成优化", "验证集选择 top-4 SVM 硬投票集成", "0.521", "0.516", "0.513"],
        ],
        widths=[3.2, 6.3, 1.7, 2.4, 1.8],
    )
    add_para(doc, "真实浓度三档分类从 48.3% 提升到 52.1%，优于随机三分类的 33%，但仍只能作为粗略趋势筛查。")
    add_heading(doc, "8.4 处理状态识别结果", 2)
    add_table(
        doc,
        ["任务", "定义", "Accuracy", "Balanced Accuracy", "Macro-F1"],
        [["0N/LN/HN 处理状态识别", "将 0N/LN/HN 映射为低/中/高氮处理状态", "0.884", "0.880", "0.883"]],
        widths=[4.0, 6.4, 1.7, 2.4, 1.8],
    )
    add_note(
        doc,
        "必须区分 52% 和 88%",
        "52% 是真实叶片氮浓度低/中/高分类，更符合项目目标；88% 是 0N/LN/HN 处理状态识别，展示效果好，但不是精确氮浓度预测。",
        fill=LIGHT_GOLD,
    )
    add_heading(doc, "8.5 CNN 对照实验", 2)
    add_para(doc, "项目训练了 TinyCNN 作为图像端到端对照，但 R² 约为 0.04 - 0.09，低于传统机器学习。主要原因是独立生物学样本数量有限，CNN 从头训练不够稳定。")

    add_heading(doc, "9. 为什么真实氮浓度预测困难", 1)
    add_bullets(
        doc,
        [
            "RGB 图像只能反映外观颜色和纹理，无法直接观测叶片内部化学成分。",
            "真实氮浓度受到品种、生育状态、叶片位置、吸收效率、测定误差等多因素影响。",
            "叶片氮浓度范围较窄，许多样本之间差异很小，图片上难以区分。",
            "0N/LN/HN 处理之间的真实浓度存在重叠，高氮处理不一定每个样本都高，低氮处理也不一定都最低。",
            "图片数量较多，但真正独立的生物学分组约 1259 个，对复杂模型仍然有限。",
        ],
    )

    add_heading(doc, "10. Demo 与使用入口", 1)
    add_table(
        doc,
        ["入口文件", "用途", "说明"],
        [
            ["start_demo.bat", "轻量版真实氮浓度预测 demo", "展示连续氮浓度回归预测"],
            ["start_full_demo.bat", "完整项目工作台", "包含项目总览、预测、实验结果、方法解释和文件入口"],
            ["start_level_demo.bat", "高中低氮分类 demo", "同时展示真实浓度三档分类和 0N/LN/HN 处理状态识别"],
        ],
        widths=[4.0, 4.6, 5.8],
    )
    add_para(doc, "所有 demo 都依赖本地模型文件。使用时需要保持启动窗口打开，再在浏览器中访问对应 localhost 地址。")

    add_heading(doc, "11. 代码结构", 1)
    add_table(
        doc,
        ["文件/目录", "作用"],
        [
            ["corn_nitrogen_ai/metadata.py", "扫描图片、解析文件名、读取 Excel、匹配标签"],
            ["corn_nitrogen_ai/features.py", "叶片 mask、颜色/纹理/形态/植被指数特征提取"],
            ["corn_nitrogen_ai/splits.py", "生成无泄漏 train/val/test 划分"],
            ["corn_nitrogen_ai/train_ml.py", "传统机器学习回归训练"],
            ["corn_nitrogen_ai/run_split_folds.py", "固定五折训练与评估"],
            ["nitrogen_level_classifier.py", "高中低氮分类训练与预测"],
            ["optimize_true_nitrogen_levels.py", "真实浓度三档分类优化搜索"],
            ["ensemble_true_nitrogen_levels.py", "真实浓度三档 SVM 集成优化"],
            ["demo_app.py / full_demo_app.py / nitrogen_level_demo_app.py", "本地网页 demo"],
        ],
        widths=[5.2, 9.2],
    )

    add_heading(doc, "12. 当前结论", 1)
    add_para(doc, "本项目已经完成了从玉米叶片图片到 AI 预测 demo 的完整研究流程。当前结果可以用于课程项目展示和趋势筛查，但不能替代实验室化学测定。")
    add_table(
        doc,
        ["任务", "当前最好结果", "结论"],
        [
            ["真实氮浓度回归", "RMSE≈0.221，R²≈0.207", "能捕捉一部分趋势，但精确定量能力有限"],
            ["真实氮浓度三档分类", "Accuracy≈0.521，Macro-F1≈0.513", "优于随机，但仍是粗略等级判断"],
            ["0N/LN/HN 处理状态识别", "Accuracy≈0.884，Macro-F1≈0.883", "处理差异明显，但不能代表真实浓度预测"],
        ],
        widths=[4.0, 4.4, 6.0],
    )

    add_heading(doc, "13. 答辩推荐表述", 1)
    add_code_block(
        doc,
        "我们的项目目标是利用玉米叶片 RGB 图像预测真实叶片氮浓度。\n"
        "我们通过文件名解析和 Excel 表型数据匹配，建立了图片到真实氮浓度的监督学习数据集。\n"
        "为了避免数据泄漏，我们按 plot_id + rep + nitrogen 进行生物学分组划分，而不是随机打散图片。\n"
        "在真实氮浓度回归任务上，当前模型 R² 约为 0.207，说明 RGB 图像能捕捉一定氮素趋势，但精确定量仍然困难。\n"
        "进一步将真实氮浓度分为低/中/高三档后，优化后的分类准确率约为 52.1%，可以作为粗略趋势筛查。\n"
        "此外，0N/LN/HN 处理状态识别准确率约为 88.4%，说明不同施氮处理会造成明显外观差异，但它不能等同于真实氮浓度预测。\n"
        "因此，本项目定位为课程研究原型和趋势筛查工具，而不是替代实验室化学测定的成熟系统。"
    )

    add_heading(doc, "14. 后续改进方向", 1)
    add_numbered(
        doc,
        [
            "增加更多真实叶片氮浓度测定样本，尤其是跨年份、跨地点和跨拍摄条件的数据。",
            "引入多光谱或高光谱数据，例如 NDVI、NDRE 等更直接反映氮素状态的波段特征。",
            "加入图片质量检测，避免非黑色背景、强反光或 mask 明显错误的图片仍然输出结果。",
            "继续尝试 LightGBM / XGBoost 等表格模型；当前环境未安装相关依赖，因此暂未作为默认方案。",
            "使用 ImageNet 预训练模型提取图像特征，而不是从头训练小型 CNN。",
            "细化低/中/高三档的混淆矩阵分析，重点查看中氮与高氮、低氮与中氮之间的边界错误。",
        ],
    )

    add_heading(doc, "附录 A：核心命令", 1)
    add_code_block(
        doc,
        "python -B check_dataset.py\n"
        "python -B make_splits.py --n-folds 5 --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10 --group-col group_plot_rep_n --test-mode fixed --output-dir outputs/splits/leaf_nitrogen_concentration_75_15_10\n"
        "python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser\n"
        "python -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser\n"
        "python -B nitrogen_level_demo_app.py --host 127.0.0.1 --port 8772 --open-browser"
    )

    return doc


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    doc = build_doc()
    doc.save(OUT_PATH)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
