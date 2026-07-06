from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "result"
REPORT_PATH = RESULT_DIR / "Python金融舆情预测建模实验报告.docx"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(10.5)


def add_table(document: Document, df: pd.DataFrame) -> None:
    table = document.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    header_cells = table.rows[0].cells
    for idx, col in enumerate(df.columns):
        set_cell_text(header_cells[idx], str(col), bold=True)
        set_cell_shading(header_cells[idx], "D9EAF7")

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, col in enumerate(df.columns):
            set_cell_text(cells[idx], str(row[col]))


def add_heading(document: Document, text: str, level: int = 1) -> None:
    heading = document.add_heading(text, level=level)
    for run in heading.runs:
        run.font.name = "黑体"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        run.font.color.rgb = RGBColor(0, 0, 0)


def add_paragraph(document: Document, text: str, first_line: bool = True) -> None:
    paragraph = document.add_paragraph()
    if first_line:
        paragraph.paragraph_format.first_line_indent = Pt(21)
    paragraph.paragraph_format.line_spacing = 1.25
    run = paragraph.add_run(text)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(10.5)


def setup_document_style(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.8)

    normal = document.styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)


def format_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    formatted = metrics.copy()
    for col in ["MAE", "RMSE"]:
        formatted[col] = formatted[col].astype(float).map(lambda x: f"{x:.4f}")
    for col in ["相对ARIMA的MAE提升比例(%)", "相对ARIMA的RMSE提升比例(%)"]:
        formatted[col] = formatted[col].astype(float).map(lambda x: f"{x:.2f}%")
    return formatted


def main() -> None:
    stock = pd.read_csv(DATA_DIR / "stock.csv")
    news = pd.read_csv(DATA_DIR / "news.csv")
    metrics = pd.read_csv(RESULT_DIR / "model_metrics.csv")
    coef = pd.read_csv(RESULT_DIR / "linear_regression_coefficients.csv")
    detail = pd.read_csv(RESULT_DIR / "prediction_detail.csv")
    analysis = (RESULT_DIR / "实验结果分析.md").read_text(encoding="utf-8-sig")
    analysis = analysis.replace("# 实验结果分析", "").strip()

    document = Document()
    setup_document_style(document)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run("Python金融舆情预测建模实验报告")
    title_run.bold = True
    title_run.font.name = "黑体"
    title_run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    title_run.font.size = Pt(18)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run("BERT情绪提取、ARIMA基准模型与舆情融合线性回归模型对比")
    subtitle_run.font.name = "宋体"
    subtitle_run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    subtitle_run.font.size = Pt(11)

    add_heading(document, "一、项目概述", 1)
    add_paragraph(
        document,
        "本项目围绕金融市场舆情与指数波动率预测展开，使用模拟行情数据 stock.csv 和财经新闻数据 news.csv，构建从新闻情绪提取到波动率预测评估的完整 Python 分析流程。项目目录严格划分为 data、code、result 三层，便于复现和交付。",
    )

    add_heading(document, "二、数据说明", 1)
    add_paragraph(
        document,
        f"行情数据包含 {len(stock)} 条记录，主要字段包括 date、close、volume；新闻数据包含 {len(news)} 条记录，主要字段包括 date、content。两份数据按日期对齐后，用于构建新闻情绪变量和指数波动率预测变量。",
    )
    sample = stock.head(5).copy()
    sample.columns = ["日期", "收盘价", "成交量"]
    add_table(document, sample)

    add_heading(document, "三、变量构造与模型方法", 1)
    add_paragraph(
        document,
        "波动率变量采用指数收盘价收益率的 2 日滚动标准差表示。该口径适合当前小样本模拟数据，既保留了短期市场波动信息，也减少了单日绝对收益率带来的偶然噪声。",
    )
    add_paragraph(
        document,
        "新闻情绪提取部分在代码中优先调用公开中文 BERT 情绪模型 uer/roberta-base-finetuned-jd-binary-chinese。若本机无法联网下载模型或本地无缓存，程序会自动切换为中文金融情绪词典兜底方案，从而保证 Windows 本地可直接运行。",
    )
    add_paragraph(
        document,
        "预测模型包括两类：第一类为 ARIMA 基准模型，仅依据历史波动率序列进行单步滚动预测；第二类为舆情融合线性回归模型，以 ARIMA 预测值和新闻情绪得分为解释变量，预测指数日度波动率。",
    )

    add_heading(document, "四、模型结果", 1)
    add_paragraph(document, "表 1 展示了 ARIMA 基准模型与舆情融合线性回归模型在测试集上的误差表现。")
    add_table(document, format_metrics(metrics))

    coef_show = coef.copy()
    coef_show["系数"] = coef_show["系数"].astype(float).map(lambda x: f"{x:.4f}")
    add_paragraph(document, "表 2 展示了舆情融合线性回归模型的主要回归系数。")
    add_table(document, coef_show)

    add_heading(document, "五、可视化结果", 1)
    add_paragraph(document, "图 1 对比了真实波动率、ARIMA 预测结果与舆情融合预测结果。")
    document.add_picture(str(RESULT_DIR / "图1_真实波动率与预测结果对比.png"), width=Cm(15.5))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption1 = document.add_paragraph("图 1 真实波动率与模型预测结果对比")
    caption1.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_paragraph(document, "图 2 展示了新闻情绪得分与指数波动率变化之间的对应关系。")
    document.add_picture(str(RESULT_DIR / "图2_新闻情绪与指数波动率关系.png"), width=Cm(15.5))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption2 = document.add_paragraph("图 2 新闻情绪与指数波动率变化关系")
    caption2.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading(document, "六、实验结果分析", 1)
    for paragraph in analysis.split("\n\n"):
        text = paragraph.strip()
        if text:
            add_paragraph(document, text)

    add_heading(document, "七、运行与复现说明", 1)
    add_paragraph(
        document,
        "Windows 本地运行时，先进入项目根目录，执行 python -m pip install -r code\\requirements.txt 批量安装依赖，然后执行 python code\\analyze_sentiment_volatility.py 生成全部结果。若需重新生成本 Word 报告，可执行 python code\\generate_report_docx.py。",
    )
    add_paragraph(
        document,
        "项目不使用付费接口，所有代码和结果文件均已整理在公开 GitHub 仓库中，仓库地址为 https://github.com/viiooolet/financial-sentiment-volatility。",
    )

    add_heading(document, "附录：预测明细节选", 1)
    detail_show = detail[["date", "volatility", "sentiment_score", "arima_forecast", "fusion_forecast"]].head(8).copy()
    detail_show.columns = ["日期", "真实波动率", "新闻情绪得分", "ARIMA预测", "舆情融合预测"]
    for col in ["真实波动率", "新闻情绪得分", "ARIMA预测", "舆情融合预测"]:
        detail_show[col] = detail_show[col].astype(float).map(lambda x: f"{x:.4f}")
    add_table(document, detail_show)

    document.save(REPORT_PATH)
    print(f"Word实验报告已生成：{REPORT_PATH}")


if __name__ == "__main__":
    main()
