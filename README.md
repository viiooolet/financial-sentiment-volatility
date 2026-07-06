# Python金融舆情预测建模项目

本项目使用模拟行情数据 `stock.csv` 与财经新闻数据 `news.csv`，完成新闻情绪提取、ARIMA 基准模型、舆情融合线性回归模型对比，并自动输出误差指标、预测明细、可视化图表和实验结果分析文字。

## 目录结构

```text
data/
  stock.csv                 行情数据，至少包含 date、close、volume
  news.csv                  财经新闻数据，至少包含 date、content
code/
  analyze_sentiment_volatility.py
  requirements.txt
result/
  model_metrics.csv
  prediction_detail.csv
  news_sentiment.csv
  linear_regression_coefficients.csv
  图1_真实波动率与预测结果对比.png
  图2_新闻情绪与指数波动率关系.png
  模型误差指标.md
  实验结果分析.md
  Python金融舆情预测建模实验报告.docx
```

## 环境安装

建议使用 Python 3.10 及以上版本。Windows 命令行进入项目根目录后执行：

```powershell
cd /d D:\AAAA企业\六月\Cc
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r code\requirements.txt
```

也可以直接批量安装依赖：

```powershell
python -m pip install pandas numpy matplotlib seaborn statsmodels transformers torch scikit-learn tabulate
```

## 运行步骤

```powershell
cd /d D:\AAAA企业\六月\Cc
python code\analyze_sentiment_volatility.py
```

运行后，所有结果会自动保存到 `result/` 目录。

若需要重新生成 Word 实验报告，可执行：

```powershell
python code\generate_report_docx.py
```

## BERT情绪提取说明

程序默认优先调用 HuggingFace 上的中文情绪 BERT 模型：

```text
uer/roberta-base-finetuned-jd-binary-chinese
```

该模型为公开模型，不使用付费接口。若本机无法连接 HuggingFace，或模型尚未缓存，程序会自动切换为中文金融情绪词典兜底方案，保证项目在 Windows 本地仍可直接运行。若希望强制只使用本地已缓存模型，可执行：

```powershell
$env:BERT_ALLOW_DOWNLOAD="0"
python code\analyze_sentiment_volatility.py
```

若希望替换为其他中文 BERT 情绪模型，可执行：

```powershell
$env:BERT_SENTIMENT_MODEL="你的模型名称或本地模型路径"
python code\analyze_sentiment_volatility.py
```

## 输出解释

- `model_metrics.csv`：ARIMA 基准模型与舆情融合线性回归模型的 MAE、RMSE 和精度提升比例。
- `prediction_detail.csv`：每个交易日的真实波动率、ARIMA 预测值、舆情融合预测值和新闻情绪得分。
- `news_sentiment.csv`：新闻文本及对应情绪得分。
- `图1_真实波动率与预测结果对比.png`：真实波动率与两类模型预测结果对比。
- `图2_新闻情绪与指数波动率关系.png`：新闻情绪得分与指数波动率的关系。
- `实验结果分析.md`：可直接用于报告的中文实验结果分析文字。
- `Python金融舆情预测建模实验报告.docx`：整理好的 Word 版中文实验报告。

## 方法说明

项目以收盘价收益率的 2 日滚动标准差作为日度指数波动率代理变量。ARIMA 模型使用历史波动率序列进行单步滚动预测；舆情融合线性回归模型使用 `ARIMA预测值 + 新闻情绪得分` 作为解释变量，比较加入新闻舆情后对预测误差的改善程度。

如需调整波动率窗口，可在运行前设置环境变量：

```powershell
$env:VOLATILITY_WINDOW="3"
python code\analyze_sentiment_volatility.py
```

默认采用时间序列顺序切分，约 80% 样本训练、20% 样本测试。若需调整测试集比例，可执行：

```powershell
$env:TEST_RATIO="0.3"
python code\analyze_sentiment_volatility.py
```

当前数据为小样本模拟数据，输出指标适合用于课程、报告或流程演示。正式研究建议扩充样本区间、增加新闻来源，并加入更多稳健性检验。
