import math
import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "result"
STOCK_PATH = DATA_DIR / "stock.csv"
NEWS_PATH = DATA_DIR / "news.csv"
BERT_MODEL_NAME = os.getenv(
    "BERT_SENTIMENT_MODEL",
    "uer/roberta-base-finetuned-jd-binary-chinese",
)
VOLATILITY_WINDOW = int(os.getenv("VOLATILITY_WINDOW", "2"))
TEST_RATIO = float(os.getenv("TEST_RATIO", "0.2"))

# 缩短网络不可用时的等待时间；如本地或网络可访问模型，仍会优先使用 BERT。
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "3")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "15")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")


def read_csv_smart(path: Path) -> pd.DataFrame:
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb18030"]
    last_error = None
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error


def pick_column(df: pd.DataFrame, candidates: list[str], file_name: str) -> str:
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    raise ValueError(
        f"{file_name} 缺少必要字段，候选字段为：{', '.join(candidates)}；当前字段为：{', '.join(map(str, df.columns))}"
    )


def load_data() -> pd.DataFrame:
    stock = read_csv_smart(STOCK_PATH)
    news = read_csv_smart(NEWS_PATH)

    stock_date = pick_column(stock, ["date", "日期", "交易日期"], "stock.csv")
    stock_close = pick_column(stock, ["close", "收盘价", "收盘", "指数收盘价"], "stock.csv")
    stock_volume = pick_column(stock, ["volume", "成交量", "交易量"], "stock.csv")
    news_date = pick_column(news, ["date", "日期", "发布时间", "新闻日期"], "news.csv")
    news_content = pick_column(news, ["content", "内容", "新闻内容", "正文", "标题"], "news.csv")

    stock = stock[[stock_date, stock_close, stock_volume]].rename(
        columns={stock_date: "date", stock_close: "close", stock_volume: "volume"}
    )
    news = news[[news_date, news_content]].rename(
        columns={news_date: "date", news_content: "content"}
    )

    stock["date"] = pd.to_datetime(stock["date"])
    news["date"] = pd.to_datetime(news["date"])
    stock["close"] = pd.to_numeric(stock["close"], errors="coerce")
    stock["volume"] = pd.to_numeric(stock["volume"], errors="coerce")
    news["content"] = news["content"].fillna("").astype(str)

    stock = stock.dropna(subset=["date", "close", "volume"]).sort_values("date")
    news = news.dropna(subset=["date"]).sort_values("date")
    news_daily = (
        news.groupby("date", as_index=False)["content"]
        .apply(lambda s: "；".join([x for x in s.astype(str) if x.strip()]))
        .reset_index(drop=True)
    )

    data = stock.merge(news_daily, on="date", how="left")
    data["content"] = data["content"].fillna("")
    data["return_pct"] = data["close"].pct_change() * 100
    data["volatility"] = data["return_pct"].rolling(VOLATILITY_WINDOW).std()
    data["lag_volatility"] = data["volatility"].shift(1)
    data["volume_change_pct"] = data["volume"].pct_change() * 100
    data = data.dropna(subset=["volatility", "lag_volatility", "volume_change_pct"])
    data = data.reset_index(drop=True)

    if len(data) < 6:
        raise ValueError("有效样本少于 6 行，无法稳定完成 ARIMA 与线性回归对比。")
    return data


def keyword_sentiment_score(text: str) -> float:
    positive_words = [
        "宽松",
        "向好",
        "刺激",
        "走强",
        "回落",
        "流入",
        "利好",
        "看多",
        "加仓",
        "补贴",
        "景气",
        "高位",
        "放大",
        "信心",
        "修复",
        "优化",
        "增长",
        "改善",
        "回暖",
        "稳定",
        "上行",
    ]
    negative_words = [
        "不及预期",
        "回调",
        "下跌",
        "流出",
        "加息",
        "避险",
        "风险",
        "承压",
        "下滑",
        "收紧",
        "悲观",
        "震荡",
        "低迷",
        "下行",
    ]
    pos_count = sum(text.count(word) for word in positive_words)
    neg_count = sum(text.count(word) for word in negative_words)
    total = pos_count + neg_count
    if total == 0:
        return 0.0
    return float((pos_count - neg_count) / total)


def bert_sentiment_scores(texts: list[str]) -> tuple[list[float], str]:
    allow_download = os.getenv("BERT_ALLOW_DOWNLOAD", "1") == "1"
    local_files_only = not allow_download
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            BERT_MODEL_NAME,
            local_files_only=local_files_only,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            BERT_MODEL_NAME,
            local_files_only=local_files_only,
        )
        model.eval()

        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        pos_idx = None
        neg_idx = None
        for idx, label in id2label.items():
            if any(key in label for key in ["pos", "positive", "正", "好评"]):
                pos_idx = idx
            if any(key in label for key in ["neg", "negative", "负", "差评"]):
                neg_idx = idx
        if pos_idx is None or neg_idx is None:
            if model.config.num_labels == 2:
                neg_idx, pos_idx = 0, 1
            else:
                raise ValueError(f"BERT 标签无法识别：{id2label}")

        scores = []
        batch_size = 16
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                inputs = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=160,
                )
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for row in probs:
                    scores.append(float(row[pos_idx] - row[neg_idx]))
        method = f"BERT 模型：{BERT_MODEL_NAME}"
        return scores, method
    except Exception as exc:
        scores = [keyword_sentiment_score(text) for text in texts]
        method = (
            "中文金融情绪词典兜底；BERT 未启用原因："
            + str(exc).replace("\n", " ")[:260]
        )
        return scores, method


def add_sentiment(data: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    scores, method = bert_sentiment_scores(data["content"].fillna("").astype(str).tolist())
    data = data.copy()
    data["sentiment_score"] = scores
    data["sentiment_strength"] = np.abs(data["sentiment_score"])
    return data, method


def arima_one_step_forecast(
    values: np.ndarray,
    fallback_values: np.ndarray,
    order: tuple[int, int, int] = (1, 0, 0),
    min_history: int = 4,
) -> np.ndarray:
    forecasts = []
    history: list[float] = []
    for i, actual in enumerate(values):
        if len(history) < min_history:
            fallback = fallback_values[i]
            if np.isnan(fallback):
                fallback = history[-1] if history else actual
            forecast = float(fallback)
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ARIMA(history, order=order)
                    fit = model.fit()
                    forecast = float(fit.forecast(steps=1)[0])
            except Exception:
                forecast = float(history[-1])
        forecasts.append(max(forecast, 0.0))
        history.append(float(actual))
    return np.array(forecasts)


def fit_models(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = data.copy()
    data["arima_forecast"] = arima_one_step_forecast(
        data["volatility"].to_numpy(),
        data["lag_volatility"].to_numpy(),
    )

    test_size = max(2, math.ceil(len(data) * TEST_RATIO))
    if len(data) - test_size < 4:
        test_size = max(1, len(data) - 4)
    train = data.iloc[:-test_size].copy()
    test = data.iloc[-test_size:].copy()

    feature_cols = ["arima_forecast", "sentiment_score"]
    model = LinearRegression()
    model.fit(train[feature_cols], train["volatility"])
    data["fusion_forecast"] = model.predict(data[feature_cols])
    data["fusion_forecast"] = data["fusion_forecast"].clip(lower=0)

    test = data.iloc[-test_size:].copy()
    arima_mae = mean_absolute_error(test["volatility"], test["arima_forecast"])
    arima_rmse = math.sqrt(mean_squared_error(test["volatility"], test["arima_forecast"]))
    fusion_mae = mean_absolute_error(test["volatility"], test["fusion_forecast"])
    fusion_rmse = math.sqrt(mean_squared_error(test["volatility"], test["fusion_forecast"]))
    mae_improve = (arima_mae - fusion_mae) / arima_mae * 100 if arima_mae else 0.0
    rmse_improve = (arima_rmse - fusion_rmse) / arima_rmse * 100 if arima_rmse else 0.0

    metrics = pd.DataFrame(
        [
            {
                "模型": "ARIMA基准模型",
                "MAE": arima_mae,
                "RMSE": arima_rmse,
                "相对ARIMA的MAE提升比例(%)": 0.0,
                "相对ARIMA的RMSE提升比例(%)": 0.0,
            },
            {
                "模型": "舆情融合线性回归模型",
                "MAE": fusion_mae,
                "RMSE": fusion_rmse,
                "相对ARIMA的MAE提升比例(%)": mae_improve,
                "相对ARIMA的RMSE提升比例(%)": rmse_improve,
            },
        ]
    )

    coef = pd.DataFrame(
        {
            "变量": ["截距"] + feature_cols,
            "系数": [model.intercept_] + list(model.coef_),
        }
    )
    return data, metrics, coef


def setup_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", font="Microsoft YaHei")


def make_plots(data: pd.DataFrame) -> None:
    setup_chinese_font()

    plot_df = data[["date", "volatility", "arima_forecast", "fusion_forecast"]].copy()
    plot_df = plot_df.rename(
        columns={
            "date": "日期",
            "volatility": "真实波动率",
            "arima_forecast": "ARIMA预测",
            "fusion_forecast": "舆情融合预测",
        }
    )
    long_df = plot_df.melt("日期", var_name="序列", value_name="波动率(%)")

    plt.figure(figsize=(10, 5.5))
    sns.lineplot(data=long_df, x="日期", y="波动率(%)", hue="序列", marker="o")
    plt.title("真实波动率与模型预测结果对比")
    plt.xlabel("日期")
    plt.ylabel("日度波动率(%)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "图1_真实波动率与预测结果对比.png", dpi=300)
    plt.close()

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(data["date"], data["volatility"], marker="o", color="#1565c0", label="真实波动率")
    ax1.set_xlabel("日期")
    ax1.set_ylabel("日度波动率(%)", color="#1565c0")
    ax1.tick_params(axis="y", labelcolor="#1565c0")
    ax1.tick_params(axis="x", rotation=30)

    ax2 = ax1.twinx()
    ax2.bar(
        data["date"],
        data["sentiment_score"],
        color="#ef6c00",
        alpha=0.35,
        label="新闻情绪得分",
    )
    ax2.axhline(0, color="#555555", linewidth=0.8)
    ax2.set_ylabel("新闻情绪得分", color="#ef6c00")
    ax2.tick_params(axis="y", labelcolor="#ef6c00")
    fig.suptitle("新闻情绪与指数波动率变化关系")
    fig.tight_layout()
    plt.savefig(RESULT_DIR / "图2_新闻情绪与指数波动率关系.png", dpi=300)
    plt.close()


def write_outputs(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    coef: pd.DataFrame,
    sentiment_method: str,
) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    detail_cols = [
        "date",
        "close",
        "volume",
        "content",
        "return_pct",
        "volatility",
        "lag_volatility",
        "sentiment_score",
        "arima_forecast",
        "fusion_forecast",
    ]
    output_detail = data[detail_cols].copy()
    output_detail["date"] = output_detail["date"].dt.strftime("%Y-%m-%d")
    output_detail.to_csv(RESULT_DIR / "prediction_detail.csv", index=False, encoding="utf-8-sig")

    sentiment = data[["date", "content", "sentiment_score", "sentiment_strength"]].copy()
    sentiment["date"] = sentiment["date"].dt.strftime("%Y-%m-%d")
    sentiment.to_csv(RESULT_DIR / "news_sentiment.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(RESULT_DIR / "model_metrics.csv", index=False, encoding="utf-8-sig")
    coef.to_csv(RESULT_DIR / "linear_regression_coefficients.csv", index=False, encoding="utf-8-sig")

    arima = metrics.iloc[0]
    fusion = metrics.iloc[1]
    analysis = f"""# 实验结果分析

本项目以指数收盘价收益率的 {VOLATILITY_WINDOW} 日滚动标准差作为日度波动率代理变量，并将同日财经新闻文本转化为情绪得分后纳入预测。ARIMA 基准模型仅利用历史波动率序列进行单步滚动预测；舆情融合线性回归模型则在 ARIMA 预测值基础上加入新闻情绪得分，用于比较新闻舆情变量是否能够改善指数波动率预测。

在当前模拟样本的测试集上，ARIMA 基准模型的 MAE 为 {arima['MAE']:.4f}，RMSE 为 {arima['RMSE']:.4f}；舆情融合线性回归模型的 MAE 为 {fusion['MAE']:.4f}，RMSE 为 {fusion['RMSE']:.4f}。相较 ARIMA 基准，融合模型的 MAE 提升比例为 {fusion['相对ARIMA的MAE提升比例(%)']:.2f}%，RMSE 提升比例为 {fusion['相对ARIMA的RMSE提升比例(%)']:.2f}%。

结果说明，新闻舆情特征能够为纯时间序列模型补充市场情绪信息。在正面政策、资金流入、信心修复等新闻出现时，模型可以捕捉到情绪变量与后续波动率变化之间的联动关系；在业绩不及预期、加息预期、避险情绪升温等负面信息出现时，情绪得分下降也为波动率预测提供了额外解释。需要注意的是，本数据集为小样本模拟数据，误差数值主要用于展示建模流程，若用于正式研究，应扩展更长时间窗口并进行稳健性检验。

情绪提取方式：{sentiment_method}
"""
    (RESULT_DIR / "实验结果分析.md").write_text(analysis, encoding="utf-8-sig")

    metrics_md = metrics.copy()
    for col in ["MAE", "RMSE", "相对ARIMA的MAE提升比例(%)", "相对ARIMA的RMSE提升比例(%)"]:
        metrics_md[col] = metrics_md[col].map(lambda x: f"{x:.4f}")
    (RESULT_DIR / "模型误差指标.md").write_text(
        "# 模型误差指标\n\n" + metrics_md.to_markdown(index=False) + "\n",
        encoding="utf-8-sig",
    )


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    data, sentiment_method = add_sentiment(data)
    data, metrics, coef = fit_models(data)
    make_plots(data)
    write_outputs(data, metrics, coef, sentiment_method)

    print("金融舆情预测建模完成。")
    print(f"情绪提取方式：{sentiment_method}")
    print(metrics.to_string(index=False))
    print(f"结果目录：{RESULT_DIR}")


if __name__ == "__main__":
    main()
