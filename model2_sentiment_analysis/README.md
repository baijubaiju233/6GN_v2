# Model 1: Transformer ABSA

这个目录现在使用的是 Transformer / BERT 风格的 Aspect-Based Sentiment Analysis 模型。

任务形式：

- 输入：`theme` + `review`
- 输出：该评论在该主题上的情感
- 标签：
  - `-1` 负面
  - `0` 中性或未体现明确正负
  - `1` 正面

## 模型说明

当前实现使用 Hugging Face `transformers`：

- tokenizer 编码输入为 `theme [SEP] review`
- 模型为 `AutoModelForSequenceClassification`
- 默认 backbone 是 `distilbert-base-uncased`
- 可以通过参数切换成其他 BERT / RoBERTa / DeBERTa 模型

这比前面的轻量线性模型更接近真正的 ABSA 微调流程。

## 训练

默认训练命令：

```powershell
python train_sentiment_model.py
```

示例：

```powershell
python train_sentiment_model.py --pretrained-model-name bert-base-uncased --epochs 3 --learning-rate 2e-5 --batch-size 16
```

默认会输出到：

- `artifacts/theme_sentiment_absa_bert`
- `artifacts/metrics.json`

## 预测

输入 CSV 至少需要：

- `review`
- `theme`

运行：

```powershell
python predict_sentiment.py --input your_input.csv --output artifacts/predictions.csv
```

输出会追加：

- `predicted_sentiment`
- `confidence`
- `prob_negative`
- `prob_neutral`
- `prob_positive`

## 依赖

这版代码依赖至少包括：

- `torch`
- `transformers`
- `numpy`

如果本地还没有这些包，需要先安装后再训练。
