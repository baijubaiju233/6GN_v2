import argparse
import json
from pathlib import Path

from sentiment_model import (
    ThemeSentimentABSA,
    ensure_parent,
    evaluate_model,
    load_rows,
    train_test_split_by_group,
)


BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Train a Transformer-based aspect sentiment model from theme_labels_long.csv."
    )
    parser.add_argument(
        "--data",
        default=str(BASE_DIR / "theme_labels_long.csv"),
        help="Path to the labeled training CSV.",
    )
    parser.add_argument(
        "--model-out",
        default=str(BASE_DIR / "artifacts" / "theme_sentiment_absa_bert"),
        help="Directory to write the trained model.",
    )
    parser.add_argument(
        "--metrics-out",
        default=str(BASE_DIR / "artifacts" / "metrics.json"),
        help="Path to write evaluation metrics.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the train/test split.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction of review_ids held out for evaluation.",
    )
    parser.add_argument(
        "--pretrained-model-name",
        # default="microsoft/deberta-v3-base",
        default="bert-base-uncased",
        help="Hugging Face model name or local Transformer checkpoint.",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=3.0,
        help="Number of Transformer fine-tuning epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
        help="Learning rate for Transformer fine-tuning.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Per-device batch size for training and evaluation.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum tokenized sequence length.",
    )
    args = parser.parse_args()

    rows = load_rows(args.data)
    train_rows, test_rows = train_test_split_by_group(
        rows, test_ratio=args.test_ratio, seed=args.seed
    )

    model = ThemeSentimentABSA(
        pretrained_model_name=args.pretrained_model_name,
        max_length=args.max_length,
        output_dir=args.model_out,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        seed=args.seed,
    )
    
    # 训练模型
    model.fit(train_rows, eval_rows=test_rows)
    
    # 评估模型 (此时内部已切换为高效的批量推理)
    metrics = evaluate_model(model, test_rows)
    
    # 补充超参数记录
    metrics["train_size"] = len(train_rows)
    metrics["test_size"] = len(test_rows)
    metrics["pretrained_model_name"] = model.pretrained_model_name
    metrics["max_length"] = model.max_length
    metrics["batch_size"] = model.batch_size
    metrics["num_train_epochs"] = model.num_train_epochs
    metrics["seed"] = args.seed

    ensure_parent(args.model_out)
    ensure_parent(args.metrics_out)
    
    # 保存最终模型及配置
    model.save(args.model_out)
    with open(args.metrics_out, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nSaved model to: {args.model_out}")
    print(f"Saved metrics to: {args.metrics_out}")


if __name__ == "__main__":
    main()