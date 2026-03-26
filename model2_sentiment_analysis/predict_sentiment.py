import argparse
import csv
from pathlib import Path

from sentiment_model import ThemeSentimentABSA, ensure_parent

BASE_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Predict aspect-level sentiment with a Transformer ABSA model."
    )
    parser.add_argument(
        "--model",
        default=str(BASE_DIR / "artifacts" / "theme_sentiment_absa_bert"),
        help="Path to a trained model bundle, its parent folder, or a file inside it.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="CSV containing at least review and theme columns.",
    )
    parser.add_argument(
        "--output",
        default=str(BASE_DIR / "artifacts" / "predictions.csv"),
        help="Where to write predictions.",
    )
    args = parser.parse_args()

    model = ThemeSentimentABSA.load(args.model)

    with open(args.input, "r", encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src)
        if not reader.fieldnames or "review" not in reader.fieldnames or "theme" not in reader.fieldnames:
            raise ValueError("Input CSV must contain review and theme columns.")

        rows = list(reader)

    ensure_parent(args.output)
    fieldnames = list(rows[0].keys()) if rows else ["review", "theme"]
    extra_fields = [
        "predicted_sentiment",
        "confidence",
        "prob_negative",
        "prob_neutral",
        "prob_positive",
    ]
    for field in extra_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    with open(args.output, "w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            label, confidence, probabilities = model.predict_with_confidence(
                row["review"], row["theme"]
            )
            row["predicted_sentiment"] = label
            row["confidence"] = f"{confidence:.6f}"
            row["prob_negative"] = f"{probabilities['-1']:.6f}"
            row["prob_neutral"] = f"{probabilities['0']:.6f}"
            row["prob_positive"] = f"{probabilities['1']:.6f}"
            writer.writerow(row)

    print(f"Scored {len(rows)} rows.")
    print(f"Saved predictions to: {args.output}")


if __name__ == "__main__":
    main()
