import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

RAW_COLUMNS = [
    "game_name",
    "appid",
    "recommended",
    "review",
    "votes_up",
    "votes_funny",
    "weighted_vote_score",
]

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    default_input = default_root / "steam_comment" / "merged_reviews_shuffled.csv"
    default_output = Path(__file__).resolve().parent / "results"

    parser = argparse.ArgumentParser(
        description="Weak-clean Steam reviews for topic and aspect analysis."
    )
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--min-tokens", type=int, default=5, help="Minimum token count after cleaning.")
    parser.add_argument("--max-tokens", type=int, default=256, help="Maximum token count after cleaning.")
    parser.add_argument("--max-reviews-per-app", type=int, default=1500)
    parser.add_argument("--min-reviews-for-capping", type=int, default=3000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--disable-dedup",
        action="store_true",
        help="Keep duplicate reviews instead of removing exact duplicates.",
    )
    return parser.parse_args()


def validate_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {col: col.strip() for col in df.columns}
    df = df.rename(columns=rename_map)
    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required raw columns: {missing}")
    return df[RAW_COLUMNS].copy()


def normalize_recommended(value) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "positive", "pos", "recommended", "true"}:
            return 1
        if text in {"-1", "0", "negative", "neg", "not recommended", "false"}:
            return -1
    try:
        numeric = float(value)
        return 1 if numeric > 0 else -1
    except (TypeError, ValueError):
        return None


def weak_clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = html.unescape(text)
    text = text.lower()
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = URL_PATTERN.sub(" ", text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def dedup_key(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def clean_chunk(df: pd.DataFrame, min_tokens: int, max_tokens: int, disable_dedup: bool) -> pd.DataFrame:
    df = validate_columns(df)
    df = df.dropna(subset=["game_name", "appid", "recommended", "review"])

    df["appid"] = pd.to_numeric(df["appid"], errors="coerce")
    df["votes_up"] = pd.to_numeric(df["votes_up"], errors="coerce").fillna(0).astype("int64")
    df["votes_funny"] = pd.to_numeric(df["votes_funny"], errors="coerce").fillna(0).astype("int64")
    df["weighted_vote_score"] = pd.to_numeric(df["weighted_vote_score"], errors="coerce")
    df["_recommended_binary"] = df["recommended"].apply(normalize_recommended)

    df = df.dropna(subset=["appid", "_recommended_binary"])
    df["appid"] = df["appid"].astype("int64")
    df["_recommended_binary"] = df["_recommended_binary"].astype("int8")
    df["game_name"] = df["game_name"].astype(str).str.strip()
    df["review"] = df["review"].astype(str)

    df["review"] = [weak_clean_text(text) for text in df["review"]]
    df = df[df["review"] != ""]

    token_counts = df["review"].str.split().str.len()
    valid_length = (token_counts >= min_tokens) & (token_counts <= max_tokens)
    df = df[valid_length].copy()

    df["votes_up"] = df["votes_up"].clip(lower=0)
    df["votes_funny"] = df["votes_funny"].clip(lower=0)
    df["_helpful_flag"] = (df["votes_up"] > 0).astype("int8")
    df["_review_length"] = token_counts[valid_length].astype("int16")

    if not disable_dedup:
        df["review_dedup_key"] = [dedup_key(text) for text in df["review"]]
        df = df.drop_duplicates(subset=["review_dedup_key"])

    return df.reset_index(drop=True)


def drop_internal_columns(df: pd.DataFrame) -> pd.DataFrame:
    internal_columns = ["review_dedup_key", "_recommended_binary", "_helpful_flag", "_review_length"]
    existing = [column for column in internal_columns if column in df.columns]
    if existing:
        df = df.drop(columns=existing)
    return df


def stratified_reduce(
    cleaned_path: Path,
    output_path: Path,
    app_summary_path: Path,
    max_reviews: int,
    min_reviews: int,
    seed: int,
) -> dict:
    df = pd.read_csv(cleaned_path)
    if df.empty:
        return {"cleaned_rows": 0, "reduced_rows": 0, "app_count": 0}

    df["_recommended_binary"] = df["recommended"].apply(normalize_recommended)
    df["_helpful_flag"] = (pd.to_numeric(df["votes_up"], errors="coerce").fillna(0) > 0).astype("int8")

    reduced_parts = []
    summary_rows = []

    for (appid, game_name), group in df.groupby(["appid", "game_name"], sort=False):
        group = group.sample(frac=1, random_state=seed)
        strata = group.groupby(["_recommended_binary", "_helpful_flag"], group_keys=False)

        if len(group) > min_reviews:
            sampled = []
            for _, part in strata:
                take = max(1, round(len(part) / len(group) * max_reviews))
                take = min(take, len(part))
                sampled.append(part.sample(n=take, random_state=seed))
            reduced_group = pd.concat(sampled, ignore_index=True)
            if len(reduced_group) > max_reviews:
                reduced_group = reduced_group.sample(n=max_reviews, random_state=seed)
        else:
            reduced_group = group

        reduced_parts.append(reduced_group)
        summary_rows.append(
            {
                "appid": appid,
                "game_name": game_name,
                "clean_reviews": len(group),
                "reduced_reviews": len(reduced_group),
                "positive_ratio": (group["_recommended_binary"] == 1).mean(),
                "helpful_ratio": (group["_helpful_flag"] == 1).mean(),
            }
        )

    reduced_df = (
        pd.concat(reduced_parts, ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    reduced_df.to_csv(output_path, index=False)

    app_summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["clean_reviews", "appid"], ascending=[False, True]
    )
    app_summary_df.to_csv(app_summary_path, index=False)

    return {
        "cleaned_rows": len(df),
        "reduced_rows": len(reduced_df),
        "app_count": len(app_summary_df),
    }


def preprocess_dataset(args: argparse.Namespace) -> dict:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = args.output_dir / "cleaned_reviews.csv"
    reduced_path = args.output_dir / "reduced_reviews.csv"
    app_summary_path = args.output_dir / "app_summary.csv"
    report_path = args.output_dir / "preprocessing_report.json"

    for path in [cleaned_path, reduced_path, app_summary_path]:
        if path.exists():
            path.unlink()

    total_rows = 0
    kept_rows = 0
    processed_chunks = 0
    write_header = True
    seen_hashes = set()

    try:
        reader = pd.read_csv(args.input, chunksize=args.chunksize, low_memory=False, engine="pyarrow")
    except Exception:
        reader = pd.read_csv(args.input, chunksize=args.chunksize, low_memory=False)

    for chunk in reader:
        if args.max_chunks is not None and processed_chunks >= args.max_chunks:
            break

        processed_chunks += 1
        total_rows += len(chunk)

        cleaned = clean_chunk(chunk, args.min_tokens, args.max_tokens, args.disable_dedup)
        if cleaned.empty:
            continue

        if not args.disable_dedup:
            text_hash = pd.util.hash_pandas_object(
                cleaned[["review_dedup_key"]],
                index=False,
            )
            mask = ~text_hash.isin(seen_hashes)
            cleaned = cleaned[mask].copy()
            seen_hashes.update(text_hash[mask].tolist())

        cleaned = drop_internal_columns(cleaned)
        kept_rows += len(cleaned)
        cleaned.to_csv(cleaned_path, mode="a", header=write_header, index=False)
        write_header = False
        print(
            f"[Chunk {processed_chunks}] Raw: {len(chunk)}, "
            f"Kept: {len(cleaned)}, Total Kept: {kept_rows}"
        )

    reduction_stats = stratified_reduce(
        cleaned_path=cleaned_path,
        output_path=reduced_path,
        app_summary_path=app_summary_path,
        max_reviews=args.max_reviews_per_app,
        min_reviews=args.min_reviews_for_capping,
        seed=args.random_state,
    )

    report = {
        "input_path": str(args.input),
        "output_dir": str(args.output_dir),
        "processed_chunks": processed_chunks,
        "raw_rows_seen": total_rows,
        "cleaned_rows_written": kept_rows,
        "outputs": {
            "cleaned": str(cleaned_path),
            "reduced": str(reduced_path),
            "app_summary": str(app_summary_path),
        },
        "stats": reduction_stats,
        "preserved_raw_columns": RAW_COLUMNS,
        "derived_columns": [],
        "dedup_enabled": not args.disable_dedup,
    }
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    args = parse_args()
    preprocess_dataset(args)
    print("Processing complete! Statistics saved.")


if __name__ == "__main__":
    main()
