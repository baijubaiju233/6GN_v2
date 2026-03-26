import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI

INPUT_BASE_COLUMNS = [
    "game_name",
    "appid",
    "recommended",
    "review",
    "votes_up",
    "votes_funny",
    "weighted_vote_score",
]

THEME_DEFINITIONS = {
    "optimization": (
        "Performance, fps drops, stutter, lag, crashes, bugs, loading speed, "
        "server stability, compatibility, technical quality."
    ),
    "story": (
        "Narrative, plot, ending, pacing, dialogue, characters, writing, "
        "worldbuilding, storytelling quality."
    ),
    "art_music": (
        "Graphics, art style, visuals, animation, soundtrack, music, sound design, "
        "voice acting, audiovisual presentation."
    ),
    "gameplay": (
        "Combat, controls, mechanics, core loop, level design, balance, challenge, "
        "systems, game feel, replayable mechanics."
    ),
    "emotional_value": (
        "Fun, excitement, immersion, satisfaction, comfort, attachment, tension, "
        "emotional payoff, memorable feelings during play."
    ),
    "innovation": (
        "Fresh ideas, novelty, unique design, unusual mechanics, creative direction, "
        "originality compared with other games."
    ),
}

SYSTEM_PROMPT = """You are a careful game-review topic annotator.

Task:
For each review, identify which of the allowed themes are clearly mentioned and assign a sentiment value for each hit.

Rules:
1. Use only the allowed themes.
2. A review may hit multiple themes.
3. Do not infer weak or vague themes unless there is clear evidence in the review.
4. Output JSON only.
5. If no theme is clearly mentioned, return an empty list for that review.
6. For each hit, assign sentiment as one of: -1, 0, 1.
7. Sentiment meaning:
   - -1 = negative on this theme
   - 0 = mixed, neutral, or unclear on this theme
   - 1 = positive on this theme
8. Do not wrap the JSON in markdown fences.
9. Do not include explanations, comments, or trailing text before or after the JSON.
"""


@dataclass
class ReviewItem:
    review_id: int
    review_text: str
    row_data: dict[str, Any]


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    default_input = default_root / "preprocessing" / "results" / "reduced_reviews.csv"
    default_output_dir = Path(__file__).resolve().parent / "results"

    parser = argparse.ArgumentParser(
        description="Use an LLM to weak-label game review themes in long-table format."
    )
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    parser.add_argument("--model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the last completed batch recorded in the checkpoint file.",
    )
    return parser.parse_args()


def build_theme_block() -> str:
    lines = []
    for name, description in THEME_DEFINITIONS.items():
        lines.append(f"- {name}: {description}")
    return "\n".join(lines)


def normalize_input_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={column: column.strip() for column in df.columns})
    missing = [column for column in INPUT_BASE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Input file does not match the expected reduced review schema. "
            f"Missing columns: {missing}"
        )
    return df


def load_reviews(input_path: Path, start_row: int, max_rows: int | None) -> tuple[list[ReviewItem], list[str]]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = normalize_input_dataframe(pd.read_csv(input_path))
    original_columns = df.columns.tolist()

    if start_row:
        df = df.iloc[start_row:]
    if max_rows is not None:
        df = df.iloc[:max_rows]

    records = df.to_dict(orient="records")
    reviews: list[ReviewItem] = []
    for row_id, row_dict in enumerate(records, start=start_row):
        reviews.append(
            ReviewItem(
                review_id=row_id,
                review_text=str(row_dict["review"]),
                row_data={
                    **row_dict,
                    "review_id": row_id,
                },
            )
        )
    return reviews, original_columns


def build_user_prompt(items: list[ReviewItem]) -> str:
    payload = []
    for item in items:
        payload.append(
            {
                "review_id": item.review_id,
                "game_name": str(item.row_data["game_name"]),
                "review": item.review_text,
            }
        )

    schema_hint = {
        "items": [
            {
                "review_id": 0,
                "themes": [
                    {
                "theme": "optimization",
                "sentiment": 1,
                "confidence": 0.0,
                "evidence": "short quote or phrase from the review",
                    },
                ],
            }
        ]
    }

    return (
        "Allowed themes:\n"
        f"{build_theme_block()}\n\n"
        "Return JSON that matches this shape exactly:\n"
        f"{json.dumps(schema_hint, ensure_ascii=False, indent=2)}\n\n"
        "Requirements:\n"
        "- themes must only contain allowed theme names.\n"
        "- sentiment must be exactly one of -1, 0, 1.\n"
        "- confidence must be between 0 and 1.\n"
        "- evidence should be short and directly supported by the review.\n"
        "- if no theme is clearly mentioned, use an empty list for themes.\n\n"
        "Reviews to label:\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def parse_json_text(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if "\n" in text:
            text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def label_batch(
    client: OpenAI,
    model: str,
    items: list[ReviewItem],
    max_retries: int,
) -> dict[str, Any]:
    last_error: Exception | None = None
    last_response_text = ""

    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(items)},
                ],
            )
            last_response_text = response.output_text
            return parse_json_text(last_response_text)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == max_retries:
                break
            time.sleep(min(2 * attempt, 8))

    if isinstance(last_error, json.JSONDecodeError) and len(items) > 1:
        midpoint = len(items) // 2
        print(
            f"JSON parse failed for batch size {len(items)}. "
            f"Splitting into {midpoint} and {len(items) - midpoint} and retrying."
        )
        first_result = label_batch(
            client=client,
            model=model,
            items=items[:midpoint],
            max_retries=max_retries,
        )
        second_result = label_batch(
            client=client,
            model=model,
            items=items[midpoint:],
            max_retries=max_retries,
        )
        return {
            "items": first_result.get("items", []) + second_result.get("items", []),
        }

    if last_response_text:
        preview = last_response_text[:500].replace("\n", "\\n")
        raise RuntimeError(
            f"Failed to label batch after {max_retries} attempts: {last_error}. "
            f"Last response preview: {preview}"
        ) from last_error

    raise RuntimeError(f"Failed to label batch after {max_retries} attempts: {last_error}") from last_error


def normalize_hits(result: dict[str, Any], items: list[ReviewItem]) -> list[dict[str, Any]]:
    items_by_id = {item.review_id: item for item in items}
    rows: list[dict[str, Any]] = []

    for record in result.get("items", []):
        review_id = record.get("review_id")
        source = items_by_id.get(review_id)
        if source is None:
            continue

        themes = record.get("themes", [])
        if not themes:
            rows.append(
                {
                    **source.row_data,
                    "theme": "none",
                    "theme_hit": 0,
                    "sentiment": 0,
                    "confidence": 0.0,
                    "evidence": "",
                }
            )
            continue

        for hit in themes:
            theme = hit.get("theme")
            if theme not in THEME_DEFINITIONS:
                continue
            sentiment = hit.get("sentiment", 0)
            if sentiment not in {-1, 0, 1}:
                sentiment = 0
            rows.append(
                {
                    **source.row_data,
                    "theme": theme,
                    "theme_hit": 1,
                    "sentiment": int(sentiment),
                    "confidence": float(hit.get("confidence", 0.0)),
                    "evidence": str(hit.get("evidence", "")).strip(),
                }
            )

    return rows


def order_long_columns(df: pd.DataFrame, original_columns: list[str]) -> pd.DataFrame:
    added_columns = ["review_id", "theme", "theme_hit", "sentiment", "confidence", "evidence"]
    ordered_columns = [column for column in original_columns if column in df.columns]
    ordered_columns += [column for column in added_columns if column in df.columns and column not in ordered_columns]
    trailing_columns = [column for column in df.columns if column not in ordered_columns]
    return df[ordered_columns + trailing_columns]


def chunked(items: list[ReviewItem], batch_size: int) -> list[list[ReviewItem]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def append_csv_rows(path: Path, rows: list[dict[str, Any]], original_columns: list[str]) -> int:
    if not rows:
        return 0
    df = pd.DataFrame(rows)
    df = order_long_columns(df, original_columns)
    write_header = not path.exists()
    df.to_csv(path, mode="a", header=write_header, index=False)
    return len(df)


def append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    reviews, original_columns = load_reviews(args.input, args.start_row, args.max_rows)
    client = OpenAI(api_key=api_key)
    batches = chunked(reviews, args.batch_size)

    long_output_path = args.output_dir / "theme_labels_long.csv"
    raw_output_path = args.output_dir / "theme_labels_long_raw.jsonl"
    meta_output_path = args.output_dir / "theme_labels_long_meta.json"
    checkpoint_path = args.output_dir / "theme_labels_long_checkpoint.json"

    start_batch_index = 1
    total_long_rows = 0

    if args.resume:
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint is not None:
            start_batch_index = int(checkpoint.get("next_batch_index", 1))
            total_long_rows = int(checkpoint.get("rows_in_long_output", 0))
            print(
                f"Resuming from batch {start_batch_index} "
                f"with {total_long_rows} long rows already written."
            )
    else:
        for path in [long_output_path, raw_output_path, meta_output_path, checkpoint_path]:
            if path.exists():
                path.unlink()

    total_batches = len(batches)
    print(
        f"Loaded {len(reviews)} reviews from {args.input}. "
        f"Batch size: {args.batch_size}. Total batches: {total_batches}."
    )

    for batch_index, batch in enumerate(batches, start=1):
        if batch_index < start_batch_index:
            continue

        result = label_batch(
            client=client,
            model=args.model,
            items=batch,
            max_retries=args.max_retries,
        )
        batch_record = {
            "batch_index": batch_index,
            "review_ids": [item.review_id for item in batch],
            "result": result,
        }
        append_jsonl_record(raw_output_path, batch_record)

        batch_rows = normalize_hits(result, batch)
        written_rows = append_csv_rows(long_output_path, batch_rows, original_columns)
        total_long_rows += written_rows

        save_checkpoint(
            checkpoint_path,
            {
                "input_path": str(args.input),
                "model": args.model,
                "batch_size": args.batch_size,
                "total_batches": total_batches,
                "last_completed_batch": batch_index,
                "next_batch_index": batch_index + 1,
                "rows_in_input": len(reviews),
                "rows_in_long_output": total_long_rows,
            },
        )
        print(
            f"[Batch {batch_index}/{total_batches}] Reviews: {len(batch)}, "
            f"Batch long rows: {written_rows}, Long rows so far: {total_long_rows}"
        )
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    checkpoint = load_checkpoint(checkpoint_path) or {}
    with meta_output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "input_path": str(args.input),
                "model": args.model,
                "batch_size": args.batch_size,
                "rows_in_input": len(reviews),
                "rows_in_long_output": total_long_rows,
                "total_batches": total_batches,
                "completed_batches": checkpoint.get("last_completed_batch", 0),
                "preserved_input_columns": original_columns,
                "added_output_columns": ["review_id", "theme", "theme_hit", "sentiment", "confidence", "evidence"],
                "themes": list(THEME_DEFINITIONS.keys()),
                "theme_definitions": THEME_DEFINITIONS,
                "sentiment_definition": {
                    "-1": "negative on the theme",
                    "0": "neutral, mixed, or unclear on the theme",
                    "1": "positive on the theme",
                },
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved long-table labels to: {long_output_path}")
    print(f"Saved raw LLM responses to: {raw_output_path}")
    print(f"Saved checkpoint to: {checkpoint_path}")
    print(f"Saved metadata to: {meta_output_path}")


if __name__ == "__main__":
    main()
