import random
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_FILE = BASE_DIR / 'merged_reviews.csv'
DEFAULT_OUTPUT_FILE = BASE_DIR / 'merged_reviews_shuffled.csv'
REVIEW_COLUMN = 'review'


def resolve_project_path(path: str | Path) -> Path:
    candidate_path = Path(path)
    if candidate_path.is_absolute():
        return candidate_path
    return BASE_DIR / candidate_path


def normalize_review_text(df: pd.DataFrame, column: str = REVIEW_COLUMN) -> pd.DataFrame:
    if column not in df.columns:
        return df

    normalized = df.copy()
    normalized[column] = (
        normalized[column]
        .fillna('')
        .astype(str)
        .str.replace(r'\r\n?|\n', ' ', regex=True)
        .str.replace(r'\s+', ' ', regex=True)
        .str.strip()
    )
    return normalized


def shuffle_csv(
    file_path: str | Path = DEFAULT_INPUT_FILE,
    output_path: str | Path = DEFAULT_OUTPUT_FILE,
    encoding='utf-8',
    has_header: bool = True,
    random_seed: int | None = None,
) -> None:
    path = resolve_project_path(file_path)
    output_file = resolve_project_path(output_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if has_header:
        df = pd.read_csv(path, encoding=encoding)
    else:
        df = pd.read_csv(path, encoding=encoding, header=None)

    if df.empty:
        print(f"No rows in {path}")
        return

    df = normalize_review_text(df)

    if random_seed is None:
        random_seed = random.randint(0, 2**32 - 1)

    shuffled = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    write_header = has_header
    shuffled.to_csv(
        output_file,
        index=False,
        header=write_header,
        encoding='utf-8-sig' if encoding.lower() == 'utf-8' else encoding,
        lineterminator='\n',
    )

    print(f"Shuffled {len(shuffled)} data rows into {output_file} (seed={random_seed})")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Shuffle rows of a CSV file and write them to a CSV file.')
    parser.add_argument('csv_file', nargs='?', default=str(DEFAULT_INPUT_FILE), help='Path to CSV file to shuffle')
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT_FILE), help='Path to shuffled CSV output')
    parser.add_argument('--encoding', default='utf-8', help='File encoding (default utf-8)')
    parser.add_argument('--no-header', action='store_true', help='Treat CSV as no header (shuffle all rows)')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducible shuffling')
    args = parser.parse_args()

    shuffle_csv(
        args.csv_file,
        output_path=args.output,
        encoding=args.encoding,
        has_header=not args.no_header,
        random_seed=args.seed,
    )
