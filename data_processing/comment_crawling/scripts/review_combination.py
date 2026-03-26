from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = BASE_DIR / 'archive' / 'steam_reviews'
DEFAULT_OUTPUT_FILE = BASE_DIR / 'merged_reviews.csv'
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


def merge_csv_files(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    output_file: str | Path = DEFAULT_OUTPUT_FILE,
    pattern: str = 'steam_review_*.csv',
    skip_files: list[str] = None,
    verbose: bool = True,
) -> Path:
    """Merge all CSV files in a folder into one CSV file."""
    input_dir = resolve_project_path(input_dir)
    skip_files = skip_files or []
    csv_paths = sorted(
        [p for p in input_dir.glob(pattern) if p.name not in skip_files and p.is_file()]
    )
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {input_dir} matching {pattern}")

    frames = []
    for p in csv_paths:
        try:
            df = pd.read_csv(p)
        except Exception as e:
            raise RuntimeError(f"Failed to read {p}: {e}") from e
        df = normalize_review_text(df)
        frames.append(df)
        if verbose:
            print(f"Loaded {p} rows={len(df)} columns={len(df.columns)}")

    merged = pd.concat(frames, ignore_index=True)
    out = resolve_project_path(output_file)
    merged.to_csv(out, index=False, encoding='utf-8-sig', lineterminator='\n')
    if verbose:
        print(f"Merged {len(csv_paths)} files into {out} rows={len(merged)}")
    return out


if __name__ == '__main__':
    merge_csv_files(
        input_dir=DEFAULT_INPUT_DIR,
        output_file=DEFAULT_OUTPUT_FILE,
        pattern='steam_review_*.csv',
        skip_files=['merged_reviews.csv'],
    )
