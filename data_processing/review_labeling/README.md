# Theme Hitter

This folder contains LLM-based weak-labeling code for game review theme detection.

## Script

- `llm_theme_label_long.py`
  - Reads review data from `preprocessing/results/reduced_reviews.csv` by default.
  - Uses an OpenAI model to detect which of the six themes are clearly mentioned and assign sentiment per hit.
  - Writes output in long-table format.

## Themes

- `optimization`
- `story`
- `art_music`
- `gameplay`
- `emotional_value`
- `innovation`

## Expected environment

- Install Python packages:

```powershell
pip install openai pandas
```

- Set your API key:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

## Run

```powershell
python c:\Users\abc\Desktop\VS_ws\6GN-main\theme_hitter\llm_theme_label_long.py
```

Optional example:

```powershell
python c:\Users\abc\Desktop\VS_ws\6GN-main\theme_hitter\llm_theme_label_long.py --max-rows 200 --batch-size 20
```

Faster example with parallel requests:

```powershell
python c:\Users\abc\Desktop\VS_ws\6GN-main\theme_hitter\llm_theme_label_long.py --model gpt-4.1-mini --batch-size 30 --max-concurrency 4
```

Resume from the last checkpoint:

```powershell
python c:\Users\abc\Desktop\VS_ws\6GN-main\theme_hitter\llm_theme_label_long.py --resume
```

## Outputs

Files are written under `theme_hitter/results/`:

- `theme_labels_long.csv`
- `theme_labels_long_raw.jsonl`
- `theme_labels_long_checkpoint.json`
- `theme_labels_long_meta.json`

### Long-table columns

- All original columns from the input CSV are preserved.
- These columns are appended on top of the original dataset:
- `review_id`
- `theme`
- `theme_hit`
- `sentiment`
- `confidence`
- `evidence`

### Sentiment values

- `-1`: negative on the theme
- `0`: neutral, mixed, unclear, or no theme hit
- `1`: positive on the theme

Rows with `theme="none"` mean the model did not find a clear hit among the six themes.
