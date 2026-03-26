# 6GN

This repository contains a small end-to-end pipeline for game review analysis. The project covers data collection and preprocessing, weak labeling for themes, theme-hit classification, and theme-level sentiment prediction.

## Overview

The overall workflow is:

1. Collect and merge raw review data
2. Clean and reduce the review dataset
3. Use LLM weak labeling to assign theme hits and sentiment in long-table format
4. Train a theme-hit classifier
5. Train an aspect-based sentiment analysis (ABSA) model for theme-level sentiment prediction

## Repository Structure

- `dataset/`
  - Processed dataset outputs such as cleaned reviews and preprocessing reports
- `data_processing/`
  - Scripts for crawling, preprocessing, and weak labeling
- `model1_theme_hit/`
  - First-stage multi-label theme-hit classification
- `model2_sentiment_analysis/`
  - Transformer-based ABSA sentiment model for `theme + review`

## Main Components

### 1. Data Processing

The `data_processing/` folder contains three parts:

- `comment_crawling/`: collect, merge, and shuffle review data
- `preprocessing/`: clean reviews and generate reduced datasets
- `review_labeling/`: use an LLM to create long-format weak labels for themes and sentiment

This stage produces data used by the downstream models.

### 2. Model 1: Theme Hit

The first model predicts whether a review mentions each target theme. It is a multi-label classifier over six themes:

- `art_music`
- `emotional_value`
- `gameplay`
- `innovation`
- `optimization`
- `story`

See `[model1_theme_hit/README.md](/c:/Users/abc/Desktop/VS_ws/6GN/model1_theme_hit/README.md)` for details.

### 3. Model 2: Sentiment Analysis

The second model predicts sentiment for a specific theme-review pair:

- input: `theme + review`
- output label:
  - `-1` negative
  - `0` neutral / mixed / unclear
  - `1` positive

This part lives in `model2_sentiment_analysis/`.

## Quick Start

### Install dependencies

Typical packages used across this repository:

```powershell
pip install pandas numpy scikit-learn matplotlib seaborn torch transformers openai
```

### Run a typical pipeline

1. Preprocess reviews
2. Generate weak labels
3. Train the theme-hit model
4. Train the sentiment model
5. Run sentiment prediction on new `review + theme` pairs

Examples:

```powershell
cd data_processing\preprocessing
python reviews_weak_clean.py
```

```powershell
cd ..\review_labeling
python llm_labeling.py
```

```powershell
cd ..\..\model1_theme_hit
python transfer.py
python train.py
```

```powershell
cd ..\model2_sentiment_analysis
python train_sentiment_model.py
python predict_sentiment.py --input your_input.csv
```

## Notes

- The repository currently ignores `model2_sentiment_analysis/artifacts/`, so trained sentiment-model weights and generated predictions are not tracked in Git.
- Several scripts use relative paths, so running them from their own module folder is the safest choice.
- If you want to share trained models, it is better to distribute them separately from the GitHub repository.

## Suggested Entry Points

- Start with `data_processing/` if you want to reproduce the dataset
- Start with `model1_theme_hit/` if you want to inspect theme-hit training
- Start with `model2_sentiment_analysis/` if you want to run sentiment prediction on labeled theme-review pairs
