# Model 1: Theme Hit

This folder contains the first-stage theme hit pipeline for game reviews. It converts long-format weak labels into wide multi-label data, trains a theme classifier, and provides a simple confusion-matrix visualization for validation results.

## Files

- `transfer.py`: converts `theme_labels_long_new.csv` into `theme_labels_wide_new.csv`
- `model_download.py`: downloads and verifies the pretrained backbone model
- `train.py`: trains a multi-label theme classifier and saves the best checkpoint
- `confusion_matrix.py`: loads the saved checkpoint and plots confusion matrices on the validation split

## Theme Labels

The model predicts these six themes:

- `art_music`
- `emotional_value`
- `gameplay`
- `innovation`
- `optimization`
- `story`

## Expected Files

Before running the scripts, make sure these files are available in this folder or the configured relative paths:

- `theme_labels_long_new.csv`
- `pretrained_models/game-issue-review-detection/`

Training will produce:

- `theme_labels_wide_new.csv`
- `checkpoints/best_model_new.pt`
- `checkpoints/confusion_matrices.png`

## Basic Workflow

1. Download the pretrained model:

```powershell
python model_download.py
```

2. Convert long-format labels to wide-format labels:

```powershell
python transfer.py
```

3. Train the classifier:

```powershell
python train.py
```

4. Generate confusion matrices:

```powershell
python confusion_matrix.py
```

## Dependencies

Typical Python packages used here:

```powershell
pip install torch transformers pandas scikit-learn matplotlib seaborn numpy
```

## Notes

- The scripts use relative paths, so it is safest to run them from the `model1_theme_hit` directory.
- `train.py` uses a multi-label setup with sigmoid outputs and a default threshold of `0.5`.
- `confusion_matrix.py` uses the same validation split setting as training (`random_state=42`).
