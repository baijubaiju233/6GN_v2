"""
加载最佳模型，在验证集上生成每个主题的混淆矩阵并保存为图片
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# ── 与 train.py 保持一致 ──────────────────────────────────────────────────────
MODEL_PATH   = "./pretrained_models/game-issue-review-detection"
DATA_PATH    = "./theme_labels_wide_new.csv"
CKPT_PATH    = "./checkpoints/best_model_new.pt"
SAVE_FIG     = "./checkpoints/confusion_matrices.png"

THEME_LABELS = ["art_music", "emotional_value", "gameplay",
                "innovation", "optimization", "story"]

MAX_LEN    = 256
BATCH_SIZE = 16
VAL_RATIO  = 0.2
THRESHOLD  = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ─────────────────────────────────────────────────────────────────────────────


class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts, padding="max_length", truncation=True,
            max_length=MAX_LEN, return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }


class ThemeClassifier(nn.Module):
    def __init__(self, model_path, num_labels):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_path)
        hidden_size   = self.backbone.config.hidden_size
        dropout_prob  = self.backbone.config.hidden_dropout_prob
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(256, num_labels),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(outputs.last_hidden_state[:, 0, :])


@torch.no_grad()
def get_predictions(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        logits = model(input_ids, attention_mask)
        preds  = (torch.sigmoid(logits) >= THRESHOLD).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(batch["labels"].numpy())
    return np.vstack(all_preds), np.vstack(all_labels)


def plot_confusion_matrices(all_preds, all_labels, save_path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle("Confusion Matrices per Theme (Validation Set)", fontsize=14, y=1.01)

    for idx, (label, ax) in enumerate(zip(THEME_LABELS, axes.flat)):
        cm = confusion_matrix(all_labels[:, idx], all_preds[:, idx], labels=[0, 1])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            cbar=False,
        )
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        ax.set_title(f"{label}\nP={precision:.2f}  R={recall:.2f}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {os.path.abspath(save_path)}")


def main():
    # 1. 数据（复现与训练时相同的 val split）
    df     = pd.read_csv(DATA_PATH).dropna(subset=["review"])
    texts  = df["review"].tolist()
    labels = df[THEME_LABELS].fillna(0).astype(int).values
    _, val_texts, _, val_labels = train_test_split(
        texts, labels, test_size=VAL_RATIO, random_state=42
    )

    # 2. Dataset & Loader
    tokenizer   = AutoTokenizer.from_pretrained(MODEL_PATH)
    val_dataset = ReviewDataset(val_texts, val_labels, tokenizer)
    val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    # 3. 加载模型
    model = ThemeClassifier(MODEL_PATH, num_labels=len(THEME_LABELS)).to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
    print(f"Loaded checkpoint: {CKPT_PATH}")

    # 4. 推理 & 绘图
    all_preds, all_labels = get_predictions(model, val_loader)
    plot_confusion_matrices(all_preds, all_labels, SAVE_FIG)


if __name__ == "__main__":
    main()
