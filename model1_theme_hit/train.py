import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import numpy as np

# ── 配置 ──────────────────────────────────────────────────────────────────────
MODEL_PATH  = "./pretrained_models/game-issue-review-detection"
DATA_PATH   = "./theme_labels_wide_new.csv"
SAVE_PATH   = "./checkpoints/best_model_new.pt"

THEME_LABELS = ["art_music", "emotional_value", "gameplay",
                "innovation", "optimization", "story"]

MAX_LEN    = 256
BATCH_SIZE = 16
EPOCHS     = 10
LR         = 2e-5
WARMUP_RATIO = 0.1
VAL_RATIO  = 0.2
THRESHOLD  = 0.5    # sigmoid 阈值，预测为正类

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ─────────────────────────────────────────────────────────────────────────────


# ── Dataset ───────────────────────────────────────────────────────────────────
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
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


# ── Model ─────────────────────────────────────────────────────────────────────
class ThemeClassifier(nn.Module):
    """
    RoBERTa backbone + 多标签分类头
    使用 [CLS] token 的 hidden state 作为句子表示
    """
    def __init__(self, model_path, num_labels):
        super().__init__()
        self.backbone  = AutoModel.from_pretrained(model_path)
        hidden_size    = self.backbone.config.hidden_size   # 768
        dropout_prob   = self.backbone.config.hidden_dropout_prob

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(256, num_labels),
        )

    def forward(self, input_ids, attention_mask):
        outputs    = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]   # [CLS] token
        logits     = self.classifier(cls_output)
        return logits                                      # raw logits，loss 用 BCEWithLogitsLoss


# ── 训练 / 验证 step ───────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, criterion):
    model.train()
    total_loss = 0
    for batch in loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)

        logits = model(input_ids, attention_mask)
        loss   = criterion(logits, labels)
        total_loss += loss.item()

        preds = (torch.sigmoid(logits) >= THRESHOLD).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

    all_preds  = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    per_label_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)

    return total_loss / len(loader), macro_f1, per_label_f1


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

    # 1. 加载数据
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["review"])
    texts  = df["review"].tolist()
    labels = df[THEME_LABELS].fillna(0).astype(int).values

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=VAL_RATIO, random_state=42
    )
    print(f"Train: {len(train_texts)}  Val: {len(val_texts)}")

    # 2. Tokenizer & Dataset
    tokenizer    = AutoTokenizer.from_pretrained(MODEL_PATH)
    train_dataset = ReviewDataset(train_texts, train_labels, tokenizer)
    val_dataset   = ReviewDataset(val_texts,   val_labels,   tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE)

    # 3. 模型
    model     = ThemeClassifier(MODEL_PATH, num_labels=len(THEME_LABELS)).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()   # 多标签标准损失

    # 4. 优化器 + warmup 调度
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps   = len(train_loader) * EPOCHS
    warmup_steps  = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # 5. 训练循环
    best_f1 = 0.0
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion)
        val_loss, macro_f1, per_f1 = eval_epoch(model, val_loader, criterion)

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}  |  Macro F1: {macro_f1:.4f}")
        for name, f1 in zip(THEME_LABELS, per_f1):
            print(f"    {name:<20} F1: {f1:.4f}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  [Saved] best model (macro F1={best_f1:.4f})")

    print(f"\nTraining complete. Best macro F1: {best_f1:.4f}")
    print(f"Model saved to: {SAVE_PATH}")


if __name__ == "__main__":
    main()
