import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


LABELS = ["-1", "0", "1"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
MODULE_DIR = Path(__file__).resolve().parent
MODEL_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "tf_model.h5",
    "flax_model.msgpack",
)


def load_rows(csv_path):
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def train_test_split_by_group(rows, group_key="review_id", test_ratio=0.2, seed=42):
    group_ids = sorted({row[group_key] for row in rows})
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    cut = int(len(group_ids) * (1.0 - test_ratio))
    train_groups = set(group_ids[:cut])
    train_rows = [row for row in rows if row[group_key] in train_groups]
    test_rows = [row for row in rows if row[group_key] not in train_groups]
    return train_rows, test_rows


def build_class_weights(rows):
    counts = Counter(str(row["sentiment"]) for row in rows)
    total = sum(counts.values())
    weights = []
    for label in LABELS:
        count = max(counts[label], 1)
        weights.append(total / (len(LABELS) * count))
    return torch.tensor(weights, dtype=torch.float)


def build_sample_weights(rows, class_weights):
    sample_weights = [
        float(class_weights[LABEL_TO_ID[str(row["sentiment"])]]) for row in rows
    ]
    return torch.tensor(sample_weights, dtype=torch.double)


class ABSADataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=256, with_labels=True):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.with_labels = with_labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        encoded = self.tokenizer(
            text=(row.get("theme") or "none").strip(),
            text_pair=row.get("review") or "",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )

        item = dict(encoded)
        if self.with_labels:
            item["labels"] = LABEL_TO_ID[str(row["sentiment"])]
        return item


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, sample_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.sample_weights = sample_weights

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        weight = None
        if self.class_weights is not None:
            weight = self.class_weights.to(device=logits.device, dtype=logits.dtype)

        loss_fct = CrossEntropyLoss(
            weight=weight
        )
        loss = loss_fct(
            logits.view(-1, model.config.num_labels),
            labels.view(-1).to(logits.device),
        )

        if return_outputs:
            return loss, outputs
        return loss

    def _get_train_sampler(self, train_dataset=None):
        if self.sample_weights is None:
            return super()._get_train_sampler(train_dataset)

        active_dataset = train_dataset if train_dataset is not None else self.train_dataset
        if active_dataset is None:
            return None

        return WeightedRandomSampler(
            weights=self.sample_weights,
            num_samples=len(active_dataset),
            replacement=True,
        )


class ThemeSentimentABSA:
    """
    Transformer-based aspect sentiment classifier.
    It treats the theme as the target/aspect and the review as the paired text.
    """

    def __init__(
        self,
        pretrained_model_name="microsoft/deberta-v3-base",
        max_length=256,
        output_dir="artifacts/theme_sentiment_absa_model",
        trainer_output_dir=None,
        logging_dir=None,
        learning_rate=1e-5,
        batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        seed=42,
        load_base_model=True,
    ):
        self.pretrained_model_name = pretrained_model_name
        self.max_length = max_length
        self.output_dir = output_dir
        output_path = Path(output_dir)
        self.trainer_output_dir = str(
            Path(trainer_output_dir)
            if trainer_output_dir is not None
            else output_path.parent / f"{output_path.name}_trainer"
        )
        self.logging_dir = str(
            Path(logging_dir)
            if logging_dir is not None
            else output_path.parent / "runs" / output_path.name
        )
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_train_epochs = num_train_epochs
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.seed = seed
        self.labels = LABELS
        self.trainer = None
        self.fitted = False

        if load_base_model:
            self.tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name,
                use_fast=True,
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                pretrained_model_name,
                num_labels=len(LABELS),
                id2label=ID_TO_LABEL,
                label2id=LABEL_TO_ID,
            )

    def fit(self, rows, eval_rows=None):
        train_dataset = ABSADataset(
            rows,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            with_labels=True,
        )
        eval_dataset = None
        if eval_rows:
            eval_dataset = ABSADataset(
                eval_rows,
                tokenizer=self.tokenizer,
                max_length=self.max_length,
                with_labels=True,
            )

        steps_per_epoch = math.ceil(len(train_dataset) / self.batch_size)
        total_train_steps = max(1, int(steps_per_epoch * self.num_train_epochs))
        warmup_steps = int(total_train_steps * self.warmup_ratio)
        class_weights = build_class_weights(rows)
        sample_weights = build_sample_weights(rows, class_weights)

        training_args = TrainingArguments(
            output_dir=self.trainer_output_dir,
            learning_rate=self.learning_rate,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size,
            num_train_epochs=self.num_train_epochs,
            weight_decay=self.weight_decay,
            warmup_steps=warmup_steps,
            optim="adamw_torch",
            adam_epsilon=1e-6,
            max_grad_norm=1.0,
            fp16=False,
            bf16=False,
            dataloader_num_workers=4,
            eval_strategy="epoch" if eval_dataset is not None else "no",
            save_strategy="epoch" if eval_dataset is not None else "no",
            load_best_model_at_end=eval_dataset is not None,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            logging_strategy="steps",
            logging_steps=10,
            logging_dir=self.logging_dir,
            report_to="tensorboard",
            seed=self.seed,
            data_seed=self.seed,
            save_total_limit=1,
        )

        self.trainer = WeightedTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=self.tokenizer),
            compute_metrics=compute_metrics,
            class_weights=class_weights,
            sample_weights=sample_weights,
        )
        self.trainer.train()
        self.fitted = True
        return self

    def predict_scores(self, review, theme):
        if not self.fitted and not hasattr(self, "model"):
            raise RuntimeError("Model has not been loaded or trained yet.")

        encoded = self.tokenizer(
            text=(theme or "none").strip(),
            text_pair=review or "",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        device = self.model.device
        encoded = {key: value.to(device) for key, value in encoded.items()}

        self.model.eval()
        with torch.no_grad():
            logits = self.model(**encoded).logits[0]
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        return {ID_TO_LABEL[idx]: float(probs[idx]) for idx in range(len(LABELS))}

    def predict(self, review, theme):
        probabilities = self.predict_scores(review, theme)
        return max(probabilities, key=probabilities.get)

    def predict_batch(self, rows, batch_size=None):
        if not self.fitted and getattr(self, "model", None) is None:
            raise RuntimeError("Model has not been loaded or trained yet.")

        batch_size = batch_size or self.batch_size
        dataset = ABSADataset(
            rows,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            with_labels=False,
        )
        collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=collator)

        device = self.model.device
        self.model.eval()

        all_preds = []
        with torch.no_grad():
            for batch in dataloader:
                batch = {key: value.to(device) for key, value in batch.items()}
                logits = self.model(**batch).logits
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                all_preds.extend(preds)

        return [ID_TO_LABEL[pred] for pred in all_preds]

    def predict_with_confidence(self, review, theme):
        probabilities = self.predict_scores(review, theme)
        best_label = max(probabilities, key=probabilities.get)
        return best_label, probabilities[best_label], probabilities

    def save(self, model_path):
        model_dir = Path(model_path)
        model_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(model_dir)
        self.tokenizer.save_pretrained(model_dir)
        config = {
            "pretrained_model_name": self.pretrained_model_name,
            "max_length": self.max_length,
            "output_dir": self.output_dir,
            "trainer_output_dir": self.trainer_output_dir,
            "logging_dir": self.logging_dir,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "num_train_epochs": self.num_train_epochs,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "seed": self.seed,
        }
        with open(model_dir / "absa_config.json", "w", encoding="utf-8") as handle:
            json.dump(config, handle, ensure_ascii=False, indent=2)

    @staticmethod
    def load(model_path):
        model_dir = resolve_model_dir(model_path)
        config = {
            "pretrained_model_name": str(model_dir),
            "max_length": 256,
            "output_dir": str(model_dir),
        }
        config_path = model_dir / "absa_config.json"
        if config_path.is_file():
            with open(config_path, "r", encoding="utf-8") as handle:
                config.update(json.load(handle))

        config["load_base_model"] = False
        instance = ThemeSentimentABSA(**config)

        instance.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        instance.model = AutoModelForSequenceClassification.from_pretrained(model_dir)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        instance.model.to(device)

        instance.fitted = True
        return instance


ThemeSentimentNB = ThemeSentimentABSA


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }


def evaluate_model(model, rows):
    y_true = [str(row["sentiment"]) for row in rows]
    y_pred = model.predict_batch(rows)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=LABELS)),
        "per_label": classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            output_dict=True,
        ),
    }


def ensure_parent(path_str):
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def has_model_weights(model_dir):
    return any((model_dir / filename).is_file() for filename in MODEL_WEIGHT_FILES)


def is_hf_model_dir(model_dir):
    return (
        model_dir.is_dir()
        and (model_dir / "config.json").is_file()
        and has_model_weights(model_dir)
    )


def search_model_dir(base_dir, require_project_config=False):
    if not base_dir.is_dir():
        return None

    candidates = []
    if require_project_config:
        candidates.extend(path.parent for path in base_dir.rglob("absa_config.json"))
    else:
        candidates.extend(path.parent for path in base_dir.rglob("config.json"))

    for candidate in sorted({path.resolve() for path in candidates}):
        if is_hf_model_dir(candidate):
            if not require_project_config or (candidate / "absa_config.json").is_file():
                return candidate
    return None


def resolve_model_dir(model_path):
    raw_path = Path(model_path).expanduser()
    direct_candidates = [raw_path]
    if not raw_path.is_absolute():
        direct_candidates = [
            Path.cwd() / raw_path,
            MODULE_DIR / raw_path,
            raw_path,
        ]

    seen = set()
    for candidate in direct_candidates:
        try:
            normalized = candidate.resolve(strict=False)
        except OSError:
            normalized = candidate

        if normalized in seen or not candidate.exists():
            continue
        seen.add(normalized)

        current = candidate if candidate.is_dir() else candidate.parent
        for parent in [current, *current.parents]:
            if (parent / "absa_config.json").is_file() and is_hf_model_dir(parent):
                return parent

        for parent in [current, *current.parents]:
            if is_hf_model_dir(parent):
                return parent

        if current.is_dir():
            discovered = search_model_dir(current, require_project_config=True)
            if discovered is not None:
                return discovered

            discovered = search_model_dir(current, require_project_config=False)
            if discovered is not None:
                return discovered

    checked_locations = ", ".join(str(path) for path in direct_candidates)
    raise FileNotFoundError(
        "Could not locate a saved model bundle from "
        f"{model_path!r}. Checked: {checked_locations}"
    )
