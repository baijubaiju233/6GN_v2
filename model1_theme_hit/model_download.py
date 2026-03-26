"""
从 Hugging Face 下载预训练模型用于迁移学习（多标签主题分类）
默认模型：distilbert-base-uncased
"""

from transformers import AutoTokenizer, AutoModel
import torch
import os

# ── 配置 ──────────────────────────────────────────────────────────────────────
MODEL_NAME  = "futureMa/game-issue-review-detection"   # 可替换为 bert-base-uncased 等
MODELS_ROOT = "./pretrained_models"       # 根目录，每个模型存在独立子目录中

# 若需要使用镜像（国内网络），取消注释：
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# ─────────────────────────────────────────────────────────────────────────────

def download_model(model_name: str, models_root: str):
    # 以模型名（去掉 org/ 前缀）作为子目录，避免多模型互相覆盖
    save_dir = os.path.join(models_root, model_name.split("/")[-1])

    if os.path.exists(save_dir) and os.listdir(save_dir):
        print(f"Already exists, skipping download: {os.path.abspath(save_dir)}")
        return save_dir

    os.makedirs(save_dir, exist_ok=True)

    print(f"Downloading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(save_dir)

    print(f"Downloading model weights: {model_name}")
    # 只下载 transformer backbone，不带任何任务头
    # 训练时用 AutoModelForSequenceClassification 加载并添加分类头
    model = AutoModel.from_pretrained(model_name)
    model.save_pretrained(save_dir)

    print(f"\nSaved to: {os.path.abspath(save_dir)}")
    print(f"Backbone parameters: {sum(p.numel() for p in model.parameters()):,}")
    return save_dir


def verify_model(save_dir: str):
    print("\nVerifying saved model ...")
    tokenizer = AutoTokenizer.from_pretrained(save_dir)
    model = AutoModel.from_pretrained(save_dir)
    model.eval()

    sample = "This game has great gameplay but terrible optimization."
    inputs = tokenizer(sample, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    print(f"Input: {sample}")
    print(f"Last hidden state shape: {outputs.last_hidden_state.shape}")
    print("Verification passed.")


if __name__ == "__main__":
    save_dir = download_model(MODEL_NAME, MODELS_ROOT)
    verify_model(save_dir)
