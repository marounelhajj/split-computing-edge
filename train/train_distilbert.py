"""
Training script for EarlyExitDistilBERT on SST-2 (binary sentiment classification).

Uses the Hugging Face `datasets` library to download SST-2.

Usage:
    python -m train.train_distilbert --epochs 3
"""

import argparse
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizerFast
from datasets import load_dataset
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.distilbert_earlyexit import EarlyExitDistilBERT


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_sst2_loaders(tokenizer, batch_size: int = 32, max_length: int = 128):
    dataset = load_dataset("glue", "sst2")

    def tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True,
                         padding="max_length", max_length=max_length)

    tokenized = dataset.map(tokenize, batched=True)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    train_loader = DataLoader(tokenized["train"], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(tokenized["validation"], batch_size=64, shuffle=False)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(epochs: int = 3,
          save_path: str = "results/distilbert_earlyexit.pt",
          entropy_threshold: float = 0.3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training EarlyExitDistilBERT on SST-2 ({device})")

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    train_loader, val_loader = get_sst2_loaders(tokenizer)

    model = EarlyExitDistilBERT(num_labels=2, entropy_threshold=entropy_threshold)
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.1, total_iters=epochs
    )

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits_list = model.forward_train(input_ids, attention_mask)
            loss = model.joint_loss(logits_list, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:2d} | loss={total_loss/len(train_loader):.4f} | "
              f"val acc={acc:.2f}% (η={entropy_threshold})")

        if acc > best_acc:
            best_acc = acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)

    print(f"\nBest validation accuracy: {best_acc:.2f}%  Saved to {save_path}")
    return model


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            preds = model(input_ids, attention_mask).argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--entropy_threshold", type=float, default=0.3)
    args = parser.parse_args()
    train(epochs=args.epochs, entropy_threshold=args.entropy_threshold)
