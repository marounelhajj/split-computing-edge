"""
Experiment: Early Exiting on DistilBERT (Table 7 in report).

Evaluates on SST-2 validation set:
  - Exit rate per layer
  - Average number of layers used
  - Speedup vs full model
  - Accuracy per exit and overall

Entropy threshold η = 0.3 (Eq. 2, entropy variant).

Usage:
    python -m experiments.early_exit_distilbert --weights results/distilbert_earlyexit.pt
"""

import argparse
import os
import sys
import time
import torch
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizerFast
from datasets import load_dataset
from tabulate import tabulate
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.distilbert_earlyexit import EarlyExitDistilBERT


def get_val_loader(tokenizer, batch_size: int = 1, max_length: int = 128):
    dataset = load_dataset("glue", "sst2")["validation"]

    def tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True,
                         padding="max_length", max_length=max_length)

    tokenized = dataset.map(tokenize, batched=True)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return DataLoader(tokenized, batch_size=batch_size, shuffle=False)


def run(weights_path: str | None = None, entropy_threshold: float = 0.3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Entropy threshold η={entropy_threshold}\n")

    model = EarlyExitDistilBERT(num_labels=2, entropy_threshold=entropy_threshold)
    if weights_path and os.path.isfile(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights from {weights_path}")
    else:
        print("No weights — using pretrained DistilBERT backbone with random classifiers")
    model = model.to(device).eval()

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    val_loader = get_val_loader(tokenizer)

    exit_stats = defaultdict(lambda: {"correct": 0, "total": 0, "latency_ms": 0.0})

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            start = time.perf_counter()
            logits, exit_layer = model(input_ids, attention_mask,
                                       return_exit_layer=True)
            elapsed = (time.perf_counter() - start) * 1000.0

            pred = logits.argmax(dim=-1)
            correct = (pred == labels).item()
            exit_stats[exit_layer]["correct"] += int(correct)
            exit_stats[exit_layer]["total"] += 1
            exit_stats[exit_layer]["latency_ms"] += elapsed

    n_layers = model.n_layers
    total_samples = sum(s["total"] for s in exit_stats.values())

    # Full model latency (no exits, always runs all 6 layers)
    full_layer_latency = 0.0
    for layer_idx, stats in exit_stats.items():
        if stats["total"] > 0:
            full_layer_latency = max(full_layer_latency,
                                      stats["latency_ms"] / stats["total"])

    rows = []
    weighted_layers = 0.0
    weighted_correct = 0

    for layer_idx in range(n_layers):
        stats = exit_stats[layer_idx]
        if stats["total"] == 0:
            continue
        rate = 100.0 * stats["total"] / total_samples
        acc = 100.0 * stats["correct"] / stats["total"]
        avg_lat = stats["latency_ms"] / stats["total"]
        weighted_layers += (rate / 100.0) * (layer_idx + 1)
        weighted_correct += stats["correct"]
        rows.append([f"Layer {layer_idx + 1}", f"{rate:.0f}", "–", "–", f"{acc:.1f}"])

    avg_acc = 100.0 * weighted_correct / total_samples
    speedup = n_layers / weighted_layers if weighted_layers > 0 else 1.0

    # Summary row
    rows.append(["Average (with exits)", "–",
                 f"{weighted_layers:.1f}", f"{speedup:.2f}×", f"{avg_acc:.1f}"])
    rows.append([f"Full model (no exits)", "–",
                 f"{n_layers:.1f}", "1.00×", "–"])

    headers = ["Exit layer", "Exit rate (%)", "Avg layers", "Speedup", "Acc (%)"]
    table = tabulate(rows, headers=headers, tablefmt="grid")
    print(f"\nTable 7: Early Exiting on DistilBERT (SST-2), η={entropy_threshold}")
    print(table)

    os.makedirs("results", exist_ok=True)
    with open("results/table7_early_exit_distilbert.txt", "w") as f:
        f.write(f"Table 7: Early Exiting DistilBERT, η={entropy_threshold}\n\n")
        f.write(table)
    print("\nSaved to results/table7_early_exit_distilbert.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    parser.add_argument("--entropy_threshold", type=float, default=0.3)
    args = parser.parse_args()
    run(weights_path=args.weights, entropy_threshold=args.entropy_threshold)
