"""
Experiment: Early Exiting on MobileNetV2 (Table 6 in report).

Evaluates:
  - Exit rate at each exit point (layers 9 and 14)
  - Average FLOPs (proxy via parameter count)
  - Average latency
  - Accuracy at each exit and overall

Exit threshold τ = 0.90 (confidence-based, Eq. 2).

Usage:
    python -m experiments.early_exit_mobilenet --weights results/mobilenetv2_earlyexit.pt
"""

import argparse
import os
import sys
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tabulate import tabulate
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mobilenetv2_earlyexit import EarlyExitMobileNetV2, DEFAULT_EXITS


def get_test_loader():
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    dataset = datasets.CIFAR10("./data", train=False, download=True, transform=tf)
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)


def run(weights_path: str | None = None, threshold: float = 0.90):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Exit threshold τ={threshold}\n")

    model = EarlyExitMobileNetV2(num_classes=10)
    if weights_path and os.path.isfile(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights from {weights_path}")
    else:
        print("No weights — random initialisation")
    model = model.to(device).eval()

    test_loader = get_test_loader()
    exit_stats = defaultdict(lambda: {"correct": 0, "total": 0, "latency_ms": 0.0})
    n_exits = len(DEFAULT_EXITS)  # 2 intermediate exits

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            start = time.perf_counter()
            logits, exit_idx = model(imgs, threshold=threshold, return_exit_index=True)
            elapsed = (time.perf_counter() - start) * 1000.0

            pred = logits.argmax(dim=1)
            correct = (pred == labels).item()

            exit_stats[exit_idx]["correct"] += int(correct)
            exit_stats[exit_idx]["total"] += 1
            exit_stats[exit_idx]["latency_ms"] += elapsed

    # Build rows
    rows = []
    total_samples = sum(s["total"] for s in exit_stats.values())
    weighted_latency = 0.0
    weighted_correct = 0
    weighted_flops = 0.0

    exit_names = [f"Exit {i+1} (layer {cfg[0]})" for i, cfg in enumerate(DEFAULT_EXITS)]
    exit_names.append(f"Full (layer {list(model.features)[-1].__class__.__name__})")

    # Map final exit name to actual layer index
    final_block = max(cfg[0] for cfg in DEFAULT_EXITS) + 1  # just after last exit

    for i in range(n_exits + 1):  # 2 exits + final
        stats = exit_stats[i]
        if stats["total"] == 0:
            continue

        rate = 100.0 * stats["total"] / total_samples
        acc = 100.0 * stats["correct"] / stats["total"]
        avg_lat = stats["latency_ms"] / stats["total"]
        flops = model.flops_at_exit(i)

        weighted_latency += rate / 100.0 * avg_lat
        weighted_correct += stats["correct"]
        weighted_flops += rate / 100.0 * flops

        if i < n_exits:
            label = f"Exit {i+1} (layer {DEFAULT_EXITS[i][0]})"
        else:
            label = "Full model"

        rows.append([label, f"{rate:.0f}", f"{flops/1e6:.0f} M",
                     f"{avg_lat:.0f}", f"{acc:.1f}"])

    # Average row
    avg_acc = 100.0 * weighted_correct / total_samples
    rows.append(["Average", "–",
                 f"{weighted_flops/1e6:.0f} M",
                 f"{weighted_latency:.0f}", f"{avg_acc:.1f}"])

    headers = ["Exit point", "Exit rate (%)", "Avg FLOPs", "Avg latency (ms)", "Acc (%)"]
    table = tabulate(rows, headers=headers, tablefmt="grid")
    print(f"\nTable 6: Early Exiting on MobileNetV2 (CIFAR-10), τ={threshold}")
    print(table)

    os.makedirs("results", exist_ok=True)
    with open("results/table6_early_exit_mobilenet.txt", "w") as f:
        f.write(f"Table 6: Early Exiting on MobileNetV2, τ={threshold}\n\n")
        f.write(table)
    print("\nSaved to results/table6_early_exit_mobilenet.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    parser.add_argument("--threshold", type=float, default=0.90)
    args = parser.parse_args()
    run(weights_path=args.weights, threshold=args.threshold)
