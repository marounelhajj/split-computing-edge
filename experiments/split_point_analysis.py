"""
Experiment: Split Point Analysis (Table 4 in report).

For each split point k in {2, 5, 9, 14, 18}, measures:
  - Feature size (KB)
  - Device-side head latency T_head (ms)
  - Server-side tail latency T_tail (ms)
  - End-to-end latency under Low / Medium / High bandwidth
  - Top-1 accuracy on CIFAR-10 test set

Usage:
    python -m experiments.split_point_analysis --weights results/mobilenetv2_full.pt
"""

import argparse
import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tabulate import tabulate

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mobilenetv2_split import SplitMobileNetV2, SPLIT_POINTS
from utils.bandwidth_sim import BandwidthSimulator, BandwidthScenario, T_NET_MS
from utils.profiling import measure_latency_ms, feature_size_kb


def get_test_loader(batch_size: int = 256):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=tf)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)


def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def run(weights_path: str | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model = SplitMobileNetV2(num_classes=10)
    if weights_path and os.path.isfile(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights from {weights_path}")
    else:
        print("No weights provided — using random initialisation (accuracy will be ~10%)")
    model = model.to(device).eval()

    test_loader = get_test_loader()
    dummy_img = torch.zeros(1, 3, 32, 32, device=device)

    sims = {
        "Low": BandwidthSimulator(BandwidthScenario.LOW),
        "Med": BandwidthSimulator(BandwidthScenario.MEDIUM),
        "High": BandwidthSimulator(BandwidthScenario.HIGH),
    }

    rows = []

    # ---- On-device only ----
    t_ondev = measure_latency_ms(model, dummy_img, device=str(device))
    acc_full = evaluate_accuracy(model, test_loader, device)
    rows.append([
        "On-device only", "–", f"{t_ondev:.0f}", "–",
        f"{t_ondev:.0f}", f"{t_ondev:.0f}", f"{t_ondev:.0f}",
        f"{acc_full:.1f}",
    ])

    # ---- Split at each bottleneck block ----
    for k in SPLIT_POINTS:
        head = model.get_head(k).to(device).eval()
        tail = model.get_tail(k).to(device).eval()

        # Feature size
        with torch.no_grad():
            z = head(dummy_img)
        feat_bytes = z.numel() * z.element_size()
        feat_kb = feat_bytes / 1024

        # Latency
        t_head = measure_latency_ms(head, dummy_img, device=str(device))
        t_tail = measure_latency_ms(tail, z, device=str(device))

        # End-to-end per bandwidth scenario (no compression)
        te2e = {}
        for name, sim in sims.items():
            te2e[name] = sim.end_to_end_latency_ms(t_head, t_tail, feat_bytes)

        # Accuracy is unaffected by where we split (no information loss)
        rows.append([
            f"k = {k}",
            f"{feat_kb:.0f}",
            f"{t_head:.0f}",
            f"{t_tail:.0f}",
            f"{te2e['Low']:.0f}",
            f"{te2e['Med']:.0f}",
            f"{te2e['High']:.0f}",
            f"{acc_full:.1f}",
        ])

    # ---- Cloud only (send raw image) ----
    raw_bytes = dummy_img.numel() * dummy_img.element_size()
    t_cloud_low = T_NET_MS + raw_bytes * 8 / (2e6) * 1000  # 2 Mbps
    t_cloud_med = T_NET_MS + raw_bytes * 8 / (20e6) * 1000
    t_cloud_high = T_NET_MS + raw_bytes * 8 / (100e6) * 1000
    rows.append([
        "Cloud only", f"{raw_bytes/1024:.0f} (raw)", "–", f"{T_NET_MS:.0f}",
        f"{t_cloud_low:.0f}", f"{t_cloud_med:.0f}", f"{t_cloud_high:.0f}",
        f"{acc_full:.1f}",
    ])

    headers = ["Split", "Feat (KB)", "T_head (ms)", "T_tail (ms)",
               "T_E2E Low", "T_E2E Med", "T_E2E High", "Acc (%)"]
    table = tabulate(rows, headers=headers, tablefmt="grid")
    print("\nTable 4: MobileNetV2 Split Point Analysis")
    print(table)

    os.makedirs("results", exist_ok=True)
    with open("results/table4_split_analysis.txt", "w") as f:
        f.write("Table 4: MobileNetV2 Split Point Analysis\n\n")
        f.write(table)
    print("\nSaved to results/table4_split_analysis.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None,
                        help="Path to trained SplitMobileNetV2 weights")
    args = parser.parse_args()
    run(weights_path=args.weights)
