"""
Experiment: Feature Compression Analysis (Table 5 in report).

Evaluates compression methods at split layer k=5 under Medium bandwidth (20 Mbps).

Methods compared:
  1. No compression       (r_k = 1.00)
  2. 8-bit quantization   (r_k = 0.50)
  3. 4-bit quantization   (r_k = 0.25)
  4. Learned bottleneck   (r_k ≈ 0.10)

Metrics: Tx size (KB), Tx time (ms), T_E2E (ms), Accuracy (%)

Usage:
    python -m experiments.compression_analysis --weights results/mobilenetv2_full.pt
"""

import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tabulate import tabulate
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mobilenetv2_split import SplitMobileNetV2
from utils.compression import (
    quantize_tensor, dequantize_tensor,
    LearnedBottleneck, compressed_size_bytes
)
from utils.bandwidth_sim import BandwidthSimulator, BandwidthScenario, T_NET_MS
from utils.profiling import measure_latency_ms, feature_size_kb


SPLIT_LAYER = 5
MEDIUM_SIM = BandwidthSimulator(BandwidthScenario.MEDIUM)


def get_loaders(batch_size: int = 128):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_set = datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2),
            DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2))


def evaluate_with_pipeline(head, tail, loader, device,
                            compress_fn=None, decompress_fn=None):
    """
    Evaluate accuracy through head -> [compress -> decompress] -> tail pipeline.
    """
    head.eval()
    tail.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            z = head(imgs)
            if compress_fn is not None:
                z = decompress_fn(compress_fn(z))
            preds = tail(z).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def train_bottleneck(head, tail, bottleneck, train_loader, device,
                     epochs: int = 5, lam: float = 0.5):
    """Fine-tune the learned bottleneck AE jointly with the tail classifier."""
    bottleneck = bottleneck.to(device)
    tail = tail.to(device)
    params = list(bottleneck.parameters()) + list(tail.parameters())
    opt = optim.Adam(params, lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    head.eval()

    for ep in range(1, epochs + 1):
        bottleneck.train()
        tail.train()
        total_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"BN epoch {ep}/{epochs}", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.no_grad():
                z = head(imgs)
            z_enc, z_hat = bottleneck(z)
            rec_loss = bottleneck.reconstruction_loss(z.detach(), z_hat)
            logits = tail(z_hat)
            task_loss = criterion(logits, labels)
            loss = lam * rec_loss + (1 - lam) * task_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()

    return bottleneck


def run(weights_path: str | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Split layer: k={SPLIT_LAYER}\n")

    model = SplitMobileNetV2(num_classes=10)
    if weights_path and os.path.isfile(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device).eval()

    head = model.get_head(SPLIT_LAYER).to(device).eval()
    tail = model.get_tail(SPLIT_LAYER).to(device).eval()

    train_loader, test_loader = get_loaders()
    dummy = torch.zeros(1, 3, 32, 32, device=device)

    with torch.no_grad():
        z_dummy = head(dummy)

    feat_bytes = z_dummy.numel() * z_dummy.element_size()
    t_head = measure_latency_ms(head, dummy, device=str(device))
    t_tail = measure_latency_ms(tail, z_dummy, device=str(device))

    rows = []

    # 1. No compression
    acc_no_comp = evaluate_with_pipeline(head, tail, test_loader, device)
    tx_bytes = feat_bytes
    tx_ms = MEDIUM_SIM.transmission_ms(tx_bytes)
    te2e = t_head + T_NET_MS + tx_ms + t_tail
    rows.append(["No compression", "1.00",
                 f"{tx_bytes/1024:.0f}", f"{tx_ms:.0f}", f"{te2e:.0f}",
                 f"{acc_no_comp:.1f}"])

    # 2. 8-bit quantization
    def compress_8bit(z):
        q = quantize_tensor(z.cpu(), bits=8)
        return dequantize_tensor(q).to(z.device)

    acc_8bit = evaluate_with_pipeline(head, tail, test_loader, device,
                                       compress_fn=compress_8bit,
                                       decompress_fn=lambda x: x)
    tx_bytes_8 = compressed_size_bytes(feat_bytes, bits=8)
    tx_ms_8 = MEDIUM_SIM.transmission_ms(tx_bytes_8)
    te2e_8 = t_head + T_NET_MS + tx_ms_8 + t_tail
    rows.append(["8-bit quantization", "0.50",
                 f"{tx_bytes_8/1024:.0f}", f"{tx_ms_8:.0f}", f"{te2e_8:.0f}",
                 f"{acc_8bit:.1f}"])

    # 3. 4-bit quantization
    def compress_4bit(z):
        q = quantize_tensor(z.cpu(), bits=4)
        return dequantize_tensor(q).to(z.device)

    acc_4bit = evaluate_with_pipeline(head, tail, test_loader, device,
                                       compress_fn=compress_4bit,
                                       decompress_fn=lambda x: x)
    tx_bytes_4 = compressed_size_bytes(feat_bytes, bits=4)
    tx_ms_4 = MEDIUM_SIM.transmission_ms(tx_bytes_4)
    te2e_4 = t_head + T_NET_MS + tx_ms_4 + t_tail
    rows.append(["4-bit quantization", "0.25",
                 f"{tx_bytes_4/1024:.0f}", f"{tx_ms_4:.0f}", f"{te2e_4:.0f}",
                 f"{acc_4bit:.1f}"])

    # 4. Learned bottleneck (AE)
    in_ch = z_dummy.shape[1]
    bn_ch = max(1, in_ch // 10)  # ~10x compression
    bottleneck = LearnedBottleneck(in_channels=in_ch,
                                    bottleneck_channels=bn_ch,
                                    spatial_size=z_dummy.shape[2])
    print("Training learned bottleneck (5 epochs)...")
    bottleneck = train_bottleneck(head, tail, bottleneck, train_loader, device, epochs=5)
    bottleneck.eval()

    def compress_ae(z):
        return bottleneck.decode(bottleneck.encode(z))

    acc_ae = evaluate_with_pipeline(head, tail, test_loader, device,
                                     compress_fn=compress_ae,
                                     decompress_fn=lambda x: x)
    ae_ratio = bn_ch / in_ch
    tx_bytes_ae = int(feat_bytes * ae_ratio)
    tx_ms_ae = MEDIUM_SIM.transmission_ms(tx_bytes_ae)
    te2e_ae = t_head + T_NET_MS + tx_ms_ae + t_tail
    rows.append([f"Learned bottleneck (AE)", f"{ae_ratio:.2f}",
                 f"{tx_bytes_ae/1024:.0f}", f"{tx_ms_ae:.0f}", f"{te2e_ae:.0f}",
                 f"{acc_ae:.1f}"])

    headers = ["Method", "r_k", "Tx (KB)", "Tx time (ms)", "T_E2E (ms)", "Acc (%)"]
    table = tabulate(rows, headers=headers, tablefmt="grid")
    print(f"\nTable 5: Compression methods at k={SPLIT_LAYER}, Medium bandwidth (20 Mbps)")
    print(table)

    os.makedirs("results", exist_ok=True)
    with open("results/table5_compression.txt", "w") as f:
        f.write(f"Table 5: Compression at k={SPLIT_LAYER}, 20 Mbps\n\n")
        f.write(table)
    print("\nSaved to results/table5_compression.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=None)
    args = parser.parse_args()
    run(weights_path=args.weights)
