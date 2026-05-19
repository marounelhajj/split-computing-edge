"""
Training script for MobileNetV2 on CIFAR-10.

Trains two variants:
  1. Full model (SplitMobileNetV2)  — used for split-point and compression experiments
  2. Early-exit model (EarlyExitMobileNetV2) — used for exit-rate experiments

Usage:
    python -m train.train_mobilenet --mode full --epochs 50
    python -m train.train_mobilenet --mode earlyexit --epochs 50
"""

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mobilenetv2_split import SplitMobileNetV2
from models.mobilenetv2_earlyexit import EarlyExitMobileNetV2


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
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

    train_set = datasets.CIFAR10(root="./data", train=True,
                                  download=True, transform=train_tf)
    test_set = datasets.CIFAR10(root="./data", train=False,
                                 download=True, transform=test_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Full model training
# ---------------------------------------------------------------------------

def train_full(epochs: int = 50, save_path: str = "results/mobilenetv2_full.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training full MobileNetV2 on {device}")

    train_loader, test_loader = get_cifar10_loaders()
    model = SplitMobileNetV2(num_classes=10).to(device)

    optimizer = optim.SGD(model.parameters(), lr=0.1,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        acc = evaluate_full(model, test_loader, device)
        print(f"Epoch {epoch:3d} | loss={total_loss/len(train_loader):.4f} | "
              f"test acc={acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)

    print(f"\nBest accuracy: {best_acc:.2f}%  Saved to {save_path}")
    return model


def evaluate_full(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


# ---------------------------------------------------------------------------
# Early-exit model training (joint loss, Eq. 7)
# ---------------------------------------------------------------------------

def train_earlyexit(epochs: int = 50,
                    save_path: str = "results/mobilenetv2_earlyexit.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training early-exit MobileNetV2 on {device}")

    train_loader, test_loader = get_cifar10_loaders()
    model = EarlyExitMobileNetV2(num_classes=10).to(device)

    optimizer = optim.SGD(model.parameters(), lr=0.1,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits_list = model.forward_train(imgs)
            loss = model.joint_loss(logits_list, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        acc = evaluate_earlyexit(model, test_loader, device, threshold=0.90)
        print(f"Epoch {epoch:3d} | loss={total_loss/len(train_loader):.4f} | "
              f"test acc={acc:.2f}% (τ=0.90)")

        if acc > best_acc:
            best_acc = acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)

    print(f"\nBest accuracy: {best_acc:.2f}%  Saved to {save_path}")
    return model


def evaluate_earlyexit(model, loader, device, threshold: float = 0.90):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs, threshold=threshold).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "earlyexit"], default="full")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    if args.mode == "full":
        train_full(epochs=args.epochs)
    else:
        train_earlyexit(epochs=args.epochs)
