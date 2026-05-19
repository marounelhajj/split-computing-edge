"""
Main entry point for the split-computing & early-exiting implementation.

Runs the full pipeline:
  1. Train MobileNetV2 (full + early-exit)
  2. Train DistilBERT early-exit
  3. Run all four experiments (Tables 4–7)

Usage:
    python main.py                         # full pipeline
    python main.py --skip_train            # experiments only (need pre-trained weights)
    python main.py --task train_mobilenet
    python main.py --task train_distilbert
    python main.py --task split_analysis
    python main.py --task compression
    python main.py --task early_exit_mobilenet
    python main.py --task early_exit_distilbert
"""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Split Computing & Early Exiting on Edge Devices"
    )
    parser.add_argument(
        "--task",
        choices=[
            "all",
            "train_mobilenet", "train_distilbert",
            "split_analysis", "compression",
            "early_exit_mobilenet", "early_exit_distilbert",
        ],
        default="all",
    )
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training and jump straight to experiments")
    parser.add_argument("--epochs_mobilenet", type=int, default=50)
    parser.add_argument("--epochs_distilbert", type=int, default=3)
    parser.add_argument("--exit_threshold", type=float, default=0.90)
    parser.add_argument("--entropy_threshold", type=float, default=0.30)
    args = parser.parse_args()

    WEIGHTS_FULL = "results/mobilenetv2_full.pt"
    WEIGHTS_EE = "results/mobilenetv2_earlyexit.pt"
    WEIGHTS_BERT = "results/distilbert_earlyexit.pt"

    def run_train_mobilenet():
        from train.train_mobilenet import train_full, train_earlyexit
        print("=" * 60)
        print("Step 1a: Training full MobileNetV2")
        print("=" * 60)
        train_full(epochs=args.epochs_mobilenet, save_path=WEIGHTS_FULL)

        print("\n" + "=" * 60)
        print("Step 1b: Training early-exit MobileNetV2")
        print("=" * 60)
        train_earlyexit(epochs=args.epochs_mobilenet, save_path=WEIGHTS_EE)

    def run_train_distilbert():
        from train.train_distilbert import train
        print("=" * 60)
        print("Step 2: Training DistilBERT early-exit on SST-2")
        print("=" * 60)
        train(epochs=args.epochs_distilbert,
              save_path=WEIGHTS_BERT,
              entropy_threshold=args.entropy_threshold)

    def run_split_analysis():
        from experiments.split_point_analysis import run
        print("\n" + "=" * 60)
        print("Experiment: Split Point Analysis (Table 4)")
        print("=" * 60)
        run(weights_path=WEIGHTS_FULL)

    def run_compression():
        from experiments.compression_analysis import run
        print("\n" + "=" * 60)
        print("Experiment: Feature Compression (Table 5)")
        print("=" * 60)
        run(weights_path=WEIGHTS_FULL)

    def run_early_exit_mobilenet():
        from experiments.early_exit_mobilenet import run
        print("\n" + "=" * 60)
        print("Experiment: Early Exiting — MobileNetV2 (Table 6)")
        print("=" * 60)
        run(weights_path=WEIGHTS_EE, threshold=args.exit_threshold)

    def run_early_exit_distilbert():
        from experiments.early_exit_distilbert import run
        print("\n" + "=" * 60)
        print("Experiment: Early Exiting — DistilBERT (Table 7)")
        print("=" * 60)
        run(weights_path=WEIGHTS_BERT,
            entropy_threshold=args.entropy_threshold)

    dispatch = {
        "train_mobilenet": run_train_mobilenet,
        "train_distilbert": run_train_distilbert,
        "split_analysis": run_split_analysis,
        "compression": run_compression,
        "early_exit_mobilenet": run_early_exit_mobilenet,
        "early_exit_distilbert": run_early_exit_distilbert,
    }

    if args.task != "all":
        dispatch[args.task]()
        return

    # Full pipeline
    if not args.skip_train:
        run_train_mobilenet()
        run_train_distilbert()

    run_split_analysis()
    run_compression()
    run_early_exit_mobilenet()
    run_early_exit_distilbert()

    print("\n" + "=" * 60)
    print("All experiments complete.  Results saved to ./results/")
    print("=" * 60)


if __name__ == "__main__":
    main()
