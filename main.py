#!/usr/bin/env python3
"""
Main Pipeline for Deepfake Detection Research
Research Paper: Advanced Deepfake Detection Using Multi-Modal Features and Ensemble Learning

This script provides a unified interface to run the complete research pipeline.
"""

import argparse
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.utils import load_config


def main():
    parser = argparse.ArgumentParser(description="Deepfake Detection Research Pipeline")
    parser.add_argument("--config", default="configs/config.yaml", help="Configuration file")
    parser.add_argument("--mode", choices=["baseline", "advanced", "full"],
                       default="full", help="Training mode")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    config["device"] = f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu"

    print("Deepfake Detection Research Pipeline")
    print("=" * 50)
    print(f"Mode: {args.mode}")
    print(f"Device: {config['device']}")
    print(f"Epochs: {config['training']['epochs']}")
    print("=" * 50)

    if args.mode == "baseline":
        print("Running baseline training...")
        os.system("python scripts/train_baseline.py")
    elif args.mode == "advanced":
        print("Running advanced training...")
        os.system("python scripts/train_advanced.py")
    elif args.mode == "full":
        print("Running full pipeline...")
        print("1. Baseline training...")
        os.system("python scripts/train_baseline.py")
        print("2. Advanced training...")
        os.system("python scripts/train_advanced.py")
        print("Pipeline complete!")

    print("\nCheck logs/ and checkpoints/ for results.")


if __name__ == "__main__":
    main()