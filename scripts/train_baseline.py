#!/usr/bin/env python3
"""
Baseline Model Training Script
Research Paper: Advanced Deepfake Detection Using Multi-Modal Features and Ensemble Learning

This script trains baseline models (Xception, EfficientNet, ViT) with multi-modal features
and implements ensemble learning via meta-learner stacking.
"""

import os
import sys
import numpy as np
from collections import Counter

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.utils import set_seed, load_config, get_device
from src.data import load_paths_labels, create_dataloaders, precompute_features
from src.models import get_model, get_meta_learner
from src.train import setup_logging, train_model, train_meta_learner


def main():
    # Configuration
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config.yaml')
    config = load_config(config_path)

    # Setup
    set_seed(config["data"]["seed"])
    device = get_device(config["device"])
    print(f"Using device: {device}")

    # Setup logging
    setup_logging("logs", "baseline_training")

    # Data paths
    data_config = config["data"]
    base_path = data_config["base_path"]
    train_path = os.path.join(base_path, "train")
    val_path = os.path.join(base_path, "val")
    test_path = os.path.join(base_path, "test")
    cache_dir = os.path.join(base_path, "cache_v2")

    # Check if data exists
    if not os.path.exists(train_path):
        print(f"ERROR: Training data not found at {train_path}")
        print("Please ensure your dataset is properly organized in the 'data' directory")
        print("Expected structure:")
        print("data/")
        print("├── train/")
        print("│   ├── real/")
        print("│   └── fake/")
        print("├── val/")
        print("│   ├── real/")
        print("│   └── fake/")
        print("└── test/")
        print("    ├── real/")
        print("    └── fake/")
        return

    # Load data
    print("Loading data paths...")
    train_paths, train_labels = load_paths_labels(train_path)
    val_paths, val_labels = load_paths_labels(val_path)
    test_paths, test_labels = load_paths_labels(test_path)

    print("Train:", Counter(train_labels))
    print("Val:", Counter(val_labels))
    print("Test:", Counter(test_labels))

    # Precompute features if needed
    if not os.path.exists(cache_dir) or len(os.listdir(cache_dir)) < len(train_paths) + len(val_paths) + len(test_paths):
        precompute_features(train_paths, train_labels, cache_dir, "train")
        precompute_features(val_paths, val_labels, cache_dir, "val")
        precompute_features(test_paths, test_labels, cache_dir, "test")

    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        config, train_paths, train_labels, val_paths, val_labels, test_paths, test_labels
    )

    # Train individual models
    models_config = config["models"]
    results = {}
    meta_features = []

    for model_key in models_config:
        print(f"\n{'='*50}")
        print(f"TRAINING {model_key.upper()}")
        print(f"{'='*50}")

        model = get_model(models_config[model_key], device)
        best_auc, best_probs, labels = train_model(
            model, train_loader, val_loader, config, device, model_key, "checkpoints"
        )

        results[model_key] = best_auc
        meta_features.append(best_probs.reshape(-1, 1))

    # Train meta learner
    print(f"\n{'='*50}")
    print("TRAINING META LEARNER")
    print(f"{'='*50}")

    X_meta = np.hstack(meta_features)
    y_meta = labels
    meta_auc, meta_probs = train_meta_learner(X_meta, y_meta, config, device, "checkpoints")

    results["meta"] = meta_auc

    # Final results
    print(f"\n{'='*50}")
    print("FINAL RESULTS")
    print(f"{'='*50}")
    for k, v in results.items():
        print(f"{k}: AUC={v:.4f}")

    # Save final predictions
    np.save("checkpoints/meta_val_probs.npy", meta_probs)


if __name__ == "__main__":
    main()