#!/usr/bin/env python3
"""
Validation Script for Deepfake Detection Setup
"""

import os
import sys
import torch

# Add src to path
sys.path.append('src')

def test_imports():
    """Test all imports work."""
    try:
        from src.utils import set_seed, load_config, get_device
        from src.data import DeepfakeDataset, AdvancedDataset
        from src.models import BaseModel, MetaMLP, get_model
        from src.train import train_one_epoch, evaluate
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_config():
    """Test configuration loading."""
    try:
        from src.utils import load_config
        config = load_config('configs/config.yaml')
        print("✓ Configuration loaded")
        print(f"  - Epochs: {config['training']['epochs']}")
        print(f"  - Batch size: {config['data']['batch_size']}")
        print(f"  - Workers: {config['data']['num_workers']}")
        return True
    except Exception as e:
        print(f"✗ Config error: {e}")
        return False

def test_device():
    """Test device setup."""
    try:
        from src.utils import get_device
        device = get_device()
        print(f"✓ Device: {device}")
        if torch.cuda.is_available():
            print(f"  - CUDA available: {torch.cuda.get_device_name()}")
        return True
    except Exception as e:
        print(f"✗ Device error: {e}")
        return False

def main():
    print("Deepfake Detection Setup Validation")
    print("=" * 40)

    tests = [
        test_imports,
        test_config,
        test_device,
    ]

    passed = 0
    for test in tests:
        if test():
            passed += 1
        print()

    print(f"Results: {passed}/{len(tests)} tests passed")

    if passed == len(tests):
        print("🎉 Setup is ready for training!")
        print("\nTo start training:")
        print("  python scripts/train_baseline.py    # Baseline models")
        print("  python scripts/train_advanced.py    # Advanced models")
        print("  python main.py --mode full          # Full pipeline")
    else:
        print("❌ Please fix the issues above before training.")

if __name__ == "__main__":
    main()