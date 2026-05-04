#!/usr/bin/env python3
"""
Data Preparation Script
Helps set up the expected data directory structure for the deepfake detection project.
"""

import os
import shutil
from pathlib import Path


def create_data_structure():
    """Create the expected data directory structure."""
    data_dir = Path("data")
    structure = {
        "data/train/real": "Put real training images here",
        "data/train/fake": "Put fake training images here",
        "data/val/real": "Put real validation images here",
        "data/val/fake": "Put fake validation images here",
        "data/test/real": "Put real test images here",
        "data/test/fake": "Put fake test images here",
        "data/cache_v2": "Precomputed features will be stored here"
    }

    print("Creating data directory structure...")
    for path, description in structure.items():
        Path(path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {path}/")

    # Create README for data directory
    readme_content = """# Data Directory Structure

This directory should contain your deepfake detection dataset organized as follows:

## Required Structure:
```
data/
├── train/
│   ├── real/     # Real training images (.jpg, .jpeg, .png)
│   └── fake/     # Fake training images (.jpg, .jpeg, .png)
├── val/
│   ├── real/     # Real validation images (.jpg, .jpeg, .png)
│   └── fake/     # Fake validation images (.jpg, .jpeg, .png)
├── test/
│   ├── real/     # Real test images (.jpg, .jpeg, .png)
│   └── fake/     # Fake test images (.jpg, .jpeg, .png)
└── cache_v2/     # Auto-generated cache (don't modify)
```

## Supported Formats:
- JPEG (.jpg, .jpeg)
- PNG (.png)

## Notes:
- Images should be face-focused for best results
- The system will automatically detect faces if needed
- Cache will be generated automatically on first run
- For GitHub upload, this directory can be empty (users will add their own data)

## Preprocessing:
The system performs:
- Face detection using Haar cascades
- FFT frequency analysis
- Edge detection
- High-frequency feature extraction
"""

    with open("data/README.md", "w", encoding="utf-8") as f:
        f.write(readme_content)

    print("\n✓ Created data/README.md with instructions")
    print("\n🎉 Data structure setup complete!")
    print("\nNext steps:")
    print("1. Add your images to the appropriate directories")
    print("2. Run: python validate.py")
    print("3. Run: python scripts/train_baseline.py")


def check_data_integrity():
    """Check if data is properly organized."""
    data_dir = Path("data")
    if not data_dir.exists():
        print("❌ Data directory not found")
        return False

    required_dirs = [
        "data/train/real",
        "data/train/fake",
        "data/val/real",
        "data/val/fake"
    ]

    missing_dirs = []
    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            missing_dirs.append(dir_path)

    if missing_dirs:
        print("❌ Missing directories:")
        for d in missing_dirs:
            print(f"   - {d}")
        return False

    # Count images
    total_images = 0
    for dir_path in required_dirs:
        count = len(list(Path(dir_path).glob("*.jpg"))) + \
                len(list(Path(dir_path).glob("*.jpeg"))) + \
                len(list(Path(dir_path).glob("*.png")))
        print(f"✓ {dir_path}: {count} images")
        total_images += count

    if total_images == 0:
        print("⚠️  No images found. Please add your dataset.")
        return False

    print(f"\n✓ Total images found: {total_images}")
    return True


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        print("Checking data integrity...")
        check_data_integrity()
    else:
        create_data_structure()