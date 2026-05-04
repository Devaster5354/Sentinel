"""
Data loading and preprocessing for Deepfake Detection
Research Paper: Advanced Deepfake Detection Using Multi-Modal Features and Ensemble Learning
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import Counter
from tqdm import tqdm

from .utils import get_cache_path, detect_face, get_edges, compute_fft, safe_resize, get_high_freq_fast


class DeepfakeDataset(Dataset):
    """Dataset for deepfake detection with multi-modal features."""

    def __init__(self, paths: list, labels: list, transform=None, multi_view: bool = False,
                 img_size: int = 224, cache_dir: str = None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
        self.multi_view = multi_view
        self.img_size = img_size
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.paths)

    def load_cached(self, path: str):
        """Load precomputed features from cache."""
        data = np.load(get_cache_path(path, self.cache_dir))
        face = data["face"]  # (H,W,3) RGB uint8
        fft = data["fft"]    # (H,W) float32
        edge = data["edge"]  # (H,W) float32

        # Expand fft/edge to 3 channels for Albumentations
        fft3 = np.stack([fft, fft, fft], axis=-1)    # (H,W,3)
        edge3 = np.stack([edge, edge, edge], axis=-1) # (H,W,3)
        return face, fft3, edge3

    def process(self, face: np.ndarray, fft3: np.ndarray, edge3: np.ndarray):
        """Apply transformations and return tensors."""
        if self.transform:
            out = self.transform(image=face, fft=fft3, edge=edge3)
            face_t = out["image"]              # (3,H,W) normalized
            fft_t = out["fft"][0:1]           # (1,H,W) take 1 channel
            edge_t = out["edge"][0:1]         # (1,H,W)
        else:
            # Fallback
            face_t = torch.from_numpy(face.transpose(2, 0, 1)).float() / 255.0
            fft_t = torch.from_numpy(fft3[..., 0]).unsqueeze(0).float()
            edge_t = torch.from_numpy(edge3[..., 0]).unsqueeze(0).float()
        return face_t, fft_t, edge_t

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        label = self.labels[idx]

        face, fft3, edge3 = self.load_cached(path)

        if self.multi_view:
            img1, fft1, edge1 = self.process(face.copy(), fft3.copy(), edge3.copy())
            img2, fft2, edge2 = self.process(face.copy(), fft3.copy(), edge3.copy())
            return (img1, fft1, edge1), (img2, fft2, edge2), torch.tensor(label)

        else:
            img, fft, edge = self.process(face, fft3, edge3)
            return img, fft, edge, torch.tensor(label)


class AdvancedDataset(Dataset):
    """Advanced dataset for production models."""

    def __init__(self, paths: list, labels: list, img_size: int = 224, cache_dir: str = None):
        self.paths = paths
        self.labels = labels
        self.img_size = img_size
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        while True:  # Fallback loop for robustness
            try:
                data = np.load(get_cache_path(self.paths[idx], self.cache_dir))
                img = safe_resize(data["face"], (self.img_size, self.img_size)).astype(np.float32) / 255.0
                hf = get_high_freq_fast(img)

                img_t = torch.from_numpy(img).permute(2, 0, 1)
                hf_t = torch.from_numpy(hf).permute(2, 0, 1)
                label = torch.tensor(self.labels[idx], dtype=torch.float32)

                return img_t, hf_t, label

            except Exception as e:
                print(f"[DATA ERROR] Skipping idx {idx}: {e}")
                idx = (idx + 1) % len(self.paths)


def load_paths_labels(folder: str) -> tuple:
    """Load image paths and labels from directory."""
    paths, labels = [], []
    for cls in ["real", "fake"]:
        class_path = os.path.join(folder, cls)
        if not os.path.exists(class_path):
            continue
        for file in os.listdir(class_path):
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(class_path, file))
                labels.append(0 if cls == "real" else 1)
    return paths, labels


def create_augmentations(config: dict):
    """Create augmentation pipelines."""
    aug_config = config["augmentation"]

    train_aug = A.Compose([
        A.HorizontalFlip(p=aug_config["horizontal_flip"]),
        A.Rotate(limit=aug_config["rotate_limit"], p=0.4),
        A.RandomResizedCrop(size=(config["data"]["img_size"], config["data"]["img_size"]),
                           scale=aug_config["random_resized_crop_scale"], p=0.5),
        A.RandomBrightnessContrast(p=aug_config["brightness_contrast"]),
        A.ColorJitter(p=aug_config["color_jitter"]),
        A.GaussianBlur(blur_limit=aug_config["gaussian_blur"][:2], p=aug_config["gaussian_blur"][2]),
        A.GaussNoise(std_range=aug_config["gauss_noise"][:2], p=aug_config["gauss_noise"][2]),
        A.ImageCompression(quality_range=aug_config["compression"][:2], p=aug_config["compression"][2]),
        A.CoarseDropout(num_holes_range=aug_config["coarse_dropout"][:2],
                       hole_height_range=aug_config["coarse_dropout"][2:4],
                       hole_width_range=aug_config["coarse_dropout"][2:4],
                       p=aug_config["coarse_dropout"][4]),
        A.Normalize(mean=(0.5,) * 3, std=(0.5,) * 3),
        ToTensorV2(),
    ], additional_targets={"fft": "image", "edge": "image"})

    val_aug = A.Compose([
        A.Resize(config["data"]["img_size"], config["data"]["img_size"]),
        A.Normalize(mean=(0.5,) * 3, std=(0.5,) * 3),
        ToTensorV2(),
    ], additional_targets={"fft": "image", "edge": "image"})

    return train_aug, val_aug


def create_dataloaders(config: dict, train_paths: list, train_labels: list,
                       val_paths: list, val_labels: list, test_paths: list = None,
                       test_labels: list = None, advanced: bool = False):
    """Create data loaders with proper configuration."""
    data_config = config["data"]
    cache_dir = os.path.join(data_config["base_path"], "cache_v2")

    if advanced:
        train_dataset = AdvancedDataset(train_paths, train_labels,
                                       img_size=data_config["img_size"], cache_dir=cache_dir)
        val_dataset = AdvancedDataset(val_paths, val_labels,
                                     img_size=data_config["img_size"], cache_dir=cache_dir)
        if test_paths:
            test_dataset = AdvancedDataset(test_paths, test_labels,
                                          img_size=data_config["img_size"], cache_dir=cache_dir)
    else:
        train_aug, val_aug = create_augmentations(config)
        train_dataset = DeepfakeDataset(train_paths, train_labels, train_aug, multi_view=True,
                                       img_size=data_config["img_size"], cache_dir=cache_dir)
        val_dataset = DeepfakeDataset(val_paths, val_labels, val_aug,
                                     img_size=data_config["img_size"], cache_dir=cache_dir)
        if test_paths:
            test_dataset = DeepfakeDataset(test_paths, test_labels, val_aug,
                                          img_size=data_config["img_size"], cache_dir=cache_dir)

    # Weighted sampler for balanced training
    counts = np.bincount(train_labels)
    weights = 1. / counts
    sample_weights = [weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = DataLoader(
        train_dataset,
        batch_size=data_config["batch_size"],
        sampler=sampler,
        num_workers=data_config["num_workers"],
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=data_config["batch_size"],
        shuffle=False,
        num_workers=data_config["num_workers"],
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    test_loader = None
    if test_paths:
        test_loader = DataLoader(
            test_dataset,
            batch_size=data_config["batch_size"],
            shuffle=False,
            num_workers=data_config["num_workers"],
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        )

    return train_loader, val_loader, test_loader


def precompute_features(paths: list, labels: list, cache_dir: str, name: str):
    """Precompute and cache features for efficiency."""
    print(f"\n🔄 Precomputing {name} (face + fft + edge)...")
    new_cnt = 0
    for path, label in tqdm(zip(paths, labels), total=len(paths)):
        cache_path = get_cache_path(path, cache_dir)
        if os.path.exists(cache_path):
            continue
        img = cv2.imread(path)
        if img is None:
            continue
        face_bgr = detect_face(img)
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

        fft = compute_fft(face_rgb)
        edge = get_edges(face_rgb)

        np.savez_compressed(
            cache_path,
            face=face_rgb,
            fft=fft,
            edge=edge,
            label=label
        )
        new_cnt += 1

    print(f"{name} done. New cached: {new_cnt}")