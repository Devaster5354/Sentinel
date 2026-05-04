"""
Utility functions for Deepfake Detection Project
Research Paper: Advanced Deepfake Detection Using Multi-Modal Features and Ensemble Learning
"""

import os
import random
import numpy as np
import torch
import cv2
import yaml
from pathlib import Path


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_device(device_str: str = "auto") -> torch.device:
    """Get torch device, preferring CUDA."""
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif device_str == "cpu":
        return torch.device("cpu")
    else:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str):
    """Ensure directory exists."""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_cache_path(img_path: str, cache_dir: str) -> str:
    """Get cache file path for image."""
    fname = os.path.basename(img_path)
    return os.path.join(cache_dir, fname + ".npz")


def detect_face(image: np.ndarray, scale_factor: float = 1.2, min_neighbors: int = 6,
                min_size: tuple = (30, 30)) -> np.ndarray:
    """Detect face in image using Haar cascades."""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size
        )
        if len(faces) > 0:
            faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
            x, y, w, h = faces[0]
            margin = int(0.25 * w)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(image.shape[1], x + w + margin)
            y2 = min(image.shape[0], y + h + margin)
            face = image[y1:y2, x1:x2]
            if face.size > 0:
                return face
        return image
    except Exception as e:
        print(f"Face detection error: {e}")
        return image


def get_edges(image_rgb: np.ndarray) -> np.ndarray:
    """Compute edge features using Canny."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return edges.astype(np.float32) / 255.0


def compute_fft(image_rgb: np.ndarray) -> np.ndarray:
    """Compute FFT features."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = 20 * np.log(np.abs(fshift) + 1)
    h, w = mag.shape
    cx, cy = h // 2, w // 2
    mask = int(0.1 * h)
    mag[cx - mask:cx + mask, cy - mask:cy + mask] = 0
    mag = cv2.normalize(mag, None, 0, 1, cv2.NORM_MINMAX)
    return mag.astype(np.float32)


def get_high_freq_fast(img: np.ndarray) -> np.ndarray:
    """Compute high-frequency features."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    hf = img - blur + 0.5
    np.clip(hf, 0, 1, out=hf)
    return hf


def safe_resize(image: np.ndarray, size: tuple) -> np.ndarray:
    """Safely resize image."""
    try:
        return cv2.resize(image, size)
    except Exception as e:
        print(f"Resize error: {e}")
        return np.zeros((size[0], size[1], 3), dtype=np.uint8)