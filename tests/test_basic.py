"""
Unit tests for Deepfake Detection Research
Research Paper: Advanced Deepfake Detection Using Multi-Modal Features and Ensemble Learning
"""

import pytest
import numpy as np
import torch
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import set_seed, get_device, detect_face, get_edges, compute_fft
from models import BaseModel, MetaMLP, get_model
from data import load_paths_labels


class TestUtils:
    """Test utility functions."""

    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        a = np.random.rand(5)
        set_seed(42)
        b = np.random.rand(5)
        assert np.allclose(a, b), "Seed setting should produce reproducible results"

    def test_get_device(self):
        """Test device selection."""
        device = get_device()
        assert isinstance(device, torch.device)
        # Should prefer CUDA if available
        if torch.cuda.is_available():
            assert device.type == "cuda"
        else:
            assert device.type == "cpu"

    def test_detect_face(self):
        """Test face detection function."""
        # Create a dummy image
        dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = detect_face(dummy_img)
        assert isinstance(result, np.ndarray)
        assert result.shape[-1] == 3  # Should be RGB

    def test_get_edges(self):
        """Test edge detection."""
        dummy_rgb = np.random.rand(224, 224, 3).astype(np.float32)
        edges = get_edges(dummy_rgb)
        assert edges.shape == (224, 224)
        assert edges.dtype == np.float32
        assert np.all((edges >= 0) & (edges <= 1))

    def test_compute_fft(self):
        """Test FFT computation."""
        dummy_rgb = np.random.rand(224, 224, 3).astype(np.float32)
        fft_result = compute_fft(dummy_rgb)
        assert fft_result.shape == (224, 224)
        assert fft_result.dtype == np.float32


class TestModels:
    """Test model architectures."""

    def test_base_model_creation(self):
        """Test base model instantiation."""
        device = torch.device("cpu")  # Use CPU for testing
        model = BaseModel("xception", pretrained=False)
        assert isinstance(model, torch.nn.Module)

        # Test forward pass
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.shape[1] == 1  # Binary classification

    def test_meta_mlp(self):
        """Test meta learner MLP."""
        model = MetaMLP(input_size=3, hidden_dims=[16, 8])
        assert isinstance(model, torch.nn.Module)

        # Test forward pass
        x = torch.randn(10, 3)
        output = model(x)
        assert output.shape == (10, 1)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_model_cuda(self):
        """Test model CUDA compatibility."""
        device = torch.device("cuda")
        model = BaseModel("xception", pretrained=False)
        model = model.to(device)

        x = torch.randn(1, 3, 224, 224).to(device)
        output = model(x)
        assert output.is_cuda


class TestData:
    """Test data loading functions."""

    def test_load_paths_labels_empty_dir(self, tmp_path):
        """Test loading from empty directory."""
        # Create empty directories
        real_dir = tmp_path / "real"
        fake_dir = tmp_path / "fake"
        real_dir.mkdir()
        fake_dir.mkdir()

        paths, labels = load_paths_labels(str(tmp_path))
        assert len(paths) == 0
        assert len(labels) == 0

    def test_load_paths_labels_with_files(self, tmp_path):
        """Test loading with actual image files."""
        # Create directories
        real_dir = tmp_path / "real"
        fake_dir = tmp_path / "fake"
        real_dir.mkdir()
        fake_dir.mkdir()

        # Create dummy image files
        for i in range(3):
            (real_dir / f"real_{i}.jpg").write_bytes(b"dummy_jpg_content")
            (fake_dir / f"fake_{i}.jpg").write_bytes(b"dummy_jpg_content")

        paths, labels = load_paths_labels(str(tmp_path))
        assert len(paths) == 6
        assert len(labels) == 6
        assert sum(labels) == 3  # 3 fake labels (1)
        assert sum(1 - np.array(labels)) == 3  # 3 real labels (0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])