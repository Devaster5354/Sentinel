"""
Model definitions for Deepfake Detection
Research Paper: Advanced Deepfake Detection Using Multi-Modal Features and Ensemble Learning
"""

import torch
import torch.nn as nn
import timm


class BaseModel(nn.Module):
    """Base model wrapper for different architectures."""

    def __init__(self, model_name: str, pretrained: bool = True, num_classes: int = 1):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.model(x)


class MetaMLP(nn.Module):
    """Meta learner for ensemble stacking."""

    def __init__(self, input_size: int, hidden_dims: list = [32, 16], dropout: float = 0.25):
        super().__init__()
        layers = []
        prev_dim = input_size
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def get_model(model_config: dict, device: torch.device):
    """Factory function to create models."""
    model_name = model_config["name"]
    pretrained = model_config.get("pretrained", True)

    model = BaseModel(model_name, pretrained=pretrained)
    model = model.to(device)

    # Enable channels_last for better performance
    if hasattr(model, 'model'):
        model.model = model.model.to(memory_format=torch.channels_last)

    return model


def get_meta_learner(input_size: int, config: dict, device: torch.device):
    """Create meta learner."""
    meta_config = config["meta_learner"]
    model = MetaMLP(input_size, meta_config["hidden_dims"], meta_config["dropout"])
    return model.to(device)