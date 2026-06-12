"""
Model definitions for GTSRB traffic-sign classification.

These architectures follow the ones I implemented for my MSc Advanced Machine
Learning coursework (Tampere University): a fully-connected MLP baseline, the
same MLP with batch normalisation, and a small two-block convolutional network.
The original exercise versions hard-coded the flattened CNN dimension and a
single input channel; here the convolutional feature size is inferred
automatically so the network runs correctly on RGB inputs of any size.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Fully-connected baseline: flatten -> 100 -> 100 -> num_classes."""

    def __init__(self, image_size=64, in_channels=3, num_classes=2, batch_norm=False):
        super().__init__()
        in_features = in_channels * image_size * image_size
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features, 100)
        self.fc2 = nn.Linear(100, 100)
        self.fc3 = nn.Linear(100, num_classes)
        self.relu = nn.ReLU()
        self.batch_norm = batch_norm
        if batch_norm:
            self.bn1 = nn.BatchNorm1d(100)
            self.bn2 = nn.BatchNorm1d(100)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        if self.batch_norm:
            x = self.bn1(x)
        x = self.relu(x)
        x = self.fc2(x)
        if self.batch_norm:
            x = self.bn2(x)
        x = self.relu(x)
        return self.fc3(x)  # raw logits; CrossEntropyLoss applies softmax


class CNN(nn.Module):
    """Two convolutional blocks (conv -> ReLU -> max-pool) then a linear head.

    Mirrors my coursework CNN: Conv(3->10, k3, s2) and Conv(10->10, k3, s2),
    each followed by 2x2 max-pooling. The flattened feature size is computed
    once from a dummy forward pass so the head matches the input resolution.
    """

    def __init__(self, image_size=64, in_channels=3, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 10, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(10, 10, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            flat_dim = self.features(dummy).shape[1]
        self.classifier = nn.Linear(flat_dim, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_model(name, image_size=64, in_channels=3, num_classes=2):
    name = name.lower()
    if name == "mlp":
        return MLP(image_size, in_channels, num_classes, batch_norm=False)
    if name == "mlp_bn":
        return MLP(image_size, in_channels, num_classes, batch_norm=True)
    if name == "cnn":
        return CNN(image_size, in_channels, num_classes)
    raise ValueError(f"Unknown model '{name}'. Choose from: mlp, mlp_bn, cnn.")
