"""The modulation-classifier CNN (Stage 5).

A compact 1-D convolutional network over the IQ frame: the two input channels
are I and Q, and the convolutions learn temporal/spectral features of the
waveform directly from raw samples (no hand-engineered features -- that's the
point of the capstone). It's in the spirit of the VT-CNN2 baseline from the
RadioML papers, sized to train quickly on a single GPU (or CPU for the smoke
tests).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ModulationCNN(nn.Module):
    def __init__(self, n_classes: int, n_samples: int = 128, width: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, width, kernel_size=7, padding=3),
            nn.BatchNorm1d(width), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(width, width * 2, kernel_size=5, padding=2),
            nn.BatchNorm1d(width * 2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(width * 2, width * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(width * 2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),                # -> (B, 2*width, 1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 2, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, N) -> logits (B, n_classes)
        return self.classifier(self.features(x))


def build_model(n_classes: int, n_samples: int = 128, **kw) -> ModulationCNN:
    return ModulationCNN(n_classes, n_samples=n_samples, **kw)
