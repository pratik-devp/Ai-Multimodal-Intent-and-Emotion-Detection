"""
Audio Encoder Module: Speech Foundation Projector & Spectrogram Encoders.
Maps 768-dimensional Wav2Vec 2.0 contextual representations into hidden_dim (256).
"""

import torch
import torch.nn as nn


class AudioEncoder(nn.Module):
    """
    Speech Foundation Projector for Pretrained Wav2Vec 2.0 representations.
    Maps (B, 768) -> (B, hidden_dim) via non-linear residual projection with LayerNorm.
    """
    def __init__(self, in_features=768, hidden_dim=256):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

    def forward(self, audio):
        if audio.dim() > 2:
            audio = audio.flatten(1)
        return self.project(audio)
