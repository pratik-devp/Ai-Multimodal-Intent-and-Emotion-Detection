"""
Video Encoder Module: MobileNetV3-Small Multi-Frame Temporal Feature Extractor.
Processes 8-frame face crop sequences (8, 3, 224, 224) with temporal mean pooling.
"""

import torch
import torch.nn as nn
from torchvision import models


class VideoEncoder(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.backbone = mobilenet.features
        self.avgpool = mobilenet.avgpool
        self.project = nn.Sequential(
            nn.Linear(576, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, frames):
        B, T, C, H, W = frames.shape
        x = frames.view(B * T, C, H, W)
        feats = self.backbone(x)
        feats = self.avgpool(feats).flatten(1)
        proj_feats = self.project(feats)
        seq_feats = proj_feats.view(B, T, -1)
        video_emb = torch.mean(seq_feats, dim=1)
        return video_emb
