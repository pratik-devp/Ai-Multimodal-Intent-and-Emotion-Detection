"""
Fusion Module: Tri-Modal Cross-Attention with 3-Way Dynamic Softmax Gating.
Text serves as the Query anchor; Face Video and Speech Audio serve as Keys & Values.
Integrates learnable missing-modality embeddings for video and audio robustness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TriModalAttentionFusion(nn.Module):
    """
    Tri-Modal Cross-Attention Fusion with 3-Way Dynamic Softmax Gating.
    Text serves as Query anchor; Face Video and Speech Audio serve as Keys & Values.
    """
    def __init__(self, hidden_dim=256, num_heads=4):
        super().__init__()
        self.attn_vid = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.attn_aud = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)

        self.missing_video_embed = nn.Parameter(torch.randn(1, hidden_dim))
        self.missing_audio_embed = nn.Parameter(torch.randn(1, hidden_dim))

        self.gate = nn.Linear(hidden_dim * 3, 3)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, text_feat, video_feat, audio_feat, is_video_present, is_audio_present):
        # Replace missing modality representations with learnable parameters
        video_feat_active = video_feat * is_video_present + self.missing_video_embed * (1.0 - is_video_present)
        audio_feat_active = audio_feat * is_audio_present + self.missing_audio_embed * (1.0 - is_audio_present)

        q = text_feat.unsqueeze(1)
        kv_vid = video_feat_active.unsqueeze(1)
        kv_aud = audio_feat_active.unsqueeze(1)

        # Cross-Modal Alignment
        vid_aligned, _ = self.attn_vid(q, kv_vid, kv_vid)
        aud_aligned, _ = self.attn_aud(q, kv_aud, kv_aud)

        vid_aligned = vid_aligned.squeeze(1)
        aud_aligned = aud_aligned.squeeze(1)

        # 3-Way Dynamic Softmax Gating
        gate_input = torch.cat([text_feat, vid_aligned, aud_aligned], dim=1)
        gate_logits = self.gate(gate_input)
        alpha = F.softmax(gate_logits, dim=1)

        # Dynamic Masking for missing modalities
        a_txt = alpha[:, 0:1]
        a_vid = alpha[:, 1:2] * is_video_present
        a_aud = alpha[:, 2:3] * is_audio_present

        # Re-normalize weights so active modalities sum to 1.0
        total_alpha = a_txt + a_vid + a_aud + 1e-9
        a_txt = a_txt / total_alpha
        a_vid = a_vid / total_alpha
        a_aud = a_aud / total_alpha

        # Gated Fusion
        fused = a_txt * text_feat + a_vid * vid_aligned + a_aud * aud_aligned
        fused = self.norm(fused)

        return fused, (a_txt, a_vid, a_aud)
