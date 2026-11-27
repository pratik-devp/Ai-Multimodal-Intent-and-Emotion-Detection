"""
Unified Tri-Modal Multitask Emotion & Intention Classifier.
Jointly predicts Speaker Emotion (7 classes) and Communicative Intention (7 classes)
with deep supervision via unimodal auxiliary heads.
"""

import torch
import torch.nn as nn
from .text_encoder import TextEncoder
from .video_encoder import VideoEncoder
from .audio_encoder import AudioEncoder
from .fusion import TriModalAttentionFusion


class TriModalEmotionIntentClassifier(nn.Module):
    """
    Unified Tri-Modal Multi-Task Classifier: Text + Face Video + Speech Audio.
    Jointly predicts Emotion (7 classes) and Communicative Intention (7 classes).
    Deeply supervised with auxiliary losses on all three individual modalities.
    """
    def __init__(self, hidden_dim=256, num_emotions=7, num_intents=7, freeze_text=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.text_encoder = TextEncoder(hidden_dim, freeze_text=freeze_text)
        self.video_encoder = VideoEncoder(hidden_dim)
        self.audio_encoder = AudioEncoder(768, hidden_dim)

        self.fusion = TriModalAttentionFusion(hidden_dim, num_heads=4)

        # Primary Fused Emotion Head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_emotions),
        )

        # Dedicated Unimodal Emotion Classification Heads for Auxiliary Supervision
        self.text_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_emotions),
        )
        self.video_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_emotions),
        )
        self.audio_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_emotions),
        )

        # Communicative Intention Head
        self.intent_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_intents),
        )

    def forward(self, input_ids, attention_mask, frames, audio, is_video_present=None, is_audio_present=None):
        if is_video_present is None:
            is_video_present = (frames.abs().sum(dim=[1, 2, 3, 4]) > 1e-4).float().unsqueeze(1)
        if audio is None:
            audio = torch.zeros(frames.size(0), 768, device=frames.device)
            is_audio_present = torch.zeros(frames.size(0), 1, device=frames.device)
        elif is_audio_present is None:
            is_audio_present = (audio.abs().sum(dim=-1, keepdim=True) > 1e-4).float()

        # 1. Modality Encoding
        text_feat = self.text_encoder(input_ids, attention_mask)
        video_feat = self.video_encoder(frames)
        audio_feat = self.audio_encoder(audio)

        # 2. Auxiliary Unimodal Predictions (Deep Supervision)
        text_emo_logits = self.text_classifier(text_feat)
        video_emo_logits = self.video_classifier(video_feat)
        audio_emo_logits = self.audio_classifier(audio_feat)

        # 3. Tri-Modal Attention Gated Fusion
        fused_feat, (a_txt, a_vid, a_aud) = self.fusion(
            text_feat, video_feat, audio_feat, is_video_present, is_audio_present
        )

        # 4. Joint Multi-Task Heads
        fused_emo_logits = self.classifier(fused_feat)
        fused_intent_logits = self.intent_classifier(fused_feat)

        return {
            "fused_emo_logits": fused_emo_logits,
            "fused_intent_logits": fused_intent_logits,
            "text_emo_logits": text_emo_logits,
            "video_emo_logits": video_emo_logits,
            "audio_emo_logits": audio_emo_logits,
            "fused_feat": fused_feat,
            "a_txt": a_txt,
            "a_vid": a_vid,
            "a_aud": a_aud,
        }
