"""
================================================================================
Multimodal Emotion Classifier - Gradio Web Application
Architecture: DistilBERT + MobileNetV3-Small (8-Frame Temporal) + Cross-Attention
Extensible for: Audio Modality (Speech Prosody) & Dialogue Context History
================================================================================
"""

import os
import sys
import time
import wave
import subprocess
import traceback
import cv2
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from transformers import DistilBertTokenizer, DistilBertModel
import gradio as gr
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==============================================================================
# 1. Device Configuration & Global Constants
# ==============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[System] Active Compute Device: {DEVICE}")

LABEL2ID = {
    "neutral": 0,
    "joy": 1,
    "surprise": 2,
    "anger": 3,
    "sadness": 4,
    "disgust": 5,
    "fear": 6,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

EMOTION_EMOJIS = {
    "neutral": "😐 Neutral",
    "joy": "😄 Joy",
    "surprise": "😲 Surprise",
    "anger": "😡 Anger",
    "sadness": "😢 Sadness",
    "disgust": "🤢 Disgust",
    "fear": "😨 Fear",
}

EMOTION_COLORS = {
    "neutral": "#64748b",
    "joy": "#10b981",
    "surprise": "#f59e0b",
    "anger": "#ef4444",
    "sadness": "#3b82f6",
    "disgust": "#8b5cf6",
    "fear": "#ec4899",
}

# ==============================================================================
# Conversational Intention (Dialogue Act / Pragmatic Goal) Taxonomy
# ==============================================================================
INTENT_LABELS = {
    "inquire": "❓ Inquire / Question",
    "inform": "📢 Inform / Share",
    "praise": "👏 Praise / Compliment",
    "complain": "💢 Complain / Criticize",
    "agree": "🤝 Agree / Support",
    "direct": "🎯 Direct / Request",
    "empathize": "💙 Empathize / Comfort",
}
INTENT_KEYS = list(INTENT_LABELS.keys())
INTENT_COLORS = {
    "inquire": "#0284c7",    # Sky Blue
    "inform": "#475569",     # Slate
    "praise": "#059669",     # Emerald
    "complain": "#dc2626",   # Red
    "agree": "#7c3aed",      # Purple
    "direct": "#d97706",     # Amber
    "empathize": "#db2777",   # Pink
}
INTENT_DESCRIPTIONS = {
    "inquire": "Asking a question, seeking clarification, inquiring about information or checking understanding.",
    "inform": "Stating facts, sharing news, explaining what happened, or expressing a personal perspective.",
    "praise": "Complimenting someone, celebrating good news, offering praise, and expressing heartfelt appreciation.",
    "complain": "Expressing frustration, complaining about an issue, criticizing behavior, or venting dissatisfaction.",
    "agree": "Agreeing with the speaker, confirming plans, accepting proposals, acknowledging, and endorsing ideas.",
    "direct": "Giving an order, requesting assistance, demanding an action, instructing, or issuing a directive.",
    "empathize": "Showing empathy, offering reassurance, comforting someone in distress, and expressing deep sympathy.",
}

IMAGE_SIZE = 224
MAX_TEXT_LEN = 64
NUM_FRAMES = 8
HIDDEN_DIM = 256

IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Audio Spectrogram Parameters
AUDIO_STEPS = 128
AUDIO_SR = 16000
N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512
N_MELS = 80

def create_mel_filterbank(sr=AUDIO_SR, n_fft=N_FFT, n_mels=N_MELS, f_min=0.0, f_max=8000.0):
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    filters = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m != f_m_minus:
                filters[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus != f_m:
                filters[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    return torch.tensor(filters, dtype=torch.float32)

MEL_FB = create_mel_filterbank()
HANN_WINDOW = torch.hann_window(WIN_LENGTH)

# Initialize DistilBERT Tokenizer
TOKENIZER = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

# ==============================================================================
# 2. Model Architecture Definitions
# ==============================================================================
class TextEncoder(nn.Module):
    """Encodes text utterance via DistilBERT, combining First-Token & Mean Token Pooling."""
    def __init__(self, hidden_dim=HIDDEN_DIM, freeze_text=False):
        super().__init__()
        self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        if freeze_text:
            for p in self.distilbert.parameters():
                p.requires_grad = False
        else:
            for name, param in self.distilbert.named_parameters():
                if any(x in name for x in ["layer.4", "layer.5"]):
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        self.project = nn.Sequential(
            nn.Linear(self.distilbert.config.hidden_size * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, input_ids, attention_mask):
        out = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        first_token_emb = out.last_hidden_state[:, 0]

        mask_expanded = attention_mask.unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(out.last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        mean_emb = sum_embeddings / sum_mask

        text_emb = torch.cat([first_token_emb, mean_emb], dim=1)
        return self.project(text_emb)


class VideoEncoder(nn.Module):
    """Encodes multi-frame video sequence (T=8) using MobileNetV3-Small + Temporal Pooling."""
    def __init__(self, hidden_dim=HIDDEN_DIM):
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
        feats = self.avgpool(feats)
        feats = feats.flatten(1)
        proj_feats = self.project(feats)

        seq_feats = proj_feats.view(B, T, -1)
        video_emb = torch.mean(seq_feats, dim=1)
        return video_emb


class AudioEncoder(nn.Module):
    """
    Speech Foundation Projector for Pretrained Wav2Vec 2.0 representations.
    Maps (B, 768) -> (B, hidden_dim) via non-linear residual projection with LayerNorm.
    """
    def __init__(self, in_features=768, hidden_dim=HIDDEN_DIM):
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


class TriModalAttentionFusion(nn.Module):
    """
    Tri-Modal Cross-Attention Fusion with 3-Way Dynamic Softmax Gating.
    Text serves as Query anchor; Face Video and Speech Audio serve as Keys & Values.
    """
    def __init__(self, hidden_dim=HIDDEN_DIM, num_heads=4):
        super().__init__()
        self.attn_vid = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.attn_aud = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)

        self.missing_video_embed = nn.Parameter(torch.randn(1, hidden_dim))
        self.missing_audio_embed = nn.Parameter(torch.randn(1, hidden_dim))

        self.gate = nn.Linear(hidden_dim * 3, 3)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, text_feat, video_feat, audio_feat, is_video_present, is_audio_present):
        # Missing modality replacement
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

        # 3-Way Gating Logits
        gate_input = torch.cat([text_feat, vid_aligned, aud_aligned], dim=1)
        gate_logits = self.gate(gate_input)
        alpha = F.softmax(gate_logits, dim=1)

        # Dynamic Masking for missing modalities
        a_txt = alpha[:, 0:1]
        a_vid = alpha[:, 1:2] * is_video_present
        a_aud = alpha[:, 2:3] * is_audio_present

        # Re-normalize weights so they sum to 1.0
        total_alpha = a_txt + a_vid + a_aud + 1e-9
        a_txt = a_txt / total_alpha
        a_vid = a_vid / total_alpha
        a_aud = a_aud / total_alpha

        # Gated Fusion (Balanced without hardcoded text residual bias)
        fused = a_txt * text_feat + a_vid * vid_aligned + a_aud * aud_aligned
        fused = self.norm(fused)

        return fused, (a_txt, a_vid, a_aud)


class MultimodalEmotionClassifier(nn.Module):
    """Full End-to-End Model with Independent, Tri-Modal Fused, and Multitask Intent Classification Heads."""
    def __init__(self, hidden_dim=HIDDEN_DIM, num_classes=7, freeze_text=False):
        super().__init__()
        self.text_encoder = TextEncoder(hidden_dim, freeze_text=freeze_text)
        self.video_encoder = VideoEncoder(hidden_dim)
        self.audio_encoder = AudioEncoder(in_features=768, hidden_dim=hidden_dim)
        self.fusion = TriModalAttentionFusion(hidden_dim, num_heads=4)

        # Primary Fused Emotion Head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

        # Dedicated Unimodal Emotion Classification Heads (Fallbacks gracefully if loading older checkpoint)
        self.text_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )
        self.video_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )
        self.audio_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

        # Communicative Intention Head (Phase 2 Multitask Neural Head)
        self.intent_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids, attention_mask, frames, audio=None, is_video_present=None, is_audio_present=None):
        if is_video_present is None:
            is_video_present = (frames.abs().sum(dim=[1, 2, 3, 4]) > 1e-4).float().unsqueeze(1)
        if audio is None:
            audio = torch.zeros(frames.size(0), 768, device=frames.device)
            is_audio_present = torch.zeros(frames.size(0), 1, device=frames.device)
        elif is_audio_present is None:
            is_audio_present = (audio.abs().sum(dim=-1, keepdim=True) > 1e-4).float()

        text_feat = self.text_encoder(input_ids, attention_mask)
        video_feat = self.video_encoder(frames)
        audio_feat = self.audio_encoder(audio)

        fused, (a_t, a_v, a_a) = self.fusion(text_feat, video_feat, audio_feat, is_video_present, is_audio_present)
        logits = self.classifier(fused)
        return logits, (text_feat, video_feat, audio_feat, is_video_present, is_audio_present, a_t, a_v, a_a)


# ==============================================================================
# 3. Checkpoint Auto-Discovery & Loading
# ==============================================================================
def find_checkpoint():
    """Dynamically scan known directories, prioritizing Tri-Modal, Phase 2 Multitask, and face-crop checkpoints."""
    candidate_paths = [
        "C:/content/checkpoints/trimodal/checkpoint_trimodal_best.pt",
        "C:/content/checkpoints/multitask/checkpoint_multitask_best.pt",
        "C:/content/checkpoints/faces/checkpoint_aux_best.pt",
        "C:/content/checkpoints/faces/checkpoint_aux_epoch_5.pt",
        "C:/content/checkpoints/faces/checkpoint_face_best.pt",
        "C:/content/checkpoints/auxiliary/checkpoint_aux_best.pt",
        "C:/content/checkpoints/auxiliary/checkpoint_aux_epoch_5.pt",
        "C:/content/checkpoints/checkpoint_epoch_10.pt",
        "../checkpoints/checkpoint_epoch_10.pt",
        "./checkpoints/checkpoint_epoch_10.pt",
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            return os.path.abspath(p)
    return None


def find_blazeface_model():
    """Locate BlazeFace short-range TFLite model asset."""
    candidate_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "blaze_face_short_range.tflite"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "blaze_face_short_range.tflite"),
        r"C:\GW2\Edu\Research Paper\Model Code\001\models\blaze_face_short_range.tflite",
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            return os.path.abspath(p)
    return None


FACE_DETECTOR_PATH = find_blazeface_model()
FACE_DETECTOR = None
if FACE_DETECTOR_PATH and os.path.exists(FACE_DETECTOR_PATH):
    try:
        base_options = python.BaseOptions(model_asset_path=FACE_DETECTOR_PATH)
        options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.4)
        FACE_DETECTOR = vision.FaceDetector.create_from_options(options)
        print(f"[MediaPipe] BlazeFace detector initialized from: {FACE_DETECTOR_PATH}")
    except Exception as e:
        print(f"[MediaPipe] Could not create FaceDetector: {e}")
else:
    print("[MediaPipe] BlazeFace model not found; will use center cropping fallback.")


CHECKPOINT_PATH = find_checkpoint()
MODEL = MultimodalEmotionClassifier(hidden_dim=HIDDEN_DIM, num_classes=7, freeze_text=False).to(DEVICE)

if CHECKPOINT_PATH and os.path.exists(CHECKPOINT_PATH):
    print(f"[Model] Loading pre-trained weights from: {CHECKPOINT_PATH}")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    MODEL.load_state_dict(state_dict, strict=False)
    epoch_info = f" (Epoch {ckpt.get('epoch', 'N/A')})" if isinstance(ckpt, dict) and "epoch" in ckpt else ""
    has_tri = "audio_encoder.conv.0.weight" in state_dict
    has_neural_intent = "intent_classifier.0.weight" in state_dict or "intent_classifier.4.weight" in state_dict
    if has_tri:
        tag = " [True Tri-Modal: Text + Face + Audio Model]"
    elif has_neural_intent:
        tag = " [Joint Emotion + Intention Multitask Model]"
    else:
        tag = ""
    print(f"[Model] Checkpoint loaded successfully{epoch_info}{tag}!")
else:
    print("[Warning] No checkpoint file found on disk! Using randomly initialized model weights.")

MODEL.eval()

# ==============================================================================
# Multimodal Intent Decoder (Neural Multitask Head + Pragmatic Prior Fusion)
# ==============================================================================
class MultimodalIntentDecoder:
    """
    Decodes Communicative Intentions from the fused multimodal representation,
    leveraging the trained neural intent head alongside conversational pragmatic priors.
    """
    def __init__(self, model, tokenizer, device=DEVICE):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.intent_keys = INTENT_KEYS
        self.prototypes = None
        self._init_prototypes()

        # Pragmatic Emotion-to-Intent Influence Prior Matrix (7 emotions x 7 intents)
        # Rows: ['neutral', 'joy', 'surprise', 'anger', 'sadness', 'disgust', 'fear']
        # Cols: ['inquire', 'inform', 'praise', 'complain', 'agree', 'direct', 'empathize']
        self.emo_intent_prior = torch.tensor([
            [0.10, 0.45, 0.05, 0.05, 0.25, 0.05, 0.05],  # Neutral -> Inform / Agree
            [0.05, 0.10, 0.50, 0.00, 0.30, 0.00, 0.05],  # Joy -> Praise / Agree
            [0.45, 0.15, 0.15, 0.10, 0.05, 0.10, 0.00],  # Surprise -> Inquire / Inform
            [0.05, 0.05, 0.00, 0.60, 0.00, 0.25, 0.05],  # Anger -> Complain / Direct
            [0.10, 0.15, 0.00, 0.35, 0.05, 0.05, 0.30],  # Sadness -> Complain / Empathize
            [0.05, 0.05, 0.00, 0.65, 0.00, 0.20, 0.05],  # Disgust -> Complain / Direct
            [0.40, 0.10, 0.00, 0.10, 0.05, 0.30, 0.05],  # Fear -> Inquire / Direct
        ], dtype=torch.float32, device=device)

    def _init_prototypes(self):
        proto_list = []
        with torch.no_grad():
            for k in self.intent_keys:
                desc = INTENT_DESCRIPTIONS[k]
                encoding = self.tokenizer(desc, padding="max_length", truncation=True, max_length=MAX_TEXT_LEN, return_tensors="pt")
                inp = encoding["input_ids"].to(self.device)
                att = encoding["attention_mask"].to(self.device)
                emb = self.model.text_encoder(inp, att)
                emb = F.normalize(emb, p=2, dim=-1)
                proto_list.append(emb)
            self.prototypes = torch.cat(proto_list, dim=0)

    def predict(self, fused_feat, emotion_probs):
        # fused_feat: (1, hidden_dim)
        # emotion_probs: (1, 7)
        has_neural_intent = hasattr(self.model, "intent_classifier")
        if has_neural_intent:
            neural_logits = self.model.intent_classifier(fused_feat)
            prior_bias = torch.matmul(emotion_probs, self.emo_intent_prior) * 1.5
            total_logits = neural_logits + prior_bias
        else:
            norm_feat = F.normalize(fused_feat, p=2, dim=-1)
            sim_logits = torch.matmul(norm_feat, self.prototypes.T) * 6.0
            prior_bias = torch.matmul(emotion_probs, self.emo_intent_prior) * 3.5
            total_logits = sim_logits + prior_bias

        intent_probs = F.softmax(total_logits, dim=-1).squeeze(0)
        pred_idx = int(torch.argmax(intent_probs).item())
        pred_intent = self.intent_keys[pred_idx]
        conf = float(intent_probs[pred_idx].item())

        prob_dict = {
            INTENT_LABELS[k]: float(intent_probs[i].item())
            for i, k in enumerate(self.intent_keys)
        }
        return pred_intent, conf, prob_dict

INTENT_DECODER = MultimodalIntentDecoder(MODEL, TOKENIZER, device=DEVICE)

# ==============================================================================
# 4. Feature Extraction & Multi-Modal Preprocessing
# ==============================================================================
def resolve_media_path(media_input):
    """Safely extracts a valid filesystem filepath from Gradio media input."""
    if media_input is None:
        return None
    if isinstance(media_input, str):
        return media_input if os.path.exists(media_input) else None
    if isinstance(media_input, dict):
        for k in ["video", "path", "name", "file"]:
            if k in media_input and media_input[k] and isinstance(media_input[k], str) and os.path.exists(media_input[k]):
                return media_input[k]
    if hasattr(media_input, "path") and os.path.exists(str(media_input.path)):
        return str(media_input.path)
    if hasattr(media_input, "name") and os.path.exists(str(media_input.name)):
        return str(media_input.name)
    return None


def extract_frame_sequence(media_input, num_frames=NUM_FRAMES, image_size=IMAGE_SIZE):
    """
    Uniformly samples 8 frames from video or image, detects primary face with 25% padding
    using MediaPipe BlazeFace (with center crop fallback), and normalizes for MobileNetV3.
    Robust to WEBM, MP4, AVI, MOV, and static image formats (JPG, PNG, WEBP).
    Returns: (tensor_stack, primary_face_preview_numpy, face_detect_count)
    """
    path = resolve_media_path(media_input)
    if not path:
        return torch.zeros(num_frames, 3, image_size, image_size), None, 0

    print(f"[Media] Processing media file: {path}")

    raw_frames = []
    # 1. Try reading as an image first (photo upload or webcam snapshot)
    img = cv2.imread(path)
    if img is not None and img.size > 0:
        raw_frames = [img] * num_frames
    else:
        # 2. Try reading as video via OpenCV (read sequentially to support browser WEBM streams)
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                raw_frames.append(frame)
                if len(raw_frames) >= 600:  # Max 20s
                    break
            cap.release()

    if not raw_frames:
        print(f"[Media Warning] Could not decode frames from: {path}")
        return torch.zeros(num_frames, 3, image_size, image_size), None, 0

    total_frames = len(raw_frames)
    if total_frames < num_frames:
        frame_indices = list(range(total_frames)) + [total_frames - 1] * (num_frames - total_frames)
    else:
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()

    crops = []
    preview_face = None
    face_detect_count = 0

    for idx in frame_indices:
        frame = raw_frames[idx]
        H, W = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_crop = None

        if FACE_DETECTOR is not None:
            try:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                detection_result = FACE_DETECTOR.detect(mp_img)
                if detection_result.detections:
                    face_detect_count += 1
                    best_det = max(detection_result.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
                    bb = best_det.bounding_box

                    pad_x = int(bb.width * 0.25)
                    pad_y = int(bb.height * 0.25)

                    x1 = max(0, bb.origin_x - pad_x)
                    y1 = max(0, bb.origin_y - pad_y)
                    x2 = min(W, bb.origin_x + bb.width + pad_x)
                    y2 = min(H, bb.origin_y + bb.height + pad_y)

                    cropped = rgb[y1:y2, x1:x2]
                    if cropped.size > 0:
                        face_crop = cropped
            except Exception:
                face_crop = None

        if face_crop is None:
            # Center crop fallback
            short_dim = min(H, W)
            cy, cx = H // 2, W // 2
            y1 = max(0, cy - short_dim // 2)
            y2 = min(H, cy + short_dim // 2)
            x1 = max(0, cx - short_dim // 2)
            x2 = min(W, cx + short_dim // 2)
            face_crop = rgb[y1:y2, x1:x2]

        face_resized = cv2.resize(face_crop, (image_size, image_size))
        if preview_face is None:
            preview_face = face_resized.copy()

        tensor = IMAGE_TRANSFORM(face_resized.astype(np.float32) / 255.0)
        crops.append(tensor)

    print(f"[Media] Successfully extracted {len(crops)} frames. MediaPipe detected face in {face_detect_count}/{len(crops)} frames.")
    return torch.stack(crops, dim=0), preview_face, face_detect_count


FFMPEG_BIN = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools", "ffmpeg.exe"))
if not os.path.exists(FFMPEG_BIN):
    alt = os.path.abspath(os.path.join(os.path.dirname(__file__), "tools", "ffmpeg.exe"))
    FFMPEG_BIN = alt if os.path.exists(alt) else "ffmpeg"


WAV2VEC_MODEL = None

def get_wav2vec_model():
    global WAV2VEC_MODEL
    if WAV2VEC_MODEL is None:
        try:
            from transformers import Wav2Vec2Model
            WAV2VEC_MODEL = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(DEVICE)
            WAV2VEC_MODEL.eval()
            for p in WAV2VEC_MODEL.parameters():
                p.requires_grad = False
            print("[System] Pretrained Wav2Vec 2.0 speech foundation model loaded!")
        except Exception as e:
            print(f"[Warning] Could not load Wav2Vec 2.0 model: {e}")
    return WAV2VEC_MODEL


def extract_audio_sequence(media_input=None, audio_input=None):
    """
    Extracts 16kHz audio from video file, audio file, or microphone recording using ffmpeg.exe,
    and computes standardized 768-D Wav2Vec 2.0 foundation embedding.
    Returns: (audio_tensor, is_audio_present, audio_source_desc)
    """
    target_path = resolve_media_path(audio_input)
    source_type = "microphone / audio"
    if not target_path:
        target_path = resolve_media_path(media_input)
        source_type = "video soundtrack"

    if not target_path or not os.path.exists(target_path):
        return torch.zeros(768, dtype=torch.float32), False, "None (Using Learnable Fallback Embedding)"

    temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_audio")
    os.makedirs(temp_dir, exist_ok=True)
    temp_wav = os.path.join(temp_dir, f"temp_{int(time.time()*1000)}.wav")

    try:
        cmd = [
            FFMPEG_BIN,
            "-y",
            "-i", str(target_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            temp_wav
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
        if res.returncode != 0 or not os.path.exists(temp_wav) or os.path.getsize(temp_wav) < 100:
            return torch.zeros(768, dtype=torch.float32), False, "No audio stream found in media file"

        with wave.open(temp_wav, "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            data = wf.readframes(n_frames)

        if len(data) == 0:
            return torch.zeros(768, dtype=torch.float32), False, "Empty audio track"

        if sample_width == 2:
            audio_arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            audio_arr = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            audio_arr = np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

        if n_channels > 1:
            audio_arr = audio_arr.reshape(-1, n_channels).mean(axis=1)

        rms = float(np.sqrt(np.mean(audio_arr ** 2)))
        if rms < 1e-4:
            return torch.zeros(768, dtype=torch.float32), False, f"Near-silent audio (RMS: {rms:.4f})"

        wav_model = get_wav2vec_model()
        if wav_model is not None:
            norm_audio = (audio_arr - np.mean(audio_arr)) / (np.std(audio_arr) + 1e-6)
            inp_tensor = torch.from_numpy(norm_audio).unsqueeze(0).float().to(DEVICE)
            with torch.inference_mode():
                out = wav_model(inp_tensor)
                w2v_emb = out.last_hidden_state.mean(dim=1).squeeze(0).cpu()  # (768,)
            return w2v_emb.float(), True, f"Active 16kHz Wav2Vec 2.0 ({source_type}, RMS: {rms:.3f})"
        else:
            return torch.zeros(768, dtype=torch.float32), False, "Wav2Vec model unavailable"
    except Exception as e:
        print(f"[Audio Warning] {e}")
        return torch.zeros(768, dtype=torch.float32), False, f"Extraction Error: {e}"
    finally:
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except Exception:
                pass


# ==============================================================================
# 5. Core Multimodal Inference Pipeline
# ==============================================================================
@torch.no_grad()
def predict_multimodal(text, video_path=None, dialogue_history="", audio_path=None, image_path=None):
    """
    Main prediction logic handling text, video, speech audio, static image, and dialogue history.
    """
    try:
        has_text = bool(text and text.strip() != "")
        processed_text = text.strip() if has_text else ""
        has_history = bool(dialogue_history and dialogue_history.strip() != "")

        # Tokenize Text
        encoding = TOKENIZER(
            processed_text if has_text else "",
            padding="max_length",
            truncation=True,
            max_length=MAX_TEXT_LEN,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(DEVICE)
        attention_mask = encoding["attention_mask"].to(DEVICE)

        # Resolve Video / Image Media Input
        target_media = video_path if video_path else image_path
        frame_tensor, preview_face, face_count = extract_frame_sequence(target_media)
        frames = frame_tensor.unsqueeze(0).to(DEVICE)
        is_video_present = (frames.abs().sum(dim=[1, 2, 3, 4]) > 1e-4).float().unsqueeze(1)
        has_video = bool(target_media and is_video_present.item() > 0.5)

        # Resolve Audio Input (from standalone mic/file or extracted from video)
        audio_tensor, has_audio, audio_desc = extract_audio_sequence(media_input=video_path, audio_input=audio_path)
        audio = audio_tensor.unsqueeze(0).to(DEVICE)
        is_audio_present = torch.tensor([[1.0 if has_audio else 0.0]], dtype=torch.float32, device=DEVICE)

        # Guard: Check if all modalities are completely missing
        if not has_text and not has_video and not has_audio:
            empty_probs = {EMOTION_EMOJIS[ID2LABEL[i]]: 0.0 for i in range(len(ID2LABEL))}
            empty_intents = {k: 0.0 for k in INTENT_LABELS.values()}
            missing_badge = """
            <div style="background: #f8fafc; border: 2px dashed #94a3b8; border-radius: 12px; padding: 20px; text-align: center;">
                <div style="font-size: 16px; font-weight: 700; color: #475569;">⚠️ Missing Input</div>
                <div style="font-size: 13px; color: #64748b; margin-top: 4px;">Please provide at least one input modality (Text, Video/Photo, or Audio).</div>
            </div>
            """
            return missing_badge, empty_probs, empty_intents, "Missing Input", "Missing Input", "Missing Input", "Missing Input", "Missing Input", "Missing Input", "Missing Input", "Missing Input", None

        # 1. Base Modality Features
        text_feat = MODEL.text_encoder(input_ids, attention_mask)
        video_feat = MODEL.video_encoder(frames)
        audio_feat = MODEL.audio_encoder(audio)

        # 2. Modality-Specific Independent Predictions (using decoupled heads when available)
        if has_text:
            text_head = getattr(MODEL, "text_classifier", MODEL.classifier)
            text_logits = text_head(text_feat)
            text_probs = F.softmax(text_logits, dim=1).squeeze(0)
            text_pred_id = int(torch.argmax(text_probs).item())
            text_label_str = ID2LABEL[text_pred_id].upper()
            text_conf_pct = f"{float(text_probs[text_pred_id].item()) * 100:.1f}%"
        else:
            text_label_str = "Missing Input"
            text_conf_pct = "Missing Input"

        if has_video:
            video_head = getattr(MODEL, "video_classifier", MODEL.classifier)
            video_logits = video_head(video_feat)
            video_probs = F.softmax(video_logits, dim=1).squeeze(0)
            video_pred_id = int(torch.argmax(video_probs).item())
            video_label_str = ID2LABEL[video_pred_id].upper()
            video_conf_pct = f"{float(video_probs[video_pred_id].item()) * 100:.1f}%"
        else:
            video_label_str = "Missing Input"
            video_conf_pct = "Missing Input"

        if has_audio:
            audio_head = getattr(MODEL, "audio_classifier", MODEL.classifier)
            audio_logits = audio_head(audio_feat)
            audio_probs = F.softmax(audio_logits, dim=1).squeeze(0)
            audio_pred_id = int(torch.argmax(audio_probs).item())
            audio_label_str = ID2LABEL[audio_pred_id].upper()
            audio_conf_pct = f"{float(audio_probs[audio_pred_id].item()) * 100:.1f}%"
        else:
            audio_label_str = "Missing Input"
            audio_conf_pct = "Missing Input"

        # 3. Fused Prediction Handling
        if has_text:
            fused_feat, (alpha_t, alpha_v, alpha_a) = MODEL.fusion(text_feat, video_feat, audio_feat, is_video_present, is_audio_present)
            fused_logits = MODEL.classifier(fused_feat)
            fused_probs = F.softmax(fused_logits, dim=1).squeeze(0)
            fused_pred_id = int(torch.argmax(fused_probs).item())
            fused_label = ID2LABEL[fused_pred_id]
            fused_conf = float(fused_probs[fused_pred_id].item())
        elif has_video and not has_audio:
            fused_feat = video_feat
            fused_probs = video_probs
            fused_pred_id = video_pred_id
            fused_label = ID2LABEL[fused_pred_id]
            fused_conf = float(video_probs[video_pred_id].item())
        elif has_audio and not has_video:
            fused_feat = audio_feat
            fused_probs = audio_probs
            fused_pred_id = audio_pred_id
            fused_label = ID2LABEL[fused_pred_id]
            fused_conf = float(audio_probs[audio_pred_id].item())
        else:
            fused_feat = (video_feat + audio_feat) / 2.0
            fused_probs = (video_probs + audio_probs) / 2.0
            fused_pred_id = int(torch.argmax(fused_probs).item())
            fused_label = ID2LABEL[fused_pred_id]
            fused_conf = float(fused_probs[fused_pred_id].item())

        # Decode Communicative Intention
        pred_intent, intent_conf, intent_prob_dict = INTENT_DECODER.predict(fused_feat, fused_probs.unsqueeze(0))
        intent_label_str = INTENT_LABELS[pred_intent]
        intent_conf_pct = f"{intent_conf * 100:.1f}%"
        intent_color = INTENT_COLORS.get(pred_intent, "#64748b")

        # Format 7-Class Probabilities Dictionary for Gradio Label
        prob_dict = {
            EMOTION_EMOJIS[ID2LABEL[i]]: float(fused_probs[i].item())
            for i in range(len(ID2LABEL))
        }

        fused_label_str = fused_label.upper()
        fused_conf_pct = f"{fused_conf * 100:.1f}%"

        # Status summary dual-card badge HTML
        primary_color = EMOTION_COLORS.get(fused_label, "#64748b")
        badge_html = f"""
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 6px;">
            <!-- CARD 1: PRIMARY EMOTION -->
            <div style="background: linear-gradient(135deg, {primary_color}1a, {primary_color}33);
                        border: 2px solid {primary_color}; border-radius: 12px; padding: 16px;
                        text-align: center; box-shadow: 0 4px 12px rgba(0,0,0,0.06);">
                <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 1.2px; color: #475569; font-weight: 700;">
                    Primary Emotion (Affect)
                </div>
                <div style="font-size: 30px; font-weight: 900; color: {primary_color}; margin: 6px 0;">
                    {EMOTION_EMOJIS[fused_label]}
                </div>
                <div style="font-size: 14px; font-weight: 600; color: #334155;">
                    Confidence: <span style="color: {primary_color}; font-weight: 800;">{fused_conf_pct}</span>
                </div>
            </div>

            <!-- CARD 2: COMMUNICATIVE INTENTION -->
            <div style="background: linear-gradient(135deg, {intent_color}1a, {intent_color}33);
                        border: 2px solid {intent_color}; border-radius: 12px; padding: 16px;
                        text-align: center; box-shadow: 0 4px 12px rgba(0,0,0,0.06);">
                <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 1.2px; color: #475569; font-weight: 700;">
                    Communicative Intent (Goal)
                </div>
                <div style="font-size: 22px; font-weight: 900; color: {intent_color}; margin: 10px 0; line-height: 1.2;">
                    {intent_label_str}
                </div>
                <div style="font-size: 14px; font-weight: 600; color: #334155;">
                    Confidence: <span style="color: {intent_color}; font-weight: 800;">{intent_conf_pct}</span>
                </div>
            </div>
        </div>
        """

        return badge_html, prob_dict, intent_prob_dict, text_label_str, text_conf_pct, video_label_str, video_conf_pct, audio_label_str, audio_conf_pct, fused_label_str, fused_conf_pct, preview_face

    except Exception as e:
        print("[Inference Error] Exception in predict_multimodal:")
        traceback.print_exc()
        err_badge = f"""
        <div style="background: #fef2f2; border: 2px solid #ef4444; border-radius: 12px; padding: 20px; text-align: center;">
            <div style="font-size: 18px; font-weight: 800; color: #b91c1c;">⚠️ Inference Error</div>
            <div style="font-size: 13px; color: #7f1d1d; margin-top: 6px;">{str(e)}</div>
        </div>
        """
        empty_probs = {emo: 0.0 for emo in EMOTION_EMOJIS.values()}
        empty_intents = {k: 0.0 for k in INTENT_LABELS.values()}
        return err_badge, empty_probs, empty_intents, "ERROR", "0.0%", "ERROR", "0.0%", "ERROR", "0.0%", "ERROR", "0.0%", None


# ==============================================================================
# 6. Gradio User Interface Construction
# ==============================================================================
def create_ui():
    custom_css = """
    .gradio-container { max-width: 1200px !important; margin: auto !important; }
    #header-box { text-align: center; padding: 25px 0 15px 0; }
    #header-box h1 {
        font-size: 44px !important;
        font-weight: 900 !important;
        letter-spacing: -0.5px;
        background: linear-gradient(135deg, #3730a3 0%, #4f46e5 45%, #7c3aed 100%);
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        margin-bottom: 8px;
        display: inline-block;
    }
    #header-box p { font-size: 16px; color: #64748b; margin: 0; }
    .badge-pill { display: inline-block; padding: 5px 14px; border-radius: 20px; font-size: 12px; font-weight: 600; margin: 0 4px; }
    
    /* Responsive examples table without horizontal scroll */
    .gradio-container .table-wrap, .gradio-container div[data-testid="table"] {
        overflow-x: hidden !important;
    }
    .gradio-container table {
        width: 100% !important;
        table-layout: fixed !important;
    }
    .gradio-container table td, .gradio-container table th {
        white-space: normal !important;
        word-break: break-word !important;
        overflow-wrap: break-word !important;
        font-size: 13px !important;
        padding: 8px 10px !important;
    }
    """

    with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"), css=custom_css, title="Multimodal Emotion AI") as demo:
        with gr.Column(elem_id="header-box"):
            gr.Markdown(
                """
                # Tri-Modal Emotion & Intention Recognition AI
                <p style="font-size: 16px; font-weight: 600; color: #475569; margin-top: 4px;">
                    DistilBERT (Text) + MobileNetV3 (Face Crops) + 1D-CNN (Speech Prosody) + 3-Way Cross-Attention
                </p>
                <div style="margin-top: 10px;">
                    <span class="badge-pill" style="background: #e0e7ff; color: #3730a3; border: 1px solid #c7d2fe;">MELD Tri-Modal Dataset (13,708 Utterances)</span>
                    <span class="badge-pill" style="background: #dcfce7; color: #166534; border: 1px solid #bbf7d0;">Face-Cropped + 16kHz Log-Mel Features</span>
                    <span class="badge-pill" style="background: #fef3c7; color: #92400e; border: 1px solid #fde68a;">Joint Test F1: 64.50% | Intent Acc: 70.69%</span>
                </div>
                """
            )

        with gr.Row():
            # LEFT COLUMN: INPUT CONTROLS
            with gr.Column(scale=5):
                gr.Markdown("### 📥 Input Utterance & Media")
                text_input = gr.Textbox(
                    label="Current Utterance (Text)",
                    placeholder="Type dialogue text (e.g., 'I can't believe you did that to me!')...",
                    lines=2,
                    value="Wait... what just happened?",
                )

                # Media Input Tabs: Video vs Snapshot
                with gr.Tabs():
                    with gr.TabItem("📹 Webcam Video / MP4 Upload"):
                        video_input = gr.Video(
                            label="Record Webcam Video (Click Record -> Stop) or Upload MP4",
                            sources=["webcam", "upload"],
                            include_audio=True,
                        )
                    with gr.TabItem("📸 Webcam Snapshot / Photo Upload"):
                        image_input = gr.Image(
                            label="Take 1-Click Webcam Photo or Upload JPG/PNG",
                            sources=["webcam", "upload"],
                            type="filepath",
                        )

                face_preview = gr.Image(
                    label="👤 Detected Face Crop Preview (MediaPipe 25% Padding)",
                    interactive=False,
                    height=220,
                )

                # Speech Audio & Dialogue Context Panel
                with gr.Accordion("🎙️ Speech Audio & 💬 Dialogue History Controls", open=True):
                    gr.Markdown(
                        "*Record from microphone or upload audio. If no separate audio is uploaded, the soundtrack is automatically extracted from your webcam/video!*"
                    )
                    history_input = gr.Textbox(
                        label="Preceding Conversational Turn(s) (Dialogue History)",
                        placeholder="e.g. Speaker A: 'Hey, look who finally decided to show up!'",
                        lines=2,
                    )
                    audio_input = gr.Audio(
                        label="🎙️ Speech Audio Input (Microphone Recording or WAV/MP3 Upload)",
                        sources=["microphone", "upload"],
                        type="filepath",
                    )

                submit_btn = gr.Button("⚡ Classify Emotion & Intention", variant="primary", size="lg")

                # Preset Examples for 1-Click Testing
                gr.Markdown("#### 💡 Quick Test Examples")
                gr.Examples(
                    examples=[
                        ["Wait... what just happened?", "Speaker A: I have an announcement to make."],
                        ["Oh! That's a great idea!", "Speaker A: What if we take a road trip this weekend?"],
                        ["I can't believe you did that to me!", "Speaker A: I told your secret to everyone."],
                        ["I don't think there's anything we can do now...", "Speaker A: Did the test results come back?"],
                    ],
                    inputs=[text_input, history_input],
                )

            # RIGHT COLUMN: PREDICTIONS & DIAGNOSTICS
            with gr.Column(scale=5):
                gr.Markdown("### 📊 Dual Affect & Intent Output")
                result_badge = gr.HTML()

                with gr.Tabs():
                    with gr.TabItem("📈 7-Emotion Spectrum"):
                        prob_output = gr.Label(label="Emotion Confidence Spectrum", num_top_classes=7)
                    with gr.TabItem("🎯 Communicative Intention Spectrum"):
                        intent_output = gr.Label(label="Intention Confidence Spectrum", num_top_classes=7)

                # Modality Breakdown Comparison
                with gr.Accordion("🔍 Decoupled Modality Breakdown (Text vs Video vs Audio vs Fused)", open=True):
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("**📝 Text-Only**")
                            txt_pred = gr.Textbox(label="Predicted", interactive=False)
                            txt_conf = gr.Textbox(label="Confidence", interactive=False)
                        with gr.Column():
                            gr.Markdown("**🎬 Video-Only**")
                            vid_pred = gr.Textbox(label="Predicted", interactive=False)
                            vid_conf = gr.Textbox(label="Confidence", interactive=False)
                        with gr.Column():
                            gr.Markdown("**🎙️ Audio-Only**")
                            aud_pred = gr.Textbox(label="Predicted", interactive=False)
                            aud_conf = gr.Textbox(label="Confidence", interactive=False)
                        with gr.Column():
                            gr.Markdown("**🔮 Tri-Modal Fused**")
                            fused_pred = gr.Textbox(label="Predicted", interactive=False)
                            fused_conf = gr.Textbox(label="Confidence", interactive=False)

        # Connect Inference Function
        submit_btn.click(
            fn=predict_multimodal,
            inputs=[text_input, video_input, history_input, audio_input, image_input],
            outputs=[
                result_badge,
                prob_output,
                intent_output,
                txt_pred,
                txt_conf,
                vid_pred,
                vid_conf,
                aud_pred,
                aud_conf,
                fused_pred,
                fused_conf,
                face_preview,
            ],
        )

        # Trigger prediction on initial load with default example
        demo.load(
            fn=predict_multimodal,
            inputs=[text_input, video_input, history_input, audio_input, image_input],
            outputs=[
                result_badge,
                prob_output,
                intent_output,
                txt_pred,
                txt_conf,
                vid_pred,
                vid_conf,
                aud_pred,
                aud_conf,
                fused_pred,
                fused_conf,
                face_preview,
            ],
        )

    return demo


# ==============================================================================
# 7. Entry Point
# ==============================================================================
if __name__ == "__main__":
    demo = create_ui()
    # Launch on localhost:7860
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
