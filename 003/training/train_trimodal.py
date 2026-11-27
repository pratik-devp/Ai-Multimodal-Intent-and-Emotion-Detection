"""
================================================================================
Train Tri-Modal Multimodal Emotion & Intention Classifier (Phase 3 Tri-Modal)
Jointly predicts Speaker Emotion (7 classes) and Communicative Intention (7 classes)
Modalities: Text (DistilBERT) + Face Crops (MobileNetV3) + Speech Audio (Conv1D Mel)
Fusion: Tri-Modal Cross-Attention with 3-Way Dynamic Softmax Gating
Loss: L_total = L_emo_fused + alpha * L_intent_fused + lambda_txt * L_txt + lambda_vid * L_vid + lambda_aud * L_aud
================================================================================
"""

import os
import sys
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.metrics import classification_report, f1_score, accuracy_score

# Ensure utf-8 stdout
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "C:/content/checkpoints/trimodal"
FACES_DIR = "C:/content/MELD_data/faces"
AUDIO_DIR = "C:/content/MELD_data/audio_w2v"
CSV_INTENT_DIR = "C:/content/MELD_data/csv_intent"
PRETRAINED_CHECKPOINT = "C:/content/checkpoints/multitask/checkpoint_multitask_best.pt"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

EMOTION2ID = {
    "neutral": 0, "joy": 1, "surprise": 2, "anger": 3,
    "sadness": 4, "disgust": 5, "fear": 6,
}
ID2EMOTION = {v: k for k, v in EMOTION2ID.items()}

INTENT_NAMES = [
    "Inquire / Question",    # 0
    "Inform / Share",        # 1
    "Praise / Compliment",   # 2
    "Complain / Criticize",  # 3
    "Agree / Support",       # 4
    "Direct / Request",      # 5
    "Empathize / Comfort",   # 6
]


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss with optional class weighting.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    Down-weights easy examples (Neutral) and focuses gradients on hard minority classes.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha  # Tensor of shape (num_classes,) or None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


def compute_effective_class_weights(df, label_col="Emotion", label_map=EMOTION2ID, beta=0.999):
    """
    Computes Effective Number of Samples weights (Cui et al., CVPR 2019):
    W_i = (1 - beta) / (1 - beta^(N_i))
    Normalized so mean(W) = 1.0.
    """
    counts = np.zeros(len(label_map), dtype=np.float32)
    for name, idx in label_map.items():
        counts[idx] = (df[label_col].astype(str).str.lower().str.strip() == name.lower()).sum()
    counts = np.maximum(counts, 1.0)
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def compute_sample_weights(df, label_col="Emotion", label_map=EMOTION2ID):
    """
    Computes per-sample weights for WeightedRandomSampler using square-root inverse class frequencies.
    """
    counts = np.zeros(len(label_map), dtype=np.float32)
    for name, idx in label_map.items():
        counts[idx] = (df[label_col].astype(str).str.lower().str.strip() == name.lower()).sum()
    counts = np.maximum(counts, 1.0)
    class_weights = 1.0 / np.sqrt(counts)
    sample_weights = []
    for _, row in df.iterrows():
        emo = str(row[label_col]).lower().strip()
        idx = label_map.get(emo, 0)
        sample_weights.append(class_weights[idx])
    return torch.tensor(sample_weights, dtype=torch.float32)


class MELDTrimodalDataset(Dataset):
    def __init__(self, df, tokenizer, faces_dir=FACES_DIR, audio_dir=AUDIO_DIR, max_len=64, num_frames=8, image_size=224, audio_steps=128):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.faces_dir = faces_dir
        self.audio_dir = audio_dir
        self.max_len = max_len
        self.num_frames = num_frames
        self.image_size = image_size
        self.audio_steps = audio_steps

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        utterance = str(row["Utterance"])
        emotion = str(row["Emotion"]).lower().strip()
        emo_label = EMOTION2ID.get(emotion, 0)
        intent_label = int(row.get("intent_id", 1))

        # 1. Text Tokens
        encoding = self.tokenizer(
            utterance,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        dia_id = row["Dialogue_ID"]
        utt_id = row["Utterance_ID"]

        # 2. Face Tensor (1ms load)
        face_pt = os.path.join(self.faces_dir, f"dia{dia_id}_utt{utt_id}.pt") if self.faces_dir else None
        if face_pt and os.path.exists(face_pt):
            frames_tensor = torch.load(face_pt, weights_only=False).float()
        else:
            frames_tensor = torch.zeros(self.num_frames, 3, self.image_size, self.image_size)

        # 3. Audio Tensor (Wav2Vec 2.0 768-D Foundation Embedding)
        audio_pt = os.path.join(self.audio_dir, f"dia{dia_id}_utt{utt_id}.pt") if self.audio_dir else None
        if audio_pt and os.path.exists(audio_pt):
            audio_tensor = torch.load(audio_pt, weights_only=False).float()
            if audio_tensor.dim() > 1:
                audio_tensor = audio_tensor.flatten()
        else:
            audio_tensor = torch.zeros(768, dtype=torch.float32)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "frames": frames_tensor,
            "audio": audio_tensor,
            "emo_label": torch.tensor(emo_label, dtype=torch.long),
            "intent_label": torch.tensor(intent_label, dtype=torch.long),
        }


class TextEncoder(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased")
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
        # audio shape: (B, 768)
        if audio.dim() > 2:
            audio = audio.flatten(1)
        return self.project(audio)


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


class TriModalEmotionIntentClassifier(nn.Module):
    """
    True Tri-Modal Classifier: Text + Face + Speech Audio.
    Dual-Head for Emotion (7) and Communicative Intention (7).
    Deeply supervised with auxiliary losses on all three individual modalities.
    """
    def __init__(self, hidden_dim=256, num_emotions=7, num_intents=7):
        super().__init__()
        self.text_encoder = TextEncoder(hidden_dim)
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

        # Dedicated Unimodal Emotion Classification Heads (Decoupled to prevent text-bias contamination)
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

    def forward(self, input_ids, attention_mask, frames, audio):
        is_video_present = (frames.abs().sum(dim=[1, 2, 3, 4]) > 1e-4).float().unsqueeze(1)
        is_audio_present = (audio.abs().sum(dim=-1, keepdim=True) > 1e-4).float()

        text_feat = self.text_encoder(input_ids, attention_mask)
        video_feat = self.video_encoder(frames)
        audio_feat = self.audio_encoder(audio)

        # Auxiliary Individual Predictions using Dedicated Modality Heads
        text_emo_logits = self.text_classifier(text_feat)
        video_emo_logits = self.video_classifier(video_feat)
        audio_emo_logits = self.audio_classifier(audio_feat)

        # Tri-Modal Fusion
        fused_feat, (a_txt, a_vid, a_aud) = self.fusion(
            text_feat, video_feat, audio_feat, is_video_present, is_audio_present
        )

        # Dual Heads
        fused_emo_logits = self.classifier(fused_feat)
        fused_intent_logits = self.intent_classifier(fused_feat)

        return {
            "fused_emo_logits": fused_emo_logits,
            "fused_intent_logits": fused_intent_logits,
            "text_emo_logits": text_emo_logits,
            "video_emo_logits": video_emo_logits,
            "audio_emo_logits": audio_emo_logits,
            "is_video_present": is_video_present,
            "is_audio_present": is_audio_present,
            "a_txt": a_txt,
            "a_vid": a_vid,
            "a_aud": a_aud,
            "fused_feat": fused_feat,
        }


def evaluate(model, loader, criterion_emo=None, criterion_intent=None):
    model.eval()
    all_emo_preds, all_emo_labels = [], []
    all_vid_preds, all_aud_preds = [], []
    all_int_preds, all_int_labels = [], []
    total_loss = 0.0
    gate_txt_sum, gate_vid_sum, gate_aud_sum = 0.0, 0.0, 0.0
    if criterion_emo is None:
        criterion_emo = nn.CrossEntropyLoss()
    if criterion_intent is None:
        criterion_intent = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            frames = batch["frames"].to(DEVICE)
            audio = batch["audio"].to(DEVICE)
            emo_labels = batch["emo_label"].to(DEVICE)
            intent_labels = batch["intent_label"].to(DEVICE)

            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                out = model(input_ids, attention_mask, frames, audio)
                loss_emo = criterion_emo(out["fused_emo_logits"], emo_labels)
                loss_int = criterion_intent(out["fused_intent_logits"], intent_labels)
                loss = loss_emo + 0.5 * loss_int

            total_loss += loss.item() * len(emo_labels)
            all_emo_preds.extend(torch.argmax(out["fused_emo_logits"], dim=1).cpu().numpy())
            all_vid_preds.extend(torch.argmax(out["video_emo_logits"], dim=1).cpu().numpy())
            all_aud_preds.extend(torch.argmax(out["audio_emo_logits"], dim=1).cpu().numpy())
            all_emo_labels.extend(emo_labels.cpu().numpy())
            all_int_preds.extend(torch.argmax(out["fused_intent_logits"], dim=1).cpu().numpy())
            all_int_labels.extend(intent_labels.cpu().numpy())

            gate_txt_sum += out["a_txt"].sum().item()
            gate_vid_sum += out["a_vid"].sum().item()
            gate_aud_sum += out["a_aud"].sum().item()

    total_samples = len(all_emo_labels)
    emo_acc = accuracy_score(all_emo_labels, all_emo_preds)
    emo_macro_f1 = f1_score(all_emo_labels, all_emo_preds, average="macro", zero_division=0)
    emo_weighted_f1 = f1_score(all_emo_labels, all_emo_preds, average="weighted", zero_division=0)

    # Unimodal Video and Audio metrics
    vid_acc = accuracy_score(all_emo_labels, all_vid_preds)
    vid_macro_f1 = f1_score(all_emo_labels, all_vid_preds, average="macro", zero_division=0)
    aud_acc = accuracy_score(all_emo_labels, all_aud_preds)
    aud_macro_f1 = f1_score(all_emo_labels, all_aud_preds, average="macro", zero_division=0)

    int_acc = accuracy_score(all_int_labels, all_int_preds)
    int_macro_f1 = f1_score(all_int_labels, all_int_preds, average="macro", zero_division=0)
    int_weighted_f1 = f1_score(all_int_labels, all_int_preds, average="weighted", zero_division=0)

    avg_loss = total_loss / total_samples
    joint_f1 = (emo_weighted_f1 + int_weighted_f1) / 2.0

    mean_gate_txt = gate_txt_sum / total_samples
    mean_gate_vid = gate_vid_sum / total_samples
    mean_gate_aud = gate_aud_sum / total_samples

    return {
        "loss": avg_loss,
        "emo_acc": emo_acc,
        "emo_macro_f1": emo_macro_f1,
        "emo_weighted_f1": emo_weighted_f1,
        "vid_acc": vid_acc,
        "vid_macro_f1": vid_macro_f1,
        "aud_acc": aud_acc,
        "aud_macro_f1": aud_macro_f1,
        "int_acc": int_acc,
        "int_macro_f1": int_macro_f1,
        "int_weighted_f1": int_weighted_f1,
        "joint_f1": joint_f1,
        "gate": (mean_gate_txt, mean_gate_vid, mean_gate_aud),
        "emo_preds": all_emo_preds,
        "emo_labels": all_emo_labels,
        "vid_preds": all_vid_preds,
        "aud_preds": all_aud_preds,
        "int_preds": all_int_preds,
        "int_labels": all_int_labels,
    }


def main():
    print("=" * 80)
    print("  TRAINING TRI-MODAL (TEXT + FACE + AUDIO) EMOTION & INTENTION CLASSIFIER")
    print(f"  Device: {DEVICE}")
    print(f"  Warm-start checkpoint: {PRETRAINED_CHECKPOINT}")
    print("=" * 80)

    train_csv = os.path.join(CSV_INTENT_DIR, "train_sent_emo_intent.csv")
    dev_csv = os.path.join(CSV_INTENT_DIR, "dev_sent_emo_intent.csv")
    test_csv = os.path.join(CSV_INTENT_DIR, "test_sent_emo_intent.csv")

    train_df = pd.read_csv(train_csv)
    dev_df = pd.read_csv(dev_csv)
    test_df = pd.read_csv(test_csv)
    print(f"Loaded {len(train_df)} train, {len(dev_df)} dev, {len(test_df)} test samples.")

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = TriModalEmotionIntentClassifier().to(DEVICE)

    # Transfer compatible pretrained weights
    if os.path.exists(PRETRAINED_CHECKPOINT):
        print(f"Loading pretrained weights from {PRETRAINED_CHECKPOINT}...")
        ckpt = torch.load(PRETRAINED_CHECKPOINT, map_location=DEVICE, weights_only=False)
        raw_state = ckpt["model_state_dict"] if (isinstance(ckpt, dict) and "model_state_dict" in ckpt) else ckpt
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in raw_state.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        # Initialize text_classifier with pretrained classifier weights if available
        if "classifier.0.weight" in raw_state:
            model.text_classifier.load_state_dict(model.classifier.state_dict())
            print("  Initialized text_classifier from pretrained emotion classifier!")
        print(f"  Successfully transferred {len(pretrained_dict)} layers from pretrained checkpoint!")
    else:
        print(f"[Warning] Pretrained checkpoint {PRETRAINED_CHECKPOINT} not found, training from scratch.")

    train_dataset = MELDTrimodalDataset(train_df, tokenizer)
    dev_dataset = MELDTrimodalDataset(dev_df, tokenizer)
    test_dataset = MELDTrimodalDataset(test_df, tokenizer)

    batch_size = 32
    # Class-balanced weighted sampling for train dataset
    train_sample_weights = compute_sample_weights(train_df, "Emotion", EMOTION2ID)
    sampler = WeightedRandomSampler(weights=train_sample_weights, num_samples=len(train_sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, pin_memory=True, num_workers=0)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)

    # Differential learning rate: audio branch, gating & new unimodal heads learn faster
    new_params = (
        list(model.audio_encoder.parameters()) +
        list(model.fusion.attn_aud.parameters()) +
        list(model.fusion.gate.parameters()) +
        list(model.video_classifier.parameters()) +
        list(model.audio_classifier.parameters())
    )
    backbone_params = [
        p for n, p in model.named_parameters()
        if not any(x in n for x in ["audio_encoder", "attn_aud", "gate", "video_classifier", "audio_classifier"])
    ]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 2e-5, "weight_decay": 0.01},
        {"params": new_params, "lr": 5e-4, "weight_decay": 0.01},
    ])
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    # Effective sample class weights & Focal Loss
    emo_class_weights = compute_effective_class_weights(train_df, "Emotion", EMOTION2ID, beta=0.999).to(DEVICE)
    print(f"Effective Class Weights (Emotion): {np.round(emo_class_weights.cpu().numpy(), 2)}")
    criterion_emo = FocalLoss(alpha=emo_class_weights, gamma=2.0)
    criterion_intent = FocalLoss(alpha=None, gamma=1.5)

    epochs = 5
    alpha_intent = 0.5
    lambda_txt = 0.20
    lambda_vid = 0.25
    lambda_aud = 0.25
    best_joint_f1 = 0.0
    best_ckpt_path = os.path.join(CHECKPOINT_DIR, "checkpoint_trimodal_best.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        start_time = time.time()
        print(f"\n--- Epoch {epoch}/{epochs} ---")

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            frames = batch["frames"].to(DEVICE)
            audio = batch["audio"].to(DEVICE)
            emo_labels = batch["emo_label"].to(DEVICE)
            intent_labels = batch["intent_label"].to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                out = model(input_ids, attention_mask, frames, audio)

                loss_emo_fused = criterion_emo(out["fused_emo_logits"], emo_labels)
                loss_int_fused = criterion_intent(out["fused_intent_logits"], intent_labels)
                loss_emo_txt = criterion_emo(out["text_emo_logits"], emo_labels)
                loss_emo_vid = criterion_emo(out["video_emo_logits"], emo_labels)
                loss_emo_aud = criterion_emo(out["audio_emo_logits"], emo_labels)

                loss = (loss_emo_fused +
                        alpha_intent * loss_int_fused +
                        lambda_txt * loss_emo_txt +
                        lambda_vid * loss_emo_vid +
                        lambda_aud * loss_emo_aud)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            if (step + 1) % 100 == 0 or (step + 1) == len(train_loader):
                elapsed = time.time() - start_time
                avg_loss = total_loss / (step + 1)
                print(f"  Step [{step+1}/{len(train_loader)}] - Loss: {avg_loss:.4f} - Elapsed: {elapsed:.1f}s")

        # Validation
        dev_res = evaluate(model, dev_loader, criterion_emo, criterion_intent)
        gt, gv, ga = dev_res["gate"]
        print(f"  [Validation] Loss: {dev_res['loss']:.4f}")
        print(f"    Tri-Modal Gate : Text: {gt*100:.1f}% | Face: {gv*100:.1f}% | Voice: {ga*100:.1f}%")
        print(f"    Emotion -> Acc : {dev_res['emo_acc']*100:.2f}% | Macro F1: {dev_res['emo_macro_f1']*100:.2f}% | W-F1: {dev_res['emo_weighted_f1']*100:.2f}%")
        print(f"    Unimodal Video : Acc: {dev_res['vid_acc']*100:.2f}% | Macro F1: {dev_res['vid_macro_f1']*100:.2f}%")
        print(f"    Unimodal Audio : Acc: {dev_res['aud_acc']*100:.2f}% | Macro F1: {dev_res['aud_macro_f1']*100:.2f}%")
        print(f"    Intent  -> Acc : {dev_res['int_acc']*100:.2f}% | Macro F1: {dev_res['int_macro_f1']*100:.2f}% | W-F1: {dev_res['int_weighted_f1']*100:.2f}%")
        print(f"    Joint F1       : {dev_res['joint_f1']*100:.2f}%")

        if dev_res["joint_f1"] > best_joint_f1:
            best_joint_f1 = dev_res["joint_f1"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "dev_metrics": dev_res,
                "emotion2id": EMOTION2ID,
                "intent_names": INTENT_NAMES,
            }, best_ckpt_path)
            print(f"  >>> Best Tri-Modal Checkpoint saved to {best_ckpt_path} (Joint F1: {best_joint_f1*100:.2f}%)")

    # Final Evaluation on Test Set
    print("\n" + "=" * 80)
    print("  FINAL EVALUATION ON MELD TEST SET (Tri-Modal Emotion + Intention)")
    print("=" * 80)
    best_ckpt = torch.load(best_ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_res = evaluate(model, test_loader, criterion_emo, criterion_intent)
    gt, gv, ga = test_res["gate"]
    print(f"Test Loss            : {test_res['loss']:.4f}")
    print(f"Tri-Modal Gate Balance: Text: {gt*100:.1f}% | Face: {gv*100:.1f}% | Voice: {ga*100:.1f}%")
    print(f"Emotion Test Acc     : {test_res['emo_acc']*100:.2f}% | W-F1: {test_res['emo_weighted_f1']*100:.2f}% | Macro F1: {test_res['emo_macro_f1']*100:.2f}%")
    print(f"Unimodal Video Acc   : {test_res['vid_acc']*100:.2f}% | Macro F1: {test_res['vid_macro_f1']*100:.2f}%")
    print(f"Unimodal Audio Acc   : {test_res['aud_acc']*100:.2f}% | Macro F1: {test_res['aud_macro_f1']*100:.2f}%")
    print(f"Intent Test Acc      : {test_res['int_acc']*100:.2f}% | W-F1: {test_res['int_weighted_f1']*100:.2f}% | Macro F1: {test_res['int_macro_f1']*100:.2f}%")
    print(f"Joint Test F1        : {test_res['joint_f1']*100:.2f}%")
    print("\n--- Emotion Classification Report (Test) ---")
    print(classification_report(test_res["emo_labels"], test_res["emo_preds"], target_names=list(EMOTION2ID.keys()), digits=4, zero_division=0))
    print("\n--- Intention Classification Report (Test) ---")
    print(classification_report(test_res["int_labels"], test_res["int_preds"], target_names=INTENT_NAMES, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
