"""
================================================================================
Train Multitask Multimodal Emotion & Intention Classifier (Phase 2 Hybrid)
Jointly predicts Speaker Emotion (7 classes) and Communicative Intention (7 classes)
Backbone: DistilBERT + MobileNetV3-Small (8-Frame Temporal) + Cross-Attention
Initialization: Warm-started from best pre-extracted face checkpoint
Loss: L_total = L_emo_fused + alpha * L_intent_fused + lambda_vid * L_vid + lambda_txt * L_txt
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
from torch.utils.data import Dataset, DataLoader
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
CHECKPOINT_DIR = "C:/content/checkpoints/multitask"
FACES_DIR = "C:/content/MELD_data/faces"
CSV_INTENT_DIR = "C:/content/MELD_data/csv_intent"
PRETRAINED_CHECKPOINT = "C:/content/checkpoints/faces/checkpoint_aux_best.pt"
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


class MELDMultitaskDataset(Dataset):
    def __init__(self, df, tokenizer, faces_dir=FACES_DIR, max_len=64, num_frames=8, image_size=224):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.faces_dir = faces_dir
        self.max_len = max_len
        self.num_frames = num_frames
        self.image_size = image_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        utterance = str(row["Utterance"])
        emotion = str(row["Emotion"]).lower().strip()
        emo_label = EMOTION2ID.get(emotion, 0)
        intent_label = int(row.get("intent_id", 1))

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

        face_pt = os.path.join(self.faces_dir, f"dia{dia_id}_utt{utt_id}.pt") if self.faces_dir else None
        if face_pt and os.path.exists(face_pt):
            frames_tensor = torch.load(face_pt, weights_only=False).float()
        else:
            frames_tensor = torch.zeros(self.num_frames, 3, self.image_size, self.image_size)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "frames": frames_tensor,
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


class RobustAttentionFusion(nn.Module):
    def __init__(self, hidden_dim=256, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, 2)
        self.missing_video_embed = nn.Parameter(torch.randn(1, hidden_dim))

    def forward(self, text_feat, video_feat, is_video_present):
        video_feat_active = video_feat * is_video_present + self.missing_video_embed * (1.0 - is_video_present)
        q = text_feat.unsqueeze(1)
        k = video_feat_active.unsqueeze(1)
        v = video_feat_active.unsqueeze(1)

        attn_out, _ = self.attn(q, k, v)
        visual_aligned = attn_out.squeeze(1)

        gate_logits = self.gate(torch.cat([text_feat, visual_aligned], dim=1))
        alpha = F.softmax(gate_logits, dim=1)

        alpha_text = torch.where(is_video_present > 0.5, alpha[:, 0:1], torch.ones_like(alpha[:, 0:1]))
        alpha_video = torch.where(is_video_present > 0.5, alpha[:, 1:2], torch.zeros_like(alpha[:, 1:2]))

        fused = alpha_text * text_feat + alpha_video * visual_aligned
        fused = self.norm(fused + text_feat)
        return fused, (alpha_text, alpha_video)


class MultimodalEmotionIntentClassifier(nn.Module):
    """
    Dual-Head Multimodal Architecture:
    Jointly predicts Emotion (7 classes) and Communicative Intention (7 classes).
    Deeply supervised with auxiliary emotion losses for modality robustness.
    """
    def __init__(self, hidden_dim=256, num_emotions=7, num_intents=7):
        super().__init__()
        self.text_encoder = TextEncoder(hidden_dim)
        self.video_encoder = VideoEncoder(hidden_dim)
        self.fusion = RobustAttentionFusion(hidden_dim, num_heads=4)

        # Emotion Head
        self.classifier = nn.Sequential(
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

    def forward(self, input_ids, attention_mask, frames):
        is_video_present = (frames.abs().sum(dim=[1, 2, 3, 4]) > 1e-4).float().unsqueeze(1)

        text_feat = self.text_encoder(input_ids, attention_mask)
        video_feat = self.video_encoder(frames)

        # Auxiliary Emotion Logits
        text_emo_logits = self.classifier(text_feat)
        video_emo_logits = self.classifier(video_feat)

        # Multimodal Fusion
        fused_feat, (alpha_text, alpha_video) = self.fusion(text_feat, video_feat, is_video_present)

        # Dual Heads over Fused Representation
        fused_emo_logits = self.classifier(fused_feat)
        fused_intent_logits = self.intent_classifier(fused_feat)

        return {
            "fused_emo_logits": fused_emo_logits,
            "fused_intent_logits": fused_intent_logits,
            "text_emo_logits": text_emo_logits,
            "video_emo_logits": video_emo_logits,
            "is_video_present": is_video_present,
            "alpha_text": alpha_text,
            "alpha_video": alpha_video,
            "fused_feat": fused_feat,
        }


def evaluate(model, loader):
    model.eval()
    all_emo_preds, all_emo_labels = [], []
    all_int_preds, all_int_labels = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            frames = batch["frames"].to(DEVICE)
            emo_labels = batch["emo_label"].to(DEVICE)
            intent_labels = batch["intent_label"].to(DEVICE)

            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                out = model(input_ids, attention_mask, frames)
                loss_emo = criterion(out["fused_emo_logits"], emo_labels)
                loss_int = criterion(out["fused_intent_logits"], intent_labels)
                loss = loss_emo + 0.5 * loss_int

            total_loss += loss.item() * len(emo_labels)
            all_emo_preds.extend(torch.argmax(out["fused_emo_logits"], dim=1).cpu().numpy())
            all_emo_labels.extend(emo_labels.cpu().numpy())
            all_int_preds.extend(torch.argmax(out["fused_intent_logits"], dim=1).cpu().numpy())
            all_int_labels.extend(intent_labels.cpu().numpy())

    emo_acc = accuracy_score(all_emo_labels, all_emo_preds)
    emo_macro_f1 = f1_score(all_emo_labels, all_emo_preds, average="macro", zero_division=0)
    emo_weighted_f1 = f1_score(all_emo_labels, all_emo_preds, average="weighted", zero_division=0)

    int_acc = accuracy_score(all_int_labels, all_int_preds)
    int_macro_f1 = f1_score(all_int_labels, all_int_preds, average="macro", zero_division=0)
    int_weighted_f1 = f1_score(all_int_labels, all_int_preds, average="weighted", zero_division=0)

    avg_loss = total_loss / len(all_emo_labels)
    joint_f1 = (emo_weighted_f1 + int_weighted_f1) / 2.0

    return {
        "loss": avg_loss,
        "emo_acc": emo_acc,
        "emo_macro_f1": emo_macro_f1,
        "emo_weighted_f1": emo_weighted_f1,
        "int_acc": int_acc,
        "int_macro_f1": int_macro_f1,
        "int_weighted_f1": int_weighted_f1,
        "joint_f1": joint_f1,
        "emo_preds": all_emo_preds,
        "emo_labels": all_emo_labels,
        "int_preds": all_int_preds,
        "int_labels": all_int_labels,
    }


def main():
    print("=" * 80)
    print("  TRAINING MULTITASK EMOTION & INTENTION CLASSIFIER")
    print(f"  Device: {DEVICE}")
    print(f"  Warm-start checkpoint: {PRETRAINED_CHECKPOINT}")
    print("=" * 80)

    train_csv = os.path.join(CSV_INTENT_DIR, "train_sent_emo_intent.csv")
    dev_csv = os.path.join(CSV_INTENT_DIR, "dev_sent_emo_intent.csv")
    test_csv = os.path.join(CSV_INTENT_DIR, "test_sent_emo_intent.csv")

    if not os.path.exists(train_csv):
        print(f"ERROR: {train_csv} not found! Run distill_meld_intents.py first.")
        return

    train_df = pd.read_csv(train_csv)
    dev_df = pd.read_csv(dev_csv)
    test_df = pd.read_csv(test_csv)
    print(f"Loaded {len(train_df)} train, {len(dev_df)} dev, {len(test_df)} test samples.")

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = MultimodalEmotionIntentClassifier().to(DEVICE)

    # Load warm-start weights from best face checkpoint
    if os.path.exists(PRETRAINED_CHECKPOINT):
        print(f"Loading pretrained multimodal weights from {PRETRAINED_CHECKPOINT}...")
        ckpt = torch.load(PRETRAINED_CHECKPOINT, map_location=DEVICE)
        raw_state = ckpt["model_state_dict"] if (isinstance(ckpt, dict) and "model_state_dict" in ckpt) else ckpt
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in raw_state.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print(f"  Successfully transferred {len(pretrained_dict)} layers from pretrained checkpoint!")
    else:
        print(f"[Warning] Pretrained checkpoint {PRETRAINED_CHECKPOINT} not found, training from scratch.")

    train_dataset = MELDMultitaskDataset(train_df, tokenizer)
    dev_dataset = MELDMultitaskDataset(dev_df, tokenizer)
    test_dataset = MELDMultitaskDataset(test_df, tokenizer)

    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=0)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)

    # Differential learning rate: intent head learns faster while backbone fine-tunes
    intent_params = list(model.intent_classifier.parameters())
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("intent_classifier")]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 2e-5, "weight_decay": 0.01},
        {"params": intent_params, "lr": 5e-4, "weight_decay": 0.01},
    ])
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
    criterion = nn.CrossEntropyLoss()

    epochs = 4
    alpha_intent = 0.5
    lambda_txt = 0.2
    lambda_vid = 0.3
    best_joint_f1 = 0.0
    best_ckpt_path = os.path.join(CHECKPOINT_DIR, "checkpoint_multitask_best.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        start_time = time.time()
        print(f"\n--- Epoch {epoch}/{epochs} ---")

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            frames = batch["frames"].to(DEVICE)
            emo_labels = batch["emo_label"].to(DEVICE)
            intent_labels = batch["intent_label"].to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                out = model(input_ids, attention_mask, frames)

                loss_emo_fused = criterion(out["fused_emo_logits"], emo_labels)
                loss_int_fused = criterion(out["fused_intent_logits"], intent_labels)
                loss_emo_txt = criterion(out["text_emo_logits"], emo_labels)
                loss_emo_vid = criterion(out["video_emo_logits"], emo_labels)

                loss = (loss_emo_fused +
                        alpha_intent * loss_int_fused +
                        lambda_txt * loss_emo_txt +
                        lambda_vid * loss_emo_vid)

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
        dev_res = evaluate(model, dev_loader)
        print(f"  [Validation] Loss: {dev_res['loss']:.4f}")
        print(f"    Emotion -> Acc: {dev_res['emo_acc']*100:.2f}% | Macro F1: {dev_res['emo_macro_f1']*100:.2f}% | W-F1: {dev_res['emo_weighted_f1']*100:.2f}%")
        print(f"    Intent  -> Acc: {dev_res['int_acc']*100:.2f}% | Macro F1: {dev_res['int_macro_f1']*100:.2f}% | W-F1: {dev_res['int_weighted_f1']*100:.2f}%")
        print(f"    Joint F1: {dev_res['joint_f1']*100:.2f}%")

        if dev_res["joint_f1"] > best_joint_f1:
            best_joint_f1 = dev_res["joint_f1"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "dev_metrics": dev_res,
                "emotion2id": EMOTION2ID,
                "intent_names": INTENT_NAMES,
            }, best_ckpt_path)
            print(f"  >>> Best Multitask Checkpoint saved to {best_ckpt_path} (Joint F1: {best_joint_f1*100:.2f}%)")

    # Final Evaluation on Test Set
    print("\n" + "=" * 80)
    print("  FINAL EVALUATION ON MELD TEST SET (Emotion + Intention)")
    print("=" * 80)
    best_ckpt = torch.load(best_ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_res = evaluate(model, test_loader)
    print(f"Test Loss            : {test_res['loss']:.4f}")
    print(f"Emotion Test Acc     : {test_res['emo_acc']*100:.2f}%")
    print(f"Emotion Test W-F1    : {test_res['emo_weighted_f1']*100:.2f}%")
    print(f"Emotion Test Macro F1: {test_res['emo_macro_f1']*100:.2f}%")
    print(f"Intent Test Acc      : {test_res['int_acc']*100:.2f}%")
    print(f"Intent Test W-F1     : {test_res['int_weighted_f1']*100:.2f}%")
    print(f"Intent Test Macro F1 : {test_res['int_macro_f1']*100:.2f}%")
    print(f"Joint Test F1        : {test_res['joint_f1']*100:.2f}%")
    print("\n--- Emotion Classification Report ---")
    print(classification_report(test_res["emo_labels"], test_res["emo_preds"], target_names=list(EMOTION2ID.keys()), digits=4))
    print("\n--- Intention Classification Report ---")
    print(classification_report(test_res["int_labels"], test_res["int_preds"], target_names=INTENT_NAMES, digits=4))


if __name__ == "__main__":
    main()
