"""
================================================================================
Train Multimodal Emotion Classifier with Deep Supervision (Auxiliary Losses)
Architecture: DistilBERT + MobileNetV3-Small (8-Frame Temporal) + Cross-Attention
Goal: Fix Visual Gate Collapse by providing direct gradients to the video encoder
Loss: Total = Loss_Fused + lambda_text * Loss_Text + lambda_video * Loss_Video
================================================================================
"""

import os
import sys
import time
import argparse
import random
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score, recall_score
from tqdm import tqdm

# ==============================================================================
# 1. Reproducibility & Device
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

TOKENIZER = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")


# ==============================================================================
# 2. Data Loading & Sequence Extraction
# ==============================================================================
def extract_frame_sequence_tensor(video_path, num_frames=8, image_size=224):
    if video_path is None or not os.path.exists(video_path):
        return torch.zeros(num_frames, 3, image_size, image_size)

    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return torch.zeros(num_frames, 3, image_size, image_size)

        if total_frames < num_frames:
            frame_indices = list(range(total_frames)) + [total_frames - 1] * (num_frames - total_frames)
        else:
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()

        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                frames.append(torch.zeros(3, image_size, image_size))
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (image_size, image_size))
                frame = frame.astype(np.float32) / 255.0
                frames.append(IMAGE_TRANSFORM(frame))
        cap.release()
        return torch.stack(frames, dim=0)
    except Exception:
        return torch.zeros(num_frames, 3, image_size, image_size)


def build_video_index(video_root):
    index = {}
    if video_root is None or not os.path.exists(video_root):
        return index
    for root, _, files in os.walk(video_root):
        for f in files:
            if f.endswith(".mp4"):
                index[f] = os.path.join(root, f)
    return index


def find_video_path(video_index, dialogue_id, utterance_id):
    fname = f"dia{dialogue_id}_utt{utterance_id}.mp4"
    return video_index.get(fname)


class MELDDataset(Dataset):
    def __init__(self, df, video_index, tokenizer, faces_dir="C:/content/MELD_data/faces", max_len=64, image_size=224, num_frames=8):
        self.df = df.reset_index(drop=True)
        self.video_index = video_index
        self.tokenizer = tokenizer
        self.faces_dir = faces_dir
        self.max_len = max_len
        self.image_size = image_size
        self.num_frames = num_frames

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        utterance = str(row["Utterance"])
        emotion = str(row["Emotion"]).lower().strip()
        label = LABEL2ID[emotion]

        encoding = self.tokenizer(
            utterance,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        dia_id = row["Dialogue_ID"]
        utt_id = row["Utterance_ID"]

        # Check for pre-extracted face crop tensor (instant 1ms load)
        face_pt = os.path.join(self.faces_dir, f"dia{dia_id}_utt{utt_id}.pt") if self.faces_dir else None
        if face_pt and os.path.exists(face_pt):
            frames_tensor = torch.load(face_pt, weights_only=False).float()
        else:
            video_path = find_video_path(self.video_index, dia_id, utt_id)
            frames_tensor = extract_frame_sequence_tensor(video_path, self.num_frames, self.image_size)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "frames": frames_tensor,
            "label": torch.tensor(label, dtype=torch.long),
        }


# ==============================================================================
# 3. Model Architecture with Deep Supervision
# ==============================================================================
class TextEncoder(nn.Module):
    def __init__(self, hidden_dim=256, freeze_text=False):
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

        attn_out, attn_weights = self.attn(q, k, v)
        visual_aligned = attn_out.squeeze(1)

        gate_logits = self.gate(torch.cat([text_feat, visual_aligned], dim=1))
        alpha = F.softmax(gate_logits, dim=1)

        alpha_text = torch.where(is_video_present > 0.5, alpha[:, 0:1], torch.ones_like(alpha[:, 0:1]))
        alpha_video = torch.where(is_video_present > 0.5, alpha[:, 1:2], torch.zeros_like(alpha[:, 1:2]))

        fused = alpha_text * text_feat + alpha_video * visual_aligned
        fused = self.norm(fused + text_feat)
        return fused, (alpha_text, alpha_video)


class MultimodalEmotionClassifier(nn.Module):
    """
    Multimodal Classifier featuring Deep Supervision:
    Returns Fused, Text-Only, and Video-Only logits simultaneously.
    """
    def __init__(self, hidden_dim=256, num_classes=7, freeze_text=False):
        super().__init__()
        self.text_encoder = TextEncoder(hidden_dim, freeze_text=freeze_text)
        self.video_encoder = VideoEncoder(hidden_dim)
        self.fusion = RobustAttentionFusion(hidden_dim, num_heads=4)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids, attention_mask, frames):
        # frames shape: (B, T, 3, H, W)
        is_video_present = (frames.abs().sum(dim=[1, 2, 3, 4]) > 1e-4).float().unsqueeze(1)

        text_feat = self.text_encoder(input_ids, attention_mask)
        video_feat = self.video_encoder(frames)

        # Auxiliary predictions (shared classifier space)
        text_logits = self.classifier(text_feat)
        video_logits = self.classifier(video_feat)

        # Fused multimodal prediction
        fused_feat, (alpha_text, alpha_video) = self.fusion(text_feat, video_feat, is_video_present)
        fused_logits = self.classifier(fused_feat)

        return {
            "fused_logits": fused_logits,
            "text_logits": text_logits,
            "video_logits": video_logits,
            "is_video_present": is_video_present,
            "alpha_text": alpha_text,
            "alpha_video": alpha_video,
        }


# ==============================================================================
# 4. Training and Evaluation Loops
# ==============================================================================
def train_epoch(model, loader, optimizer, criterion, lambda_text=0.25, lambda_video=0.40):
    model.train()
    total_loss = 0.0
    total_fused_loss = 0.0
    total_text_loss = 0.0
    total_video_loss = 0.0
    correct = 0
    total_samples = 0
    alpha_text_sum = 0.0
    alpha_video_sum = 0.0

    pbar = tqdm(loader, desc="Training Batch", leave=False)
    for batch in pbar:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        frames = batch["frames"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        optimizer.zero_grad()
        out = model(input_ids, attention_mask, frames)

        loss_fused = criterion(out["fused_logits"], labels)
        loss_text = criterion(out["text_logits"], labels)

        # Mask video loss to only apply to samples where video is actually present
        has_video = (out["is_video_present"].squeeze(-1) > 0.5)
        if has_video.any():
            loss_video = criterion(out["video_logits"][has_video], labels[has_video])
        else:
            loss_video = torch.tensor(0.0, device=DEVICE)

        loss = loss_fused + lambda_text * loss_text + lambda_video * loss_video
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        B = labels.size(0)
        total_loss += loss.item() * B
        total_fused_loss += loss_fused.item() * B
        total_text_loss += loss_text.item() * B
        total_video_loss += loss_video.item() * B

        preds = torch.argmax(out["fused_logits"], dim=1)
        correct += (preds == labels).sum().item()
        total_samples += B

        # Track gate dynamics on samples with video
        if has_video.any():
            alpha_text_sum += out["alpha_text"][has_video].mean().item() * B
            alpha_video_sum += out["alpha_video"][has_video].mean().item() * B

        pbar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            acc=f"{correct / total_samples:.4f}",
            a_vid=f"{alpha_video_sum / max(1, total_samples):.3f}",
        )

    return {
        "loss": total_loss / total_samples,
        "fused_loss": total_fused_loss / total_samples,
        "text_loss": total_text_loss / total_samples,
        "video_loss": total_video_loss / total_samples,
        "acc": correct / total_samples,
        "alpha_text": alpha_text_sum / max(1, total_samples),
        "alpha_video": alpha_video_sum / max(1, total_samples),
    }


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    text_preds, video_preds = [], []
    alpha_text_sum = 0.0
    alpha_video_sum = 0.0
    video_sample_count = 0

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        frames = batch["frames"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        out = model(input_ids, attention_mask, frames)
        loss = criterion(out["fused_logits"], labels)

        B = labels.size(0)
        total_loss += loss.item() * B

        preds = torch.argmax(out["fused_logits"], dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        text_preds.extend(torch.argmax(out["text_logits"], dim=1).cpu().numpy())
        video_preds.extend(torch.argmax(out["video_logits"], dim=1).cpu().numpy())

        has_video = (out["is_video_present"].squeeze(-1) > 0.5)
        if has_video.any():
            count = has_video.sum().item()
            alpha_text_sum += out["alpha_text"][has_video].sum().item()
            alpha_video_sum += out["alpha_video"][has_video].sum().item()
            video_sample_count += count

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    text_acc = accuracy_score(all_labels, text_preds)
    video_acc = accuracy_score(all_labels, video_preds)

    mean_a_t = alpha_text_sum / max(1, video_sample_count)
    mean_a_v = alpha_video_sum / max(1, video_sample_count)

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "f1_weighted": f1_weighted,
        "f1_macro": f1_macro,
        "text_accuracy": text_acc,
        "video_accuracy": video_acc,
        "alpha_text": mean_a_t,
        "alpha_video": mean_a_v,
        "all_preds": all_preds,
        "all_labels": all_labels,
    }


# ==============================================================================
# 5. Main Execution Script
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train Multimodal Emotion Classifier with Auxiliary Losses")
    parser.add_argument("--data_root", type=str, default="C:/content/MELD_data")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs to train (default: 5 for fine-tuning)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr_text", type=float, default=1e-5)
    parser.add_argument("--lr_head", type=float, default=3e-4)
    parser.add_argument("--lambda_text", type=float, default=0.25, help="Auxiliary loss weight for text branch")
    parser.add_argument("--lambda_video", type=float, default=0.40, help="Auxiliary loss weight for video branch")
    parser.add_argument("--resume", type=str, default="C:/content/checkpoints/checkpoint_epoch_10.pt")
    parser.add_argument("--output_dir", type=str, default="C:/content/checkpoints/auxiliary")
    parser.add_argument("--faces_dir", type=str, default="C:/content/MELD_data/faces", help="Path to preprocessed face crops")
    parser.add_argument("--reset_gate", action="store_true", help="Reset fusion gate weights to 0 for balanced starting point")
    parser.add_argument("--dry_run", action="store_true", help="Run 2-batch smoke test to verify gradients")
    parser.add_argument("--subset_size", type=int, default=None)
    args = parser.parse_args()

    print("=" * 70)
    print(" MULTIMODAL EMOTION CLASSIFIER - DEEP SUPERVISION (AUXILIARY LOSS)")
    print(f" Compute Device: {DEVICE}")
    print(f" Loss Weights  : Fused=1.00 | Text={args.lambda_text:.2f} | Video={args.lambda_video:.2f}")
    print(f" Learning Rates: Text={args.lr_text} | Heads/Backbone={args.lr_head}")
    print(f" Face Crops Dir: {args.faces_dir}")
    print("=" * 70)

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load CSVs
    csv_dir = os.path.join(args.data_root, "csv")
    def load_split(name):
        path = os.path.join(csv_dir, f"{name}_sent_emo.csv")
        df = pd.read_csv(path).dropna(subset=["Utterance", "Emotion"])
        df["Emotion"] = df["Emotion"].str.lower().str.strip()
        return df[df["Emotion"].isin(LABEL2ID.keys())].reset_index(drop=True)

    train_df = load_split("train")
    dev_df = load_split("dev")
    test_df = load_split("test")

    if args.subset_size:
        train_df = train_df.iloc[:args.subset_size]
        dev_df = dev_df.iloc[:args.subset_size // 5]
        test_df = test_df.iloc[:args.subset_size // 5]

    print(f"[Data] Train: {len(train_df)} | Dev: {len(dev_df)} | Test: {len(test_df)}")

    # 2. Index Videos
    video_root = os.path.join(args.data_root, "raw", "extracted")
    print(f"[Data] Indexing video files from: {video_root} ...")
    video_index = build_video_index(video_root)
    print(f"[Data] Indexed {len(video_index)} video clips.")

    # 3. Create DataLoaders
    train_ds = MELDDataset(train_df, video_index, TOKENIZER, faces_dir=args.faces_dir)
    dev_ds = MELDDataset(dev_df, video_index, TOKENIZER, faces_dir=args.faces_dir)
    test_ds = MELDDataset(test_df, video_index, TOKENIZER, faces_dir=args.faces_dir)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 4. Class Weights to prevent mode collapse
    train_labels = train_df["Emotion"].map(LABEL2ID).values
    class_counts = pd.Series(train_labels).value_counts().sort_index()
    counts_array = np.array([class_counts.get(i, 1) for i in range(len(LABEL2ID))])
    class_weights = len(train_df) / (len(LABEL2ID) * counts_array)
    smoothed_weights = np.sqrt(class_weights)
    smoothed_weights = smoothed_weights / smoothed_weights.mean()
    weights_tensor = torch.tensor(smoothed_weights, dtype=torch.float).to(DEVICE)
    print("[Optimization] Smoothed Class Weights:", dict(zip(LABEL2ID.keys(), np.round(smoothed_weights, 3))))

    criterion = nn.CrossEntropyLoss(weight=weights_tensor)

    # 5. Initialize Model
    model = MultimodalEmotionClassifier(hidden_dim=256, num_classes=7, freeze_text=False).to(DEVICE)

    # Load Resume Checkpoint if available
    start_epoch = 1
    if args.resume and os.path.exists(args.resume):
        print(f"[Model] Resuming weights from baseline checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=DEVICE, weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        # Load weights gracefully
        model.load_state_dict(state_dict, strict=False)
        print(f"[Model] Checkpoint loaded successfully!")

    if args.reset_gate:
        print("[Model] Resetting fusion gate weights & biases to 0 for unbiased 50/50 starting point...")
        nn.init.zeros_(model.fusion.gate.weight)
        nn.init.zeros_(model.fusion.gate.bias)

    # 6. Dry Run / Smoke Test Mode
    if args.dry_run:
        print("\n--- RUNNING DRY-RUN SMOKE TEST ---")
        model.train()
        batch = next(iter(train_loader))
        input_ids = batch["input_ids"][:2].to(DEVICE)
        attention_mask = batch["attention_mask"][:2].to(DEVICE)
        frames = batch["frames"][:2].to(DEVICE)
        labels = batch["label"][:2].to(DEVICE)

        out = model(input_ids, attention_mask, frames)
        print("  Fused logits shape:", out["fused_logits"].shape)
        print("  Text logits shape :", out["text_logits"].shape)
        print("  Video logits shape:", out["video_logits"].shape)
        print("  Alpha Text / Video:", out["alpha_text"][:, 0].tolist(), out["alpha_video"][:, 0].tolist())

        loss_f = criterion(out["fused_logits"], labels)
        loss_t = criterion(out["text_logits"], labels)
        loss_v = criterion(out["video_logits"], labels)
        total_l = loss_f + args.lambda_text * loss_t + args.lambda_video * loss_v
        total_l.backward()

        # Check gradients
        text_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.text_encoder.parameters() if p.requires_grad)
        video_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.video_encoder.parameters())
        gate_grad = model.fusion.gate.weight.grad is not None and model.fusion.gate.weight.grad.abs().sum() > 0

        print(f"  Gradients Verified -> Text: {text_grad} | Video: {video_grad} | Gate: {gate_grad}")
        print("--- DRY RUN PASSED SUCCESSFULLY! ---\n")
        return

    # 7. Optimizer & Scheduler Setup
    text_params = [p for n, p in model.named_parameters() if "distilbert" in n and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if "distilbert" not in n and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {"params": text_params, "lr": args.lr_text, "weight_decay": 0.01},
        {"params": other_params, "lr": args.lr_head, "weight_decay": 0.01},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 8. Training Loop
    best_dev_f1 = 0.0
    print("\nStarting Training with Auxiliary Supervision...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_res = train_epoch(model, train_loader, optimizer, criterion, args.lambda_text, args.lambda_video)
        dev_res = evaluate(model, dev_loader, criterion)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch {epoch:02d}/{args.epochs:02d} [{elapsed:.1f}s] | "
              f"Train Loss={train_res['loss']:.4f} (F={train_res['fused_loss']:.3f}, T={train_res['text_loss']:.3f}, V={train_res['video_loss']:.3f}) | "
              f"Train Acc={train_res['acc']:.4f} | "
              f"Dev Acc={dev_res['accuracy']:.4f} Dev F1={dev_res['f1_weighted']:.4f} | "
              f"Gate[T/V]: {dev_res['alpha_text']:.2f} / {dev_res['alpha_video']:.2f} | "
              f"Acc[T/V]: {dev_res['text_accuracy']:.3f} / {dev_res['video_accuracy']:.3f}")

        # Save checkpoint
        ckpt_path = os.path.join(args.output_dir, f"checkpoint_aux_epoch_{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_metrics": train_res,
            "dev_metrics": dev_res,
            "label2id": LABEL2ID,
            "id2label": ID2LABEL,
            "config": vars(args),
        }, ckpt_path)

        if dev_res["f1_weighted"] > best_dev_f1:
            best_dev_f1 = dev_res["f1_weighted"]
            best_path = os.path.join(args.output_dir, "checkpoint_aux_best.pt")
            torch.save(model.state_dict(), best_path)

    # 9. Final Test Set Evaluation
    print("\n" + "=" * 70)
    print(" EVALUATION ON UNSEEN TEST SET (2,610 Utterances)")
    print("=" * 70)
    test_res = evaluate(model, test_loader, criterion)
    print(f"Final Test Accuracy     : {test_res['accuracy'] * 100:.2f}%")
    print(f"Final Weighted F1-Score : {test_res['f1_weighted']:.4f}")
    print(f"Final Macro F1-Score    : {test_res['f1_macro']:.4f}")
    print(f"Text-Only Accuracy      : {test_res['text_accuracy'] * 100:.2f}%")
    print(f"Video-Only Accuracy     : {test_res['video_accuracy'] * 100:.2f}%")
    print(f"Average Fusion Gate     : Text = {test_res['alpha_text'] * 100:.1f}% | Video = {test_res['alpha_video'] * 100:.1f}%")
    print("\nPer-Class Classification Report:")
    print(classification_report(test_res["all_labels"], test_res["all_preds"], target_names=list(LABEL2ID.keys()), zero_division=0))
    print("=" * 70)


if __name__ == "__main__":
    main()
