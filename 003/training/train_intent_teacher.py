"""
================================================================================
Train DailyDialog Dialogue Act / Intent Teacher Model
Architecture: DistilBERT Sequence Classifier (4 Dialogue Acts)
Outputs: Calibrated Teacher checkpoint for cross-dataset intention distillation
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
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, accuracy_score, f1_score

# Ensure utf-8 stdout for logging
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
DATA_DIR = "C:/content/DailyDialog"
OUTPUT_DIR = "C:/content/checkpoints/intent_teacher"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ACT_NAMES = ["inform", "question", "directive", "commissive"]
ACT2ID = {name: i for i, name in enumerate(ACT_NAMES)}


class DailyDialogDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=64):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row["utterance"])
        act_id = int(row["act_id"])

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(act_id, dtype=torch.long)
        }


def evaluate(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                logits = outputs.logits

            total_loss += loss.item() * len(labels)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    avg_loss = total_loss / len(all_labels)

    return avg_loss, acc, macro_f1, weighted_f1, all_preds, all_labels


def main():
    print("=" * 75)
    print("  TRAINING DIALOGUE ACT / INTENT TEACHER (DistilBERT on DailyDialog)")
    print(f"  Device: {DEVICE}")
    print(f"  Output Directory: {OUTPUT_DIR}")
    print("=" * 75)

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "validation.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    print(f"Loaded {len(train_df)} train, {len(val_df)} val, {len(test_df)} test utterances.")

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=4
    ).to(DEVICE)

    train_dataset = DailyDialogDataset(train_df, tokenizer, max_len=64)
    val_dataset = DailyDialogDataset(val_df, tokenizer, max_len=64)
    test_dataset = DailyDialogDataset(test_df, tokenizer, max_len=64)

    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)

    epochs = 3
    total_steps = len(train_loader) * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_val_f1 = 0.0
    best_model_path = os.path.join(OUTPUT_DIR, "teacher_best.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        start_time = time.time()
        print(f"\n--- Epoch {epoch}/{epochs} ---")

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()

            if (step + 1) % 250 == 0 or (step + 1) == len(train_loader):
                elapsed = time.time() - start_time
                avg_step_loss = total_loss / (step + 1)
                print(f"  Step [{step+1}/{len(train_loader)}] - Loss: {avg_step_loss:.4f} - Elapsed: {elapsed:.1f}s")

        # Validation
        val_loss, val_acc, val_macro_f1, val_weighted_f1, _, _ = evaluate(model, val_loader)
        print(f"  [Validation] Loss: {val_loss:.4f} | Acc: {val_acc*100:.2f}% | Macro F1: {val_macro_f1*100:.2f}% | Weighted F1: {val_weighted_f1*100:.2f}%")

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
                "act_names": ACT_NAMES,
            }, best_model_path)
            print(f"  >>> Best model saved to {best_model_path} (Macro F1: {best_val_f1*100:.2f}%)")

    # Final Evaluation on Test Set
    print("\n" + "=" * 75)
    print("  FINAL EVALUATION ON DAILYDIALOG TEST SET")
    print("=" * 75)
    checkpoint = torch.load(best_model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, test_macro_f1, test_weighted_f1, preds, labels = evaluate(model, test_loader)
    print(f"Test Loss       : {test_loss:.4f}")
    print(f"Test Accuracy   : {test_acc*100:.2f}%")
    print(f"Test Macro F1   : {test_macro_f1*100:.2f}%")
    print(f"Test Weighted F1: {test_weighted_f1*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=ACT_NAMES, digits=4))


if __name__ == "__main__":
    main()
