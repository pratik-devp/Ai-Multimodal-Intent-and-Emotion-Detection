"""
================================================================================
Cross-Dataset Intention Distillation: DailyDialog Teacher -> MELD Utterances
Transfers human dialogue act knowledge + MELD affective context into calibrated
7-class communicative intent targets across all 13,708 MELD utterances.
================================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from tqdm import tqdm

# Ensure utf-8 stdout
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEACHER_PATH = "C:/content/checkpoints/intent_teacher/teacher_best.pt"
MELD_CSV_DIR = "C:/content/MELD_data/csv"
OUTPUT_DIR = "C:/content/MELD_data/csv_intent"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ACT_NAMES = ["inform", "question", "directive", "commissive"]

INTENT_NAMES = [
    "Inquire / Question",    # 0
    "Inform / Share",        # 1
    "Praise / Compliment",   # 2
    "Complain / Criticize",  # 3
    "Agree / Support",       # 4
    "Direct / Request",      # 5
    "Empathize / Comfort",   # 6
]
INTENT2ID = {name: i for i, name in enumerate(INTENT_NAMES)}


def resolve_calibrated_intent(act_name, act_prob, emotion, sentiment):
    """
    Combines the DailyDialog Act Teacher's communicative act distribution
    with utterance emotional valence and sentiment to produce calibrated 7-class intent.
    """
    emo = str(emotion).lower().strip()
    sent = str(sentiment).lower().strip()

    if act_name == "question":
        return 0, "Inquire / Question"

    if act_name == "directive":
        return 5, "Direct / Request"

    if act_name == "commissive":
        if emo in ["sadness", "fear"]:
            return 6, "Empathize / Comfort"
        return 4, "Agree / Support"

    # act_name == "inform"
    if emo == "joy" or sent == "positive":
        return 2, "Praise / Compliment"
    elif emo in ["anger", "disgust"] or sent == "negative":
        return 3, "Complain / Criticize"
    elif emo == "sadness":
        return 6, "Empathize / Comfort"
    else:
        return 1, "Inform / Share"


def distill_split(split_name, model, tokenizer):
    csv_file = os.path.join(MELD_CSV_DIR, f"{split_name}_sent_emo.csv")
    if not os.path.exists(csv_file):
        print(f"[Warning] {csv_file} not found!")
        return None

    df = pd.read_csv(csv_file)
    print(f"\n[Distill] Processing {split_name} ({len(df)} utterances)...")

    utterances = df["Utterance"].astype(str).tolist()
    batch_size = 64
    all_act_preds = []
    all_act_probs = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(utterances), batch_size):
            batch_texts = utterances[i:i + batch_size]
            encoding = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt"
            ).to(DEVICE)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(**encoding)
                probs = F.softmax(outputs.logits, dim=1).cpu().numpy()

            preds = np.argmax(probs, axis=1)
            all_act_preds.extend(preds)
            all_act_probs.extend(probs)

    # Attach predictions
    df["teacher_act_id"] = all_act_preds
    df["teacher_act_name"] = [ACT_NAMES[p] for p in all_act_preds]
    for act_idx, act_name in enumerate(ACT_NAMES):
        df[f"prob_act_{act_name}"] = [round(float(p[act_idx]), 4) for p in all_act_probs]

    # Map to 7-class calibrated intention
    intent_ids = []
    intent_names = []
    for idx, row in df.iterrows():
        act = row["teacher_act_name"]
        act_p = row[f"prob_act_{act}"]
        emo = row["Emotion"]
        sent = row["Sentiment"]
        iid, iname = resolve_calibrated_intent(act, act_p, emo, sent)
        intent_ids.append(iid)
        intent_names.append(iname)

    df["intent_id"] = intent_ids
    df["intent_name"] = intent_names

    out_csv = os.path.join(OUTPUT_DIR, f"{split_name}_sent_emo_intent.csv")
    df.to_csv(out_csv, index=False)
    print(f"  Saved distilled dataset to {out_csv}")
    print(f"  Intent Distribution for {split_name}:")
    print(df["intent_name"].value_counts().to_string())
    return df


def main():
    print("=" * 75)
    print("  DISTILLING INTENT LABELS ACROSS MELD (DailyDialog Teacher -> MELD)")
    print(f"  Device: {DEVICE}")
    print(f"  Teacher: {TEACHER_PATH}")
    print("=" * 75)

    if not os.path.exists(TEACHER_PATH):
        print(f"ERROR: Teacher checkpoint not found at {TEACHER_PATH}!")
        return

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=4
    ).to(DEVICE)

    checkpoint = torch.load(TEACHER_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Teacher loaded successfully (Validation Macro F1: {checkpoint.get('val_macro_f1', 0)*100:.2f}%)")

    for split in ["train", "dev", "test"]:
        distill_split(split, model, tokenizer)

    print("\n[Complete] MELD Intention Distillation finished successfully!")


if __name__ == "__main__":
    main()
