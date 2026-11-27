"""
================================================================================
Download & Process DailyDialog Dataset for Intent Teacher Training
Extracts train, validation, and test sets with text, dialogue acts, and emotions.
================================================================================
"""

import os
import io
import urllib.request
import zipfile
import pandas as pd

OUTPUT_DIR = "C:/content/DailyDialog"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SPLIT_URLS = {
    "train": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip",
    "validation": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/validation.zip",
    "test": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/test.zip",
}

# DailyDialog Act Mapping (1-indexed in raw files)
# 1: Inform, 2: Question, 3: Directive, 4: Commissive
ACT2LABEL = {
    1: "inform",
    2: "question",
    3: "directive",
    4: "commissive",
}

# DailyDialog Emotion Mapping
EMO2LABEL = {
    0: "neutral",
    1: "anger",
    2: "disgust",
    3: "fear",
    4: "joy",
    5: "sadness",
    6: "surprise",
}


def download_and_parse_split(split_name, url):
    print(f"\n[DailyDialog] Downloading {split_name} split from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        data = resp.read()
    print(f"[DailyDialog] Downloaded {len(data) / 1024 / 1024:.2f} MB. Parsing zip...")

    with zipfile.ZipFile(io.BytesIO(data)) as z:
        # Find filenames inside zip
        txt_files = [f for f in z.namelist() if f.endswith("dialogues_" + split_name + ".txt") or (split_name == "validation" and "validation" in f and f.endswith(".txt") and "act" not in f and "emotion" not in f)]
        act_files = [f for f in z.namelist() if "act" in f and f.endswith(".txt")]
        emo_files = [f for f in z.namelist() if "emotion" in f and f.endswith(".txt")]

        if not txt_files or not act_files:
            # Fallback search
            txt_files = [f for f in z.namelist() if f.endswith(".txt") and "act" not in f and "emotion" not in f]

        dialogue_file = txt_files[0]
        act_file = act_files[0]
        emo_file = emo_files[0] if emo_files else None

        print(f"  Dialogue text file: {dialogue_file}")
        print(f"  Dialogue act file : {act_file}")

        text_lines = z.read(dialogue_file).decode("utf-8", errors="ignore").splitlines()
        act_lines = z.read(act_file).decode("utf-8", errors="ignore").splitlines()
        emo_lines = z.read(emo_file).decode("utf-8", errors="ignore").splitlines() if emo_file else None

        records = []
        for d_id, (t_line, a_line) in enumerate(zip(text_lines, act_lines)):
            utterances = [u.strip() for u in t_line.split("__eou__") if u.strip()]
            acts = [int(a) for a in a_line.strip().split() if a.strip()]
            emos = [int(e) for e in emo_lines[d_id].strip().split() if e.strip()] if emo_lines else [0] * len(utterances)

            # Zip safely
            count = min(len(utterances), len(acts), len(emos))
            for u_id in range(count):
                act_id = acts[u_id]
                emo_id = emos[u_id]
                records.append({
                    "dialogue_id": d_id,
                    "turn_id": u_id,
                    "utterance": utterances[u_id],
                    "act_id": act_id - 1, # 0-indexed: 0, 1, 2, 3
                    "act_name": ACT2LABEL.get(act_id, "inform"),
                    "emotion_id": emo_id,
                    "emotion_name": EMO2LABEL.get(emo_id, "neutral"),
                })

        df = pd.DataFrame(records)
        out_csv = os.path.join(OUTPUT_DIR, f"{split_name}.csv")
        df.to_csv(out_csv, index=False)
        print(f"[DailyDialog] Saved {len(df)} utterances to {out_csv}")
        print(f"  Dialogue Acts Distribution:")
        print(df["act_name"].value_counts().to_string())
        return df


def main():
    print("=" * 70)
    print(" DOWNLOADING AND PREPARING DAILYDIALOG DATASET")
    print(f" Destination: {OUTPUT_DIR}")
    print("=" * 70)

    for split, url in SPLIT_URLS.items():
        download_and_parse_split(split, url)

    print("\n[Complete] DailyDialog download and preparation finished successfully!")


if __name__ == "__main__":
    main()
