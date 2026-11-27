"""
================================================================================
Offline Speech Foundation Feature Extractor (Wav2Vec 2.0 Base 960h)
Extracts 768-dimensional contextual speech representations from 16kHz WAVs:
- Raw 16kHz WAV -> Pretrained Wav2Vec 2.0 Transformer -> Mean Pooling -> (768,) float16
- Batched GPU extraction with resume support
- Destination: C:/content/MELD_data/audio_w2v/
================================================================================
"""

import os
import sys
import wave
import time
import numpy as np
import torch
from transformers import Wav2Vec2Model
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUDIO_SRC_DIR = "C:/content/MELD_data/audio"
OUTPUT_TENSOR_DIR = "C:/content/MELD_data/audio_w2v"
MODEL_NAME = "facebook/wav2vec2-base-960h"
MAX_AUDIO_LEN = 16000 * 8  # 8 seconds maximum (most MELD utterances are 1-4 seconds)
MIN_AUDIO_LEN = 1600        # 0.1 second minimum

os.makedirs(OUTPUT_TENSOR_DIR, exist_ok=True)


def load_wav_mono(wav_path):
    """Loads 16kHz mono WAV file into normalized float32 tensor."""
    try:
        with wave.open(wav_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            data = wf.readframes(n_frames)

        if len(data) == 0:
            return None

        if sample_width == 2:
            audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            audio = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            audio = np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

        if n_channels > 1:
            audio = audio.reshape(-1, n_channels).mean(axis=1)

        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 1e-4:
            return None

        if len(audio) > MAX_AUDIO_LEN:
            audio = audio[:MAX_AUDIO_LEN]
        elif len(audio) < MIN_AUDIO_LEN:
            audio = np.pad(audio, (0, MIN_AUDIO_LEN - len(audio)))

        # Standard speech normalization (zero mean, unit variance)
        audio = (audio - np.mean(audio)) / (np.std(audio) + 1e-6)
        return torch.from_numpy(audio).float()
    except Exception:
        return None


def main():
    print("=" * 80)
    print("  EXTRACTING WAV2VEC 2.0 SPEECH FOUNDATION EMBEDDINGS (768-D)")
    print(f"  Source Audio Directory : {AUDIO_SRC_DIR}")
    print(f"  Target Tensor Directory: {OUTPUT_TENSOR_DIR}")
    print(f"  Device                 : {DEVICE}")
    print(f"  Model                  : {MODEL_NAME}")
    print("=" * 80)

    if not os.path.exists(AUDIO_SRC_DIR):
        print(f"[Error] Audio directory {AUDIO_SRC_DIR} not found.")
        return

    wav_files = [f for f in os.listdir(AUDIO_SRC_DIR) if f.lower().endswith(".wav")]
    print(f"Total WAV files discovered: {len(wav_files)}")

    # Filter out already extracted files
    pending_files = []
    for f in wav_files:
        base_name = os.path.splitext(f)[0]
        out_path = os.path.join(OUTPUT_TENSOR_DIR, f"{base_name}.pt")
        if not (os.path.exists(out_path) and os.path.getsize(out_path) > 100):
            pending_files.append(f)

    print(f"Already extracted : {len(wav_files) - len(pending_files)}")
    print(f"Pending extraction: {len(pending_files)}")

    if not pending_files:
        print("[All Done] All audio files are already extracted.")
        return

    print("Loading pretrained Wav2Vec 2.0 model...")
    model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()

    # Freeze feature extractor for inference
    for p in model.parameters():
        p.requires_grad = False

    batch_size = 16
    start_time = time.time()

    with torch.inference_mode():
        for i in tqdm(range(0, len(pending_files), batch_size), desc="Extracting"):
            batch_filenames = pending_files[i : i + batch_size]
            waveforms = []
            valid_indices = []

            for idx, fname in enumerate(batch_filenames):
                wav_path = os.path.join(AUDIO_SRC_DIR, fname)
                tensor = load_wav_mono(wav_path)
                if tensor is not None:
                    waveforms.append(tensor)
                    valid_indices.append(idx)
                else:
                    # Save zero embedding fallback
                    base_name = os.path.splitext(fname)[0]
                    torch.save(torch.zeros(768, dtype=torch.float16), os.path.join(OUTPUT_TENSOR_DIR, f"{base_name}.pt"))

            if not waveforms:
                continue

            # Pad batch to max length in this batch
            max_len = max(len(w) for w in waveforms)
            padded = torch.zeros(len(waveforms), max_len, dtype=torch.float32)
            attention_mask = torch.zeros(len(waveforms), max_len, dtype=torch.long)

            for b_idx, w in enumerate(waveforms):
                padded[b_idx, : len(w)] = w
                attention_mask[b_idx, : len(w)] = 1

            padded = padded.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)

            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                outputs = model(padded, attention_mask=attention_mask)
                hidden_states = outputs.last_hidden_state  # (B, T_frames, 768)

                # Mean pooling across valid frame lengths
                mask_expanded = model._get_feature_vector_attention_mask(hidden_states.shape[1], attention_mask)
                mask_expanded = mask_expanded.unsqueeze(-1).float()  # (B, T_frames, 1)
                sum_embeddings = (hidden_states * mask_expanded).sum(dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                pooled_embeddings = (sum_embeddings / sum_mask).half().cpu()  # (B, 768) float16

            for b_idx, orig_idx in enumerate(valid_indices):
                fname = batch_filenames[orig_idx]
                base_name = os.path.splitext(fname)[0]
                out_path = os.path.join(OUTPUT_TENSOR_DIR, f"{base_name}.pt")
                torch.save(pooled_embeddings[b_idx], out_path)

    elapsed = time.time() - start_time
    print(f"\n[Completed] Extracted {len(pending_files)} audio embeddings in {elapsed:.1f}s ({len(pending_files)/max(elapsed, 1e-4):.1f} files/sec).")


if __name__ == "__main__":
    main()
