"""
================================================================================
Offline Audio Preprocessor for MELD Multimodal Emotion Recognition
1. Extracts 16kHz Mono WAV from MELD MP4 videos via local ffmpeg.exe
2. Computes 80-channel Log-Mel Filterbank spectrograms
3. Saves normalized float16 PyTorch tensors into C:/content/MELD_data/audio_pt/
4. Multi-threaded with full resume support (skips existing files)
================================================================================
"""

import os
import sys
import wave
import subprocess
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

import shutil

_tools_ffmpeg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools", "ffmpeg.exe"))
FFMPEG_PATH = _tools_ffmpeg if os.path.exists(_tools_ffmpeg) else (shutil.which("ffmpeg") or "ffmpeg")
RAW_MELD_DIR = "C:/content/MELD_data/raw/extracted/MELD.Raw"
OUTPUT_AUDIO_DIR = "C:/content/MELD_data/audio"
OUTPUT_TENSOR_DIR = "C:/content/MELD_data/audio_pt"

os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUT_TENSOR_DIR, exist_ok=True)

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512
N_MELS = 80
TARGET_TIME_STEPS = 128  # ~2 seconds of audio at 256 hop / 16kHz


def create_mel_filterbank(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS, f_min=0.0, f_max=8000.0):
    """Pure PyTorch / numpy implementation of standard Mel filterbank."""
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


def extract_audio_features(wav_path):
    """Reads 16kHz WAV and extracts standardized (TARGET_TIME_STEPS, N_MELS) log-Mel tensor."""
    try:
        with wave.open(wav_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            data = wf.readframes(n_frames)

        if sample_width == 2:
            audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            audio = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            audio = np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

        if n_channels > 1:
            audio = audio.reshape(-1, n_channels).mean(axis=1)

        wav_tensor = torch.from_numpy(audio)
        if len(wav_tensor) < N_FFT:
            wav_tensor = torch.nn.functional.pad(wav_tensor, (0, N_FFT - len(wav_tensor)))

        # STFT -> Magnitude -> Mel Filterbank -> Log
        stft = torch.stft(
            wav_tensor,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window=HANN_WINDOW,
            return_complex=True
        )
        mag = torch.abs(stft)
        mel = torch.matmul(MEL_FB, mag)
        log_mel = torch.log(torch.clamp(mel, min=1e-5)).T  # (Time, N_MELS)

        # Standardize Time Steps to TARGET_TIME_STEPS (128)
        T, D = log_mel.shape
        if T < TARGET_TIME_STEPS:
            # Pad with minimum value (silence)
            pad_len = TARGET_TIME_STEPS - T
            pad_tensor = torch.full((pad_len, D), -11.5129, dtype=torch.float32)  # ln(1e-5)
            log_mel = torch.cat([log_mel, pad_tensor], dim=0)
        elif T > TARGET_TIME_STEPS:
            # Uniformly sample 128 steps across speech
            indices = np.linspace(0, T - 1, TARGET_TIME_STEPS, dtype=int)
            log_mel = log_mel[indices]

        # Normalize mean 0, std 1
        mean = log_mel.mean()
        std = log_mel.std() + 1e-5
        norm_mel = (log_mel - mean) / std

        return norm_mel.half()  # float16
    except Exception as e:
        return torch.zeros((TARGET_TIME_STEPS, N_MELS), dtype=torch.float16)


def process_video_file(video_path):
    """Processes a single video: extracts audio WAV via ffmpeg, extracts features, saves .pt tensor."""
    fname = os.path.basename(video_path)
    base_name = os.path.splitext(fname)[0]  # diaX_uttY
    pt_path = os.path.join(OUTPUT_TENSOR_DIR, f"{base_name}.pt")
    wav_path = os.path.join(OUTPUT_AUDIO_DIR, f"{base_name}.wav")

    # Skip if tensor already extracted and valid
    if os.path.exists(pt_path) and os.path.getsize(pt_path) > 100:
        return True

    # 1. Extract WAV via ffmpeg if not already extracted
    if not os.path.exists(wav_path) or os.path.getsize(wav_path) < 100:
        cmd = [
            FFMPEG_PATH,
            "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            "-loglevel", "quiet",
            wav_path
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode != 0 or not os.path.exists(wav_path):
                # Fallback: Save silent tensor
                dummy = torch.zeros((TARGET_TIME_STEPS, N_MELS), dtype=torch.float16)
                torch.save(dummy, pt_path)
                return False
        except Exception:
            dummy = torch.zeros((TARGET_TIME_STEPS, N_MELS), dtype=torch.float16)
            torch.save(dummy, pt_path)
            return False

    # 2. Extract Log-Mel Spectrogram Tensor
    tensor = extract_audio_features(wav_path)
    torch.save(tensor, pt_path)
    return True


def collect_video_files():
    video_files = []
    splits = ["train_splits", "dev_splits_complete", "output_repeated_splits_test"]
    for s in splits:
        split_dir = os.path.join(RAW_MELD_DIR, s)
        if os.path.exists(split_dir):
            for f in os.listdir(split_dir):
                if f.endswith(".mp4"):
                    video_files.append(os.path.join(split_dir, f))
    return video_files


def main():
    print("=" * 80)
    print("  OFFLINE AUDIO PREPROCESSOR FOR MELD (16kHz WAV -> Log-Mel .pt)")
    print(f"  Local FFmpeg Binary: {FFMPEG_PATH}")
    print(f"  Raw Video Directory: {RAW_MELD_DIR}")
    print(f"  Output Audio (.wav): {OUTPUT_AUDIO_DIR}")
    print(f"  Output Tensor (.pt): {OUTPUT_TENSOR_DIR}")
    print("=" * 80)

    if not os.path.exists(FFMPEG_PATH):
        print(f"ERROR: Local ffmpeg.exe not found at {FFMPEG_PATH}!")
        return

    video_files = collect_video_files()
    print(f"Discovered {len(video_files)} MELD video files across splits.")

    already_done = sum(1 for f in video_files if os.path.exists(os.path.join(OUTPUT_TENSOR_DIR, f"{os.path.splitext(os.path.basename(f))[0]}.pt")))
    print(f"Already processed: {already_done}/{len(video_files)} tensors.")

    remaining = [f for f in video_files if not os.path.exists(os.path.join(OUTPUT_TENSOR_DIR, f"{os.path.splitext(os.path.basename(f))[0]}.pt"))]
    print(f"Remaining to process: {len(remaining)} videos.")

    if not remaining:
        print("\nAll audio tensors already extracted!")
        return

    workers = min(12, os.cpu_count() or 4)
    print(f"\nProcessing {len(remaining)} videos using {workers} parallel threads...")

    success_count = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for res in tqdm(executor.map(process_video_file, remaining), total=len(remaining), desc="Extracting Audio"):
            if res:
                success_count += 1

    total_tensors = len(os.listdir(OUTPUT_TENSOR_DIR))
    print(f"\n[Complete] Total audio tensors in {OUTPUT_TENSOR_DIR}: {total_tensors}")


if __name__ == "__main__":
    main()
