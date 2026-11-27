"""
================================================================================
MELD Dataset - MediaPipe Face Detection & Cropping Preprocessor
Extracts 8-frame face-cropped sequences with 25% margin padding and center fallback.
Saves pre-extracted tensors as .pt files for 10x faster training.
================================================================================
"""

import os
import sys
import time
import argparse
import urllib.request
import cv2
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Model asset setup
_webapp_model = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "webapp", "models", "blaze_face_short_range.tflite"))
if os.path.exists(_webapp_model) and os.path.getsize(_webapp_model) > 0:
    MODEL_PATH = _webapp_model
else:
    MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(MODEL_DIR, exist_ok=True)
    MODEL_PATH = os.path.join(MODEL_DIR, "blaze_face_short_range.tflite")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) == 0:
    print(f"[MediaPipe] Downloading BlazeFace model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"[MediaPipe] Downloaded BlazeFace model ({os.path.getsize(MODEL_PATH)} bytes).")

IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def create_detector(model_path=MODEL_PATH, confidence=0.4):
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=confidence)
    return vision.FaceDetector.create_from_options(options)


def build_video_index(video_root):
    index = {}
    if video_root is None or not os.path.exists(video_root):
        return index
    for root, _, files in os.walk(video_root):
        for f in files:
            if f.endswith(".mp4"):
                index[f] = os.path.join(root, f)
    return index


def extract_and_crop_faces(video_path, detector, num_frames=8, image_size=224):
    """
    Extracts num_frames from video clip, detects the primary face with 25% padding,
    and returns a tensor of shape (num_frames, 3, image_size, image_size).
    Returns (tensor, face_detected_count).
    """
    if video_path is None or not os.path.exists(video_path):
        return torch.zeros(num_frames, 3, image_size, image_size), 0

    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        if total_frames <= 0 or H <= 0 or W <= 0:
            cap.release()
            return torch.zeros(num_frames, 3, image_size, image_size), 0

        if total_frames < num_frames:
            frame_indices = list(range(total_frames)) + [total_frames - 1] * (num_frames - total_frames)
        else:
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()

        crops = []
        face_detect_count = 0

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                crops.append(torch.zeros(3, image_size, image_size))
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection_result = detector.detect(mp_img)

            if detection_result.detections:
                face_detect_count += 1
                # Select the largest face by bounding box area (dominant speaking character)
                best_det = max(detection_result.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height)
                bb = best_det.bounding_box

                pad_x = int(bb.width * 0.25)
                pad_y = int(bb.height * 0.25)

                x1 = max(0, bb.origin_x - pad_x)
                y1 = max(0, bb.origin_y - pad_y)
                x2 = min(W, bb.origin_x + bb.width + pad_x)
                y2 = min(H, bb.origin_y + bb.height + pad_y)

                face_crop = rgb[y1:y2, x1:x2]
                if face_crop.size == 0:
                    face_crop = rgb
            else:
                # Graceful fallback: center crop of frame
                short_dim = min(H, W)
                cy, cx = H // 2, W // 2
                face_crop = rgb[cy - short_dim // 2 : cy + short_dim // 2, cx - short_dim // 2 : cx + short_dim // 2]

            face_resized = cv2.resize(face_crop, (image_size, image_size))
            tensor = IMAGE_TRANSFORM(face_resized.astype(np.float32) / 255.0)
            crops.append(tensor)

        cap.release()
        return torch.stack(crops, dim=0), face_detect_count
    except Exception as e:
        print(f"[Error] Face extraction failed for {video_path}: {e}")
        return torch.zeros(num_frames, 3, image_size, image_size), 0


def main():
    parser = argparse.ArgumentParser(description="Preprocess MELD video clips into face-cropped tensors using MediaPipe")
    parser.add_argument("--data_root", type=str, default="C:/content/MELD_data")
    parser.add_argument("--output_dir", type=str, default="C:/content/MELD_data/faces")
    parser.add_argument("--split", type=str, default="all", choices=["train", "dev", "test", "all"])
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for smoke testing (e.g. 50)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    detector = create_detector()

    # 1. Build index
    video_root = os.path.join(args.data_root, "raw", "extracted")
    print(f"[Indexer] Indexing video clips from: {video_root} ...")
    video_index = build_video_index(video_root)
    print(f"[Indexer] Found {len(video_index)} video clips.")

    # 2. Gather target rows from CSVs
    csv_dir = os.path.join(args.data_root, "csv")
    splits = ["dev", "test", "train"] if args.split == "all" else [args.split]
    
    records = []
    for s in splits:
        p = os.path.join(csv_dir, f"{s}_sent_emo.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)[["Dialogue_ID", "Utterance_ID"]].dropna()
            df["Split"] = s
            records.append(df)

    all_df = pd.concat(records, ignore_index=True)
    if args.limit:
        all_df = all_df.iloc[:args.limit]

    print(f"[Processor] Total utterances to process: {len(all_df)}")

    # 3. Batch extraction with resume capability
    total_processed = 0
    total_skipped = 0
    total_faces_detected = 0
    total_frames_checked = 0

    t0 = time.time()
    for _, row in tqdm(all_df.iterrows(), total=len(all_df), desc="Extracting Faces"):
        dia_id = row["Dialogue_ID"]
        utt_id = row["Utterance_ID"]
        out_fname = f"dia{dia_id}_utt{utt_id}.pt"
        out_path = os.path.join(args.output_dir, out_fname)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            total_skipped += 1
            continue

        v_name = f"dia{dia_id}_utt{utt_id}.mp4"
        v_path = video_index.get(v_name)

        face_tensor, face_count = extract_and_crop_faces(
            v_path, detector, num_frames=args.num_frames, image_size=args.image_size
        )
        # Save as half-precision float16 tensor to save 50% disk space
        torch.save(face_tensor.half(), out_path)

        total_processed += 1
        total_faces_detected += face_count
        total_frames_checked += args.num_frames

    elapsed = time.time() - t0
    hit_rate = (total_faces_detected / max(1, total_frames_checked)) * 100

    print("=" * 60)
    print(" PREPROCESSING COMPLETE")
    print(f"  Processed Clips  : {total_processed}")
    print(f"  Skipped (Cached) : {total_skipped}")
    print(f"  Face Hit Rate    : {hit_rate:.1f}% ({total_faces_detected}/{total_frames_checked} frames)")
    print(f"  Time Elapsed     : {elapsed:.1f}s")
    print(f"  Output Directory : {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
