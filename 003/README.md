# Tri-Modal Deep Learning Framework for Joint Emotion Recognition & Communicative Intention Detection

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-4.30+-ffd21e.svg?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-BlazeFace-0078D4.svg?logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Gradio](https://img.shields.io/badge/UI-Gradio-orange.svg?logo=gradio&logoColor=white)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An ultra-lightweight, high-accuracy multi-task deep learning framework for joint **7-Class Affective Emotion Recognition** and **7-Class Communicative Intention Detection** from conversational dialogue.

---

## 🌟 Key Features

* **True Tri-Modal Fusion**: Synchronizes **Text** (DistilBERT), **Facial Video** (MobileNetV3-Small on 8-frame 25% padded face crops), and **Speech Audio** (768-D Wav2Vec 2.0 representations).
* **3-Way Dynamic Softmax Gating**: Adaptive cross-attention fusion dynamically modulates modality weights ($\alpha_{\text{txt}}, \alpha_{\text{vid}}, \alpha_{\text{aud}}$) based on conversational context and modality presence.
* **Missing-Modality Robustness**: Learnable missing embeddings prevent distribution shift and catastrophic attention collapse when visual or audio tracks are absent.
* **Compound Multi-Task Deep Supervision**: Mitigates visual/audio gate collapse using unimodal auxiliary supervision heads:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{emo}} + \alpha \mathcal{L}_{\text{intent}} + \lambda_{\text{txt}}\mathcal{L}_{\text{txt}} + \lambda_{\text{vid}}\mathcal{L}_{\text{vid}} + \lambda_{\text{aud}}\mathcal{L}_{\text{aud}}$$
* **Interactive Web Demonstration**: Full-featured Gradio web interface supporting real-time webcam video, microphone speech, file uploads, attention gauges, and probability radar visualizations.

---

## 📊 Empirical Performance (MELD Test Set, $N = 2,610$)

| Task / Objective | Accuracy | Weighted F1 | Macro F1 |
| :--- | :---: | :---: | :---: |
| **Communicative Intention (7 Classes)** | **70.69%** | **69.92%** | **44.97%** |
| **Affective Emotion (7 Classes)** | **60.38%** | **59.08%** | **45.92%** |
| **Joint Multitask F1** | — | **64.50%** | — |

---

## 📁 Repository Structure

```
003/
├── README.md                      # Comprehensive project documentation
├── requirements.txt               # Python package dependencies
├── .gitignore                     # Git rules for PyTorch checkpoints, caches & media
│
├── data/                          # Data acquisition & feature extraction pipelines
│   ├── download_dailydialog.py    # Downloads DailyDialog dataset for intention pretraining
│   ├── distill_meld_intents.py    # Distills 7-class communicative intent labels onto MELD
│   ├── preprocess_face_crops.py   # Extracts 25% padded face crops via MediaPipe BlazeFace
│   ├── preprocess_audio.py        # Extracts 80-channel log-Mel spectrogram DSP filterbanks
│   └── extract_wav2vec_features.py# Extracts 768-D Wav2Vec 2.0 speech foundation embeddings
│
├── models/                        # Modular neural network architectures
│   ├── __init__.py                # Model package exports
│   ├── text_encoder.py            # DistilBERT encoder (CLS + Mean token pooling)
│   ├── video_encoder.py           # MobileNetV3-Small 8-frame temporal video encoder
│   ├── audio_encoder.py           # Wav2Vec 2.0 speech foundation projector
│   ├── fusion.py                  # Tri-Modal Cross-Attention with 3-Way Dynamic Gating
│   └── trimodal_model.py          # Unified Tri-Modal Multi-Task Classifier
│
├── training/                      # Model training & optimization scripts
│   ├── train_trimodal.py          # Main Tri-Modal training script (Flagship SOTA)
│   ├── train_multitask.py         # Bi-Modal (Text + Video) multitask training
│   ├── train_auxiliary.py         # Visual encoder pretraining with deep supervision
│   └── train_intent_teacher.py    # DailyDialog intent teacher distillation training
│
└── webapp/                        # Real-time Interactive Web Application
    ├── app.py                     # Gradio multi-modal web demonstration
    ├── models/
    │   └── blaze_face_short_range.tflite # Bundled MediaPipe BlazeFace detector (229 KB)
    └── temp_audio/
        └── .gitkeep               # Directory placeholder for audio buffer
```

---

## ⚙️ Installation & Environment Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/multimodal-emotion-intent.git
cd multimodal-emotion-intent
```

### 2. Create and Activate a Virtual Environment
```bash
# On Linux / macOS:
python3 -m venv venv
source venv/bin/activate

# On Windows (PowerShell):
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note**: For audio decoding from video files in `preprocess_audio.py` and `webapp/app.py`, make sure system `ffmpeg` is installed and available in your `PATH`.
> - Ubuntu/Debian: `sudo apt install ffmpeg`
> - macOS (Homebrew): `brew install ffmpeg`
> - Windows: `winget install Gyan.FFmpeg` or download from [ffmpeg.org](https://ffmpeg.org/).

---

## 🚀 Quick Execution Guide

### 1. Run the Interactive Web Demonstration
Launch the Gradio web interface locally:
```bash
python webapp/app.py
```
Open your browser at `http://127.0.0.1:7860`. You can upload videos, speak through your microphone, test webcam snapshots, or type text dialogue turns to see real-time multi-modal emotion and intention predictions along with modality attention weights.

---

### 2. Training the Pipeline from Scratch

#### Step A: Download DailyDialog & Train Intent Teacher
```bash
# Download DailyDialog dataset
python data/download_dailydialog.py

# Train the intent teacher model
python training/train_intent_teacher.py
```

#### Step B: Distill Communicative Intents onto MELD
```bash
python data/distill_meld_intents.py
```

#### Step C: Offline Feature Preprocessing
```bash
# Extract 25% padded MediaPipe face crops (8 frames per video clip)
python data/preprocess_face_crops.py

# Extract Wav2Vec 2.0 speech features
python data/extract_wav2vec_features.py
```

#### Step D: Train Flagship Tri-Modal Multi-Task Model
```bash
python training/train_trimodal.py
```
*The training script dynamically saves checkpoints to `checkpoints/trimodal/checkpoint_trimodal_best.pt` and automatically evaluates on the MELD test set.*

---

## 🧠 Model Architecture Details

```
                      [ Text Utterance ]
                              │
                     DistilBERT Encoder
                      (Layers 4-5 tuned)
                              │
                        Text Embed (256-d)  ───► Query (Q)
                                                      │
 [ 8-Frame Face Crops ] ──► MobileNetV3 ──► Video (K,V) ──► Cross-Attention ──► Softmax Gating (α) ──► Fused Representation
                                                      │                                                       │
 [ Speech Audio WAV ]   ──► Wav2Vec 2.0 ──► Audio (K,V) ──► Cross-Attention                                  │
                                                                                                              ├─► Emotion Classifier (7)
                                                                                                              └─► Intent Classifier (7)
```

1. **Text Stream**: `distilbert-base-uncased` with layers 0–3 frozen and layers 4–5 fine-tuned. Concatenates first-token `[CLS]` with mask-aware mean token pooling, projected to 256-d.
2. **Vision Stream**: `mobilenet_v3_small` extracting features across 8 uniform frames per clip, projected and temporally mean-pooled to 256-d.
3. **Audio Stream**: Pretrained `facebook/wav2vec2-base-960h` foundation model producing 768-d mean pooled representations, projected through a non-linear LayerNorm residual MLP to 256-d.
4. **Attention Gating**: Cross-attention with text queries produces aligned visual and acoustic representations. A 3-way softmax gating layer calculates dynamic modality weights $\alpha_{\text{txt}}, \alpha_{\text{vid}}, \alpha_{\text{aud}}$, re-normalized over active modalities.

---

## 📄 License
This project is licensed under the MIT License.
