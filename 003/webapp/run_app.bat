@echo off
title Multimodal Emotion Classifier - Gradio Web Application
cd /d "%~dp0"
echo ======================================================================
echo  Launching Multimodal Emotion Recognition AI Web App
echo  Architecture: DistilBERT + MobileNetV3 (Face Crops) + Cross-Attention
echo  Local URL: http://127.0.0.1:7860
echo ======================================================================
python app.py
pause
