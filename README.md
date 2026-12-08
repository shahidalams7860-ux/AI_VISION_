# AI Vision

Full-stack AI Vision web application with an **Obsidian Sunset Liquid Glass** interface, Dual-GPU (`CUDA` + `iGPU`) / Apple Silicon (`MPS`) / `CPU` support, live webcam bounding boxes, multimodal scene understanding, OCR, face recognition, and PWA installability.

## Features
- **Hybrid Vision Pipeline**: Local `YOLOv8` (`yolov8m.pt`) object localization on `cuda:0` paired with structured JSON Gemini Vision analysis (`gemini-3.5-flash-lite` -> `gemini-3.8-flash` fallback -> local-only fallback).
- **Live Webcam & Multi-Camera Switcher**: Smooth 30 FPS local overlay loop with throttled live inference (`deep_analyze=False`), plus **✨ Capture & AI Describe** (`deep_analyze=True`) and Web Speech API voice readout.
- **5 Analysis Modes**: Image, Object, Text (`EasyOCR`), Face (`DeepFace` with `known_faces/`), and Color (`KMeans` dominant palette).
- **Persistent Library, Auth & Settings**: SQLite (`vision.db`) storage for scan history and confidence thresholds, Argon2id + JWT authentication, and PWA support (`manifest.json` + `sw.js`).

## Quick Start

### 1. Configure Environment
Copy `.env.example` to `.env` and set your `GEMINI_API_KEY` (and optional `JWT_SECRET`):
```bash
cp .env.example .env
```

### 2. Launch
- **Windows**: Double-click `start_windows.bat`
- **macOS**: Run `chmod +x start_mac.command` once, then double-click `start_mac.command`

Both launchers create a Python 3.12 virtual environment (`venv/`), install dependencies from `requirements.txt`, start the FastAPI server on `http://0.0.0.0:8000`, and open `http://localhost:8000` in your browser.

> **Note on Model Weights (`yolov8m.pt`)**: Model weight files (`*.pt`) are ignored in `.gitignore` because `yolov8m.pt` exceeds 50 MB (~52.1 MB). **Ultralytics automatically downloads `yolov8m.pt` on first server startup.**
