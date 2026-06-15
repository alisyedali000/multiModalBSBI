---
title: BSBI Campus Assistant
emoji: 🏫
colorFrom: red
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
license: mit
suggested_hardware: cpu-upgrade
---

# BSBI Campus Assistant — Multi-Modal Chatbot

Smart campus tour and information assistant for BSBI, processing **image**, **voice**, and **text** inputs with CLIP+FAISS vision retrieval, Whisper ASR, and DistilBERT intent classification.

## Deploy on Hugging Face Spaces

See **[DEPLOY_HF.md](DEPLOY_HF.md)** for step-by-step instructions.

Quick summary:

1. Create a new **Docker** Space on [huggingface.co/new-space](https://huggingface.co/new-space)
2. Push this repo with **Git LFS** (required for `model.safetensors`, ~255 MB)
3. Wait for the Docker build (~10–20 min)
4. Open `https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE`

Use **CPU upgrade** hardware for better performance on the free tier.

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Build models and indices

```bash
python scripts/02_build_faiss_index.py
python scripts/03_generate_voice_data.py
python scripts/04_train_intent_model.py
python scripts/05_train_fusion_mlp.py
python scripts/06_evaluate_all.py
python scripts/01_explore_data.py
```

### 3. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501

## Docker (local or Hugging Face)

```bash
docker build -t bsbi-campusbot .
docker run -p 8501:8501 bsbi-campusbot
```

> **Note:** `indices/` and `models/` must exist before building. The image uses `requirements-space.txt` (CPU-only PyTorch) and pre-downloads CLIP + Whisper at build time.

### Optional: Ngrok live demo

```bash
ngrok http 8501
```

## Project Structure

- `app.py` — Streamlit chat UI
- `knowledge_base/campus_kb.json` — 24 campus locations
- `data/images/BSBI_Dataset/` — Symlink to campus photos
- `src/` — Vision, speech, NLP, fusion, and response modules
- `scripts/` — Data exploration, training, and evaluation

## Test Scenarios

1. Upload a Library photo (image only) → location identification
2. Voice: "Where is the student lounge on the 3rd floor?"
3. Text: "Is the cafeteria open on Sundays?"
4. Image + text: "What events are here?"
5. Multi-turn: "Where is the library?" → "What are the opening hours?"

## Privacy

All processing runs locally. No voice or image data is stored or sent to external services.
