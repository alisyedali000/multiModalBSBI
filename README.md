# BSBI CampusBot

BSBI CampusBot is a small multimodal campus assistant. It can use a campus image, a spoken question, or a typed question to identify a location and return useful information from a structured campus knowledge base.

The project uses CLIP with FAISS for image retrieval, Whisper for speech transcription, DistilBERT for intent classification, and a lightweight fusion MLP for combined image and text queries. The final answers are built from `knowledge_base/campus_kb.json`.

## Repository Contents

- `app.py` - Streamlit user interface.
- `src/` - application code for vision, speech, NLP, fusion, retrieval, and response formatting.
- `scripts/` - data exploration, index building, training, and evaluation scripts.
- `data/images/BSBI Dataset/` - campus image dataset used by the vision pipeline.
- `data/corpus/` - intent training and validation data.
- `data/audio/` - sample audio queries and transcripts for speech testing.
- `knowledge_base/campus_kb.json` - campus location records used for factual responses.
- `reports/figures/` - generated figures used to explain the system and results.

Trained models and FAISS indices are not committed. They are generated locally by the setup commands below.

## Setup

Python 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```bash
.venv\Scripts\activate
```

## Build The Project Artifacts

Run these commands from the repository root:

```bash
python scripts/build_intent_corpus.py
python scripts/02_build_faiss_index.py
python scripts/03_generate_voice_data.py
python scripts/04_train_intent_model.py
python scripts/05_train_fusion_mlp.py
```

This creates the local `models/` and `indices/` directories needed by the app.

## Evaluate

```bash
python scripts/06_evaluate_all.py
python scripts/01_explore_data.py
```

The evaluation script reports CLIP retrieval accuracy, DistilBERT intent metrics, Whisper WER, and Fusion MLP results.

## Run The App

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Docker

The Dockerfile expects `models/` and `indices/` to exist first, so run the training/index-building commands before building the image.

```bash
docker build -t bsbi-campusbot .
docker run -p 8501:8501 bsbi-campusbot
```

## Notes

The app processes uploaded images and audio for inference. It does not need API keys for the default local setup.
