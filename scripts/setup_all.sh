#!/bin/bash
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
python scripts/03_generate_voice_data.py
python scripts/02_build_faiss_index.py
python scripts/04_train_intent_model.py
python scripts/05_train_fusion_mlp.py
python scripts/06_evaluate_all.py
python scripts/01_explore_data.py
echo "Setup complete. Run: streamlit run app.py"
