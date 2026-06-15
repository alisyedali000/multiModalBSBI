"""Central configuration for BSBI CampusBot."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images" / "BSBI Dataset"
AUDIO_DIR = DATA_DIR / "audio"
CORPUS_DIR = DATA_DIR / "corpus"
KB_PATH = PROJECT_ROOT / "knowledge_base" / "campus_kb.json"
INDICES_DIR = PROJECT_ROOT / "indices"
FAISS_INDEX_PATH = INDICES_DIR / "faiss_index.bin"
FAISS_META_PATH = INDICES_DIR / "faiss_meta.json"
INTENT_MODEL_DIR = PROJECT_ROOT / "models" / "intent"
FUSION_MODEL_DIR = PROJECT_ROOT / "models" / "fusion"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
WHISPER_MODEL_NAME = "base"

INTENTS = [
    "find_location",
    "ask_hours",
    "find_event",
    "ask_directions",
    "general_info",
    "identify_image",
    "bot_identity",
    "out_of_scope",
]

CLIP_DIM = 512
BERT_DIM = 768
FUSION_MODALITY_DIM = 2
FUSION_INPUT_DIM = CLIP_DIM + BERT_DIM + FUSION_MODALITY_DIM
FUSION_OVERRIDE_THRESHOLD = 0.5
FUSION_CLIP_TRUST_THRESHOLD = 0.85
FUSION_CANDIDATE_TOP_K = 3

# Hard floor — reject image matches below this cosine similarity.
VISION_MIN_CONFIDENCE = 0.75
# Accept at or above this score even when top-2 locations are close (novel campus photos).
VISION_CONFIDENT_ACCEPT = 0.80
# Ambiguity check only applies between MIN_CONFIDENCE and CONFIDENT_ACCEPT.
VISION_MIN_SCORE_GAP = 0.03
# CLIP zero-shot gate — only for the low-confidence band where stock photos cluster (~0.72–0.79).
VISION_CAMPUS_GATE_ENABLED = True
VISION_CAMPUS_GATE_MAX_SCORE = 0.80
# Reject when campus prompts lose to non-campus prompts by more than this margin.
VISION_CAMPUS_REJECT_MARGIN = -0.04
