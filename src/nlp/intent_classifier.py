"""DistilBERT intent classification and entity extraction."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

from src.config import DISTILBERT_MODEL_NAME, INTENT_MODEL_DIR, INTENTS
from src.knowledge.retriever import KnowledgeBase
from src.nlp.preprocess import normalize_text


class IntentClassifier:
    def __init__(self, model_dir: Path | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = model_dir or INTENT_MODEL_DIR
        self.kb = KnowledgeBase()
        self.intent_labels = INTENTS
        self.id2intent = {i: label for i, label in enumerate(self.intent_labels)}
        self.intent2id = {label: i for i, label in enumerate(self.intent_labels)}
        self.tokenizer = None
        self.model = None
        self._load()

    def _load(self) -> None:
        if (self.model_dir / "config.json").exists():
            self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_dir)
            self.model = DistilBertForSequenceClassification.from_pretrained(self.model_dir)
            saved_labels = set(self.model.config.id2label.values())
            if saved_labels != set(self.intent_labels):
                raise ValueError(
                    f"Saved intent model has labels {sorted(saved_labels)} but "
                    f"config expects {self.intent_labels}. "
                    "Run: python scripts/build_intent_corpus.py && python scripts/04_train_intent_model.py"
                )
        else:
            self.tokenizer = DistilBertTokenizer.from_pretrained(DISTILBERT_MODEL_NAME)
            self.model = DistilBertForSequenceClassification.from_pretrained(
                DISTILBERT_MODEL_NAME,
                num_labels=len(self.intent_labels),
                id2label=self.id2intent,
                label2id=self.intent2id,
            )
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def classify_intent(self, text: str) -> tuple[str, float]:
        """Return intent label and softmax confidence from DistilBERT only."""
        if not text or not text.strip():
            return "out_of_scope", 0.0

        inputs = self.tokenizer(
            normalize_text(text),
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=64,
        ).to(self.device)
        outputs = self.model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        pred_id = int(probs.argmax(dim=-1).item())
        confidence = float(probs[0, pred_id].item())
        return self.id2intent[pred_id], confidence

    @torch.no_grad()
    def predict(self, text: str) -> dict[str, Any]:
        """Classify intent via model; extract location via KB (no rule overrides)."""
        intent, confidence = self.classify_intent(text)
        location, loc_score = self.kb.extract_location(text)
        location_id = location["id"] if location else None

        return {
            "intent": intent,
            "confidence": confidence,
            "location": location,
            "location_id": location_id,
            "location_score": loc_score,
        }

    @torch.no_grad()
    def get_embedding(self, text: str) -> torch.Tensor:
        """Return DistilBERT [CLS]-equivalent pooled output (768-dim)."""
        inputs = self.tokenizer(
            normalize_text(text) if text else "",
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=64,
        ).to(self.device)
        outputs = self.model.distilbert(**inputs)
        hidden = outputs.last_hidden_state[:, 0, :]
        return hidden.squeeze(0).cpu()
