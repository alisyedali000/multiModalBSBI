"""CLIP + FAISS image retrieval for campus location identification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def _faiss():
    import faiss

    return faiss

from src.config import (
    CLIP_MODEL_NAME,
    FAISS_INDEX_PATH,
    FAISS_META_PATH,
    INDICES_DIR,
    VISION_CAMPUS_GATE_ENABLED,
    VISION_CAMPUS_GATE_MAX_SCORE,
    VISION_CAMPUS_REJECT_MARGIN,
    VISION_CONFIDENT_ACCEPT,
    VISION_MIN_CONFIDENCE,
    VISION_MIN_SCORE_GAP,
)
from src.knowledge.retriever import KnowledgeBase
from src.vision.preprocess import load_image_for_clip

CAMPUS_PROMPTS = [
    "a photo inside BSBI university campus building in Berlin",
    "Berlin School of Business and Innovation campus interior hallway",
    "university campus classroom or office with BSBI signage",
]

NON_CAMPUS_PROMPTS = [
    "a generic stock photograph from the internet",
    "a random library or bookstore interior stock photo",
    "a restaurant bar or cafe interior",
    "a corporate logo or graphic design image",
]

SEARCH_POOL_SIZE = 50


class ClipFaissRetriever:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        self.model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(self.device)
        self.model.eval()
        self.index = None
        self.metadata: list[dict[str, Any]] = []
        self.kb = KnowledgeBase()
        self.text_embeddings: dict[str, np.ndarray] = {}
        self._campus_prompt_emb: np.ndarray | None = None
        self._non_campus_prompt_emb: np.ndarray | None = None

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        features = self.model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        features = self.model.get_text_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)

    def _ensure_campus_gate_embeddings(self) -> None:
        if self._campus_prompt_emb is not None:
            return
        campus = np.vstack([self.encode_text(t).squeeze() for t in CAMPUS_PROMPTS]).astype(np.float32)
        non_campus = np.vstack([self.encode_text(t).squeeze() for t in NON_CAMPUS_PROMPTS]).astype(np.float32)
        _faiss().normalize_L2(campus)
        _faiss().normalize_L2(non_campus)
        self._campus_prompt_emb = campus
        self._non_campus_prompt_emb = non_campus

    def _campus_gate_scores(self, query: np.ndarray) -> tuple[float, float, float]:
        """Return (campus_score, non_campus_score, margin) using CLIP zero-shot prompts."""
        self._ensure_campus_gate_embeddings()
        campus_scores = self._campus_prompt_emb @ query.T
        non_scores = self._non_campus_prompt_emb @ query.T
        campus_score = float(np.max(campus_scores))
        non_campus_score = float(np.max(non_scores))
        return campus_score, non_campus_score, campus_score - non_campus_score

    def build_index(self, manifest_rows: list[dict]) -> None:
        embeddings = []
        self.metadata = []
        self.text_embeddings = {}

        for loc in self.kb.locations:
            text = self.kb.clip_text(loc)
            self.text_embeddings[loc["id"]] = self.encode_text(text).squeeze()

        for row in manifest_rows:
            image = load_image_for_clip(row["image_path"])
            emb = self.encode_image(image).squeeze()
            embeddings.append(emb)
            self.metadata.append({
                "image_path": row["image_path"],
                "dataset_folder": row["dataset_folder"],
                "location_id": self.kb.by_folder.get(row["dataset_folder"], {}).get("id"),
                "source": "image",
            })

        for loc in self.kb.locations:
            embeddings.append(self.text_embeddings[loc["id"]])
            self.metadata.append({
                "image_path": None,
                "dataset_folder": loc["dataset_folder"],
                "location_id": loc["id"],
                "source": "text",
            })

        matrix = np.vstack(embeddings).astype(np.float32)
        faiss = _faiss()
        faiss.normalize_L2(matrix)
        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)
        self._save()

    def _save(self) -> None:
        INDICES_DIR.mkdir(parents=True, exist_ok=True)
        _faiss().write_index(self.index, str(FAISS_INDEX_PATH))
        with open(FAISS_META_PATH, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def load(self) -> bool:
        if not FAISS_INDEX_PATH.exists() or not FAISS_META_PATH.exists():
            return False
        self.index = _faiss().read_index(str(FAISS_INDEX_PATH))
        with open(FAISS_META_PATH, encoding="utf-8") as f:
            self.metadata = json.load(f)
        return True

    def _is_image_entry(self, meta: dict[str, Any]) -> bool:
        if meta.get("source") == "text":
            return False
        if meta.get("image_path"):
            return True
        return meta.get("source") != "text"

    def search(
        self,
        image: Image.Image,
        top_k: int = 3,
        images_only: bool = True,
    ) -> list[dict[str, Any]]:
        if self.index is None and not self.load():
            raise RuntimeError("FAISS index not built. Run scripts/02_build_faiss_index.py")

        query = self.encode_image(image)
        _faiss().normalize_L2(query)
        pool_size = min(SEARCH_POOL_SIZE, self.index.ntotal)
        scores, indices = self.index.search(query, pool_size)

        location_best: dict[str, dict[str, Any]] = {}
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            if images_only and not self._is_image_entry(meta):
                continue

            loc_id = meta.get("location_id")
            if not loc_id:
                continue

            prev = location_best.get(loc_id)
            if prev is None or score > prev["score"]:
                loc = self.kb.get_by_id(loc_id)
                location_best[loc_id] = {
                    "location_id": loc_id,
                    "location": loc,
                    "score": float(score),
                    "dataset_folder": meta.get("dataset_folder"),
                    "image_path": meta.get("image_path"),
                }

        results = sorted(location_best.values(), key=lambda item: item["score"], reverse=True)
        return results[:top_k]

    def _evaluate_confidence(
        self,
        results: list[dict[str, Any]],
        campus_gate: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not results:
            return {"accepted": False, "reason": "no_results", "confidence": 0.0, "score_gap": 0.0}

        best_score = results[0]["score"]
        second_score = results[1]["score"] if len(results) > 1 else 0.0
        score_gap = best_score - second_score

        if best_score >= VISION_CONFIDENT_ACCEPT:
            return {
                "accepted": True,
                "reason": None,
                "confidence": best_score,
                "score_gap": score_gap,
            }

        if (
            VISION_CAMPUS_GATE_ENABLED
            and campus_gate
            and best_score < VISION_CAMPUS_GATE_MAX_SCORE
            and campus_gate.get("margin", 0.0) < VISION_CAMPUS_REJECT_MARGIN
        ):
            return {
                "accepted": False,
                "reason": "not_campus",
                "confidence": best_score,
                "score_gap": score_gap,
                "campus_gate": campus_gate,
            }

        if best_score < VISION_MIN_CONFIDENCE:
            return {
                "accepted": False,
                "reason": "low_confidence",
                "confidence": best_score,
                "score_gap": score_gap,
            }
        if score_gap < VISION_MIN_SCORE_GAP:
            return {
                "accepted": False,
                "reason": "ambiguous",
                "confidence": best_score,
                "score_gap": score_gap,
            }
        return {
            "accepted": True,
            "reason": None,
            "confidence": best_score,
            "score_gap": score_gap,
        }

    def query_image(self, image_input, top_k: int = 3) -> dict[str, Any]:
        image = load_image_for_clip(image_input)
        query = self.encode_image(image)
        _faiss().normalize_L2(query)

        campus_gate = None
        if VISION_CAMPUS_GATE_ENABLED:
            campus_score, non_campus_score, margin = self._campus_gate_scores(query.squeeze())
            campus_gate = {
                "campus_score": campus_score,
                "non_campus_score": non_campus_score,
                "margin": margin,
            }

        results = self.search(image, top_k=top_k, images_only=True)
        if not results:
            return {
                "location": None,
                "location_id": None,
                "confidence": 0.0,
                "accepted": False,
                "rejection_reason": "no_results",
                "score_gap": 0.0,
                "top_matches": [],
                "campus_gate": campus_gate,
            }

        evaluation = self._evaluate_confidence(results, campus_gate=campus_gate)
        best = results[0]
        accepted = evaluation["accepted"]

        return {
            "location": best["location"] if accepted else None,
            "location_id": best["location_id"] if accepted else None,
            "confidence": evaluation["confidence"],
            "accepted": accepted,
            "rejection_reason": evaluation["reason"],
            "score_gap": evaluation["score_gap"],
            "top_matches": results,
            "best_guess": best["location"] if not accepted else None,
            "campus_gate": campus_gate,
        }
