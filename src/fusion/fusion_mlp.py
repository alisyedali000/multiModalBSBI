"""Fusion MLP combining CLIP and DistilBERT embeddings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.config import (
    BERT_DIM,
    CLIP_DIM,
    FUSION_INPUT_DIM,
    FUSION_MODEL_DIR,
    FUSION_MODALITY_DIM,
)


def _l2_normalize(arr: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    if isinstance(arr, torch.Tensor):
        norm = arr.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return arr / norm
    flat = np.asarray(arr, dtype=np.float32).flatten()
    norm = np.linalg.norm(flat)
    if norm < 1e-8:
        return flat
    return flat / norm


class FusionMLP(nn.Module):
    def __init__(self, input_dim: int, num_locations: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_locations),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FusionPredictor:
    def __init__(
        self,
        location_ids: list[str],
        device: str | None = None,
        load_weights: bool = True,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.location_ids = location_ids
        self.id2idx = {lid: i for i, lid in enumerate(location_ids)}
        self.model = FusionMLP(FUSION_INPUT_DIM, len(location_ids)).to(self.device)
        if load_weights:
            self._load()

    def _load(self) -> None:
        weights_path = FUSION_MODEL_DIR / "fusion_mlp.pt"
        meta_path = FUSION_MODEL_DIR / "fusion_meta.json"
        if weights_path.exists() and meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            self.location_ids = meta["location_ids"]
            self.id2idx = {lid: i for i, lid in enumerate(self.location_ids)}
            self.model = FusionMLP(FUSION_INPUT_DIM, len(self.location_ids)).to(self.device)
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

    def save(self) -> None:
        FUSION_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), FUSION_MODEL_DIR / "fusion_mlp.pt")
        with open(FUSION_MODEL_DIR / "fusion_meta.json", "w", encoding="utf-8") as f:
            json.dump({"location_ids": self.location_ids, "input_dim": FUSION_INPUT_DIM}, f, indent=2)

    def build_vector(
        self,
        clip_emb: np.ndarray | torch.Tensor | None,
        bert_emb: np.ndarray | torch.Tensor | None,
    ) -> torch.Tensor:
        clip = np.zeros(CLIP_DIM, dtype=np.float32)
        bert = np.zeros(BERT_DIM, dtype=np.float32)
        has_clip, has_bert = 0.0, 0.0
        if clip_emb is not None:
            clip = np.asarray(_l2_normalize(clip_emb), dtype=np.float32).flatten()[:CLIP_DIM]
            has_clip = 1.0
        if bert_emb is not None:
            bert = np.asarray(_l2_normalize(bert_emb), dtype=np.float32).flatten()[:BERT_DIM]
            has_bert = 1.0
        modality = np.array([has_clip, has_bert], dtype=np.float32)
        fused = np.concatenate([clip, bert, modality])
        return torch.as_tensor(fused, dtype=torch.float32).unsqueeze(0).to(self.device)

    def _masked_logits(
        self,
        logits: torch.Tensor,
        candidates: list[str] | None,
    ) -> torch.Tensor:
        if not candidates:
            return logits
        unique = list(dict.fromkeys(candidates))
        masked = torch.full_like(logits, float("-inf"))
        for cid in unique:
            idx = self.id2idx.get(cid)
            if idx is not None:
                masked[0, idx] = logits[0, idx]
        if torch.all(torch.isneginf(masked)):
            return logits
        return masked

    @torch.no_grad()
    def predict(
        self,
        clip_emb=None,
        bert_emb=None,
        candidates: list[str] | None = None,
    ) -> tuple[str | None, float]:
        x = self.build_vector(clip_emb, bert_emb)
        logits = self.model(x)
        logits = self._masked_logits(logits, candidates)
        probs = torch.softmax(logits, dim=-1)
        idx = int(probs.argmax(dim=-1).item())
        confidence = float(probs[0, idx].item())
        if confidence <= 0.0 or idx not in range(len(self.location_ids)):
            return None, 0.0
        return self.location_ids[idx], confidence

    @torch.no_grad()
    def predict_top_k(
        self,
        clip_emb=None,
        bert_emb=None,
        candidates: list[str] | None = None,
        k: int = 3,
    ) -> list[tuple[str, float]]:
        x = self.build_vector(clip_emb, bert_emb)
        logits = self.model(x)
        logits = self._masked_logits(logits, candidates)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        k = min(k, int((probs > 0).sum().item()) or 1)
        top_probs, top_idx = torch.topk(probs, k=k)
        return [
            (self.location_ids[int(i)], float(p))
            for p, i in zip(top_probs.tolist(), top_idx.tolist())
            if int(i) in range(len(self.location_ids))
        ]
