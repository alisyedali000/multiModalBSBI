"""Text preprocessing for intent classification."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer

from src.config import CORPUS_DIR, DISTILBERT_MODEL_NAME


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "need", "dare",
    "ought", "used", "to", "of", "in", "for", "on", "with", "at", "by",
    "from", "up", "about", "into", "through", "during", "before", "after",
    "above", "below", "between", "out", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
}


def get_tokenizer() -> DistilBertTokenizer:
    return DistilBertTokenizer.from_pretrained(DISTILBERT_MODEL_NAME)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s\?]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def remove_stopwords(text: str) -> str:
    tokens = normalize_text(text).split()
    return " ".join(t for t in tokens if t not in STOP_WORDS)


def load_corpus(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_corpus(data: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def train_val_split(
    corpus: list[dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    train, val = train_test_split(
        corpus,
        test_size=val_ratio,
        random_state=seed,
        stratify=[item["intent"] for item in corpus],
    )
    return list(train), list(val)


def tokenize_for_bert(texts: list[str], tokenizer: DistilBertTokenizer, max_length: int = 64):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def vocabulary_stats(corpus: list[dict]) -> pd.DataFrame:
    from collections import Counter
    counter: Counter = Counter()
    for item in corpus:
        counter.update(remove_stopwords(item["text"]).split())
    return pd.DataFrame(counter.most_common(30), columns=["token", "count"])
