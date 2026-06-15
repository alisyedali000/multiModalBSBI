#!/usr/bin/env python3
"""Data exploration plots for report."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd

from src.config import AUDIO_DIR, CORPUS_DIR, FIGURES_DIR
from src.nlp.preprocess import load_corpus, vocabulary_stats, train_val_split
from src.speech.features import audio_duration
from src.vision.preprocess import build_manifest


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()

    # Images per location
    counts = manifest.groupby("location").size().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    counts.plot(kind="barh", ax=ax, color="#1a3a6b")
    ax.set_title("Images per Campus Location")
    ax.set_xlabel("Count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "images_per_location.png", dpi=150)
    plt.close()

    # Category distribution
    cat_counts = manifest["category"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(cat_counts, labels=cat_counts.index, autopct="%1.1f%%", startangle=140)
    ax.set_title("Image Category Distribution")
    fig.savefig(FIGURES_DIR / "category_distribution.png", dpi=150)
    plt.close()

    # Sample grid per floor
    floors = manifest["floor"].unique()
    for floor in floors:
        floor_df = manifest[manifest["floor"] == floor].head(4)
        if floor_df.empty:
            continue
        fig, axes = plt.subplots(1, min(4, len(floor_df)), figsize=(12, 3))
        if len(floor_df) == 1:
            axes = [axes]
        for ax, (_, row) in zip(axes, floor_df.iterrows()):
            img = plt.imread(row["image_path"])
            ax.imshow(img)
            ax.set_title(row["location"][:20], fontsize=8)
            ax.axis("off")
        fig.suptitle(f"Sample Images — {floor}")
        fig.tight_layout()
        safe = floor.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"samples_{safe}.png", dpi=150)
        plt.close()

    # Intent vocabulary
    corpus_path = CORPUS_DIR / "intent_train.json"
    if corpus_path.exists():
        corpus = load_corpus(corpus_path)
        vocab = vocabulary_stats(corpus)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(vocab["token"], vocab["count"], color="#c9a227")
        ax.set_title("Intent Corpus — Top Tokens")
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "intent_vocabulary.png", dpi=150)
        plt.close()

        intent_counts = pd.Series([c["intent"] for c in corpus]).value_counts()
        fig, ax = plt.subplots(figsize=(8, 5))
        intent_counts.plot(kind="bar", ax=ax, color="#1a3a6b")
        ax.set_title("Intent Class Distribution")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "intent_distribution.png", dpi=150)
        plt.close()

    # Audio duration histogram
    audio_files = list(AUDIO_DIR.glob("*.mp3")) + list(AUDIO_DIR.glob("*.wav"))
    if audio_files:
        durations = [audio_duration(f) for f in audio_files]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(durations, bins=15, color="#1a3a6b", edgecolor="white")
        ax.set_title("Voice Query Audio Duration")
        ax.set_xlabel("Seconds")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "audio_duration.png", dpi=150)
        plt.close()

    manifest.to_csv(FIGURES_DIR.parent / "image_manifest.csv", index=False)
    print(f"Exploration complete. Figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
