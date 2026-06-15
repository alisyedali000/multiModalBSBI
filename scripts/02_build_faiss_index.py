#!/usr/bin/env python3
"""Build CLIP + FAISS index from campus images and KB text."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vision.clip_faiss import ClipFaissRetriever
from src.vision.preprocess import build_manifest


def main():
    manifest = build_manifest()
    rows = manifest.to_dict(orient="records")
    print(f"Indexing {len(rows)} images...")
    retriever = ClipFaissRetriever()
    retriever.build_index(rows)
    print("FAISS index built successfully.")


if __name__ == "__main__":
    main()
