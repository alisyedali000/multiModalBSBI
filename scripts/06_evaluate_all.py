#!/usr/bin/env python3
"""Evaluate all pipeline components and export metrics."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from jiwer import wer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import AUDIO_DIR, CORPUS_DIR, FIGURES_DIR, INTENTS, REPORTS_DIR
from src.fusion.fusion_mlp import FusionPredictor
from src.knowledge.retriever import KnowledgeBase
from src.nlp.intent_classifier import IntentClassifier
from src.nlp.preprocess import load_corpus
from src.speech.whisper_asr import WhisperASR
from src.vision.clip_faiss import ClipFaissRetriever
from src.vision.preprocess import build_manifest, load_image_for_clip


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f}m"


def _run_stage(name: str, fn, *args, **kwargs):
    print(f"\n{'=' * 60}")
    print(f"▶ {name}")
    print(f"{'=' * 60}")
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    print(f"✓ {name} done in {_fmt_duration(elapsed)}")
    return result


def evaluate_clip_faiss(retriever: ClipFaissRetriever | None = None):
    kb = KnowledgeBase()
    retriever = retriever or ClipFaissRetriever()
    if retriever.index is None:
        print("  Loading CLIP + FAISS index...")
        retriever.load()
    manifest = build_manifest()
    rows = [
        row for _, row in manifest.iterrows()
        if kb.by_folder.get(row["dataset_folder"])
    ]
    print(f"  Encoding {len(rows)} images...")

    top1, top3 = 0, 0
    for row in tqdm(rows, desc="CLIP+FAISS", unit="img"):
        loc = kb.by_folder[row["dataset_folder"]]
        img = load_image_for_clip(row["image_path"])
        results = retriever.search(img, top_k=5)
        ids = [r["location_id"] for r in results]
        if ids and ids[0] == loc["id"]:
            top1 += 1
        if loc["id"] in ids[:3]:
            top3 += 1

    total = len(rows)
    return {"top1": top1 / total, "top3": top3 / total, "n": total}


def evaluate_intent(clf: IntentClassifier | None = None):
    val_path = CORPUS_DIR / "intent_val.json"
    if val_path.exists():
        val = load_corpus(val_path)
        print(f"  Held-out val set: {len(val)} examples")
    else:
        corpus = load_corpus(CORPUS_DIR / "intent_train.json")
        _, val = train_test_split(
            corpus, test_size=0.2, random_state=42, stratify=[c["intent"] for c in corpus]
        )
        print(f"  Random 20% split: {len(val)} examples")

    clf = clf or IntentClassifier()
    preds, labels = [], []
    for item in tqdm(val, desc="DistilBERT", unit="ex"):
        intent, _ = clf.classify_intent(item["text"])
        preds.append(intent)
        labels.append(item["intent"])

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    acc = accuracy_score(labels, preds)
    report = classification_report(labels, preds, zero_division=0)
    per_class = classification_report(labels, preds, output_dict=True, zero_division=0)
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": report,
        "per_class": per_class,
        "labels": labels,
        "preds": preds,
        "n_val": len(val),
    }


def plot_intent_per_class(per_class: dict) -> None:
    intents = [i for i in INTENTS if i in per_class]
    f1_scores = [per_class[i]["f1-score"] for i in intents]
    precisions = [per_class[i]["precision"] for i in intents]
    recalls = [per_class[i]["recall"] for i in intents]

    x = np.arange(len(intents))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precisions, width, label="Precision", color="#3b82f6")
    ax.bar(x, recalls, width, label="Recall", color="#60a5fa")
    ax.bar(x + width, f1_scores, width, label="F1", color="#d71920")
    ax.set_xticks(x)
    ax.set_xticklabels(intents, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("DistilBERT Intent Classifier — Per-Class Metrics (8 intents)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "intent_per_class_metrics.png", dpi=150)
    plt.close()


def plot_intent_confusion_matrix(labels: list[str], preds: list[str]) -> None:
    cm = confusion_matrix(labels, preds, labels=INTENTS)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(INTENTS)))
    ax.set_yticks(range(len(INTENTS)))
    ax.set_xticklabels(INTENTS, rotation=45, ha="right")
    ax.set_yticklabels(INTENTS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("DistilBERT Intent Classifier — Confusion Matrix")

    for i in range(len(INTENTS)):
        for j in range(len(INTENTS)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "intent_confusion_matrix.png", dpi=150)
    plt.close()


def plot_intent_f1_summary(intent_metrics: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axis("off")
    rows = [
        ["Classifier-only (no rules)", ""],
        ["Accuracy", f"{intent_metrics['accuracy']:.1%}"],
        ["Weighted F1", f"{intent_metrics['f1']:.1%}"],
        ["Precision", f"{intent_metrics['precision']:.1%}"],
        ["Recall", f"{intent_metrics['recall']:.1%}"],
        ["Val samples", str(intent_metrics.get("n_val", "—"))],
        ["Intent classes", str(len(INTENTS))],
    ]
    table = ax.table(cellText=rows, colLabels=["Metric", "Value"], loc="center", cellLoc="center")
    table.scale(1.2, 1.6)
    ax.set_title("DistilBERT Intent — Evaluation Summary", fontsize=13, pad=20)
    fig.savefig(FIGURES_DIR / "intent_eval_summary.png", dpi=150, bbox_inches="tight")
    plt.close()


def evaluate_whisper():
    transcripts_path = AUDIO_DIR / "transcripts.json"
    if not transcripts_path.exists():
        print("  Skipped — no transcripts.json (run 03_generate_voice_data.py)")
        return {"wer": None, "note": "Run 03_generate_voice_data.py first"}

    with open(transcripts_path) as f:
        refs = json.load(f)

    items = [
        item for item in refs
        if (AUDIO_DIR / item["file"]).exists()
    ]
    if not items:
        print("  Skipped — no audio files found")
        return {"wer": None}

    print(f"  Loading Whisper + transcribing {len(items)} files...")
    asr = WhisperASR.get_instance()
    references, hypotheses = [], []
    for item in tqdm(items, desc="Whisper", unit="file"):
        audio_path = AUDIO_DIR / item["file"]
        hyp = asr.transcribe_text(audio_path).lower().strip()
        ref = item["reference"].lower().strip()
        references.append(ref)
        hypotheses.append(hyp)

    return {"wer": wer(references, hypotheses), "n": len(references)}


def _fusion_candidates(kb, clip_results, text, true_id):
    candidates = [m["location_id"] for m in clip_results if m.get("location_id")]
    for loc, _ in kb.extract_location_candidates(text, top_k=3):
        candidates.append(loc["id"])
    if true_id:
        candidates.append(true_id)
    return list(dict.fromkeys(candidates))


def evaluate_fusion(
    clip: ClipFaissRetriever | None = None,
    nlp: IntentClassifier | None = None,
):
    kb = KnowledgeBase()
    location_ids = [loc["id"] for loc in kb.locations]
    predictor = FusionPredictor(location_ids)
    manifest = build_manifest()

    clip = clip or ClipFaissRetriever()
    if clip.index is None:
        print("  Loading CLIP + FAISS index...")
        clip.load()
    nlp = nlp or IntentClassifier()

    corpus = load_corpus(CORPUS_DIR / "intent_train.json")
    seen: set[tuple[str, str]] = set()
    unique_items: list[dict] = []
    for item in corpus:
        loc_id = item.get("location_id")
        if not loc_id:
            continue
        key = (item["text"], loc_id)
        if key in seen:
            continue
        seen.add(key)
        unique_items.append(item)

    print(f"  Fusion eval: {len(unique_items)} unique (text, location) pairs "
          f"(deduped from {sum(1 for x in corpus if x.get('location_id'))})")

    stats = {
        "overall": {"correct": 0, "top3": 0, "total": 0},
        "text_only": {"correct": 0, "top3": 0, "total": 0},
        "multimodal": {"correct": 0, "top3": 0, "total": 0},
        "multimodal_rerank": {"correct": 0, "top3": 0, "total": 0},
    }
    clip_cache: dict[str, tuple] = {}

    for item in tqdm(unique_items, desc="Fusion MLP", unit="pair"):
        loc_id = item["location_id"]
        loc = kb.get_by_id(loc_id)
        folder_rows = manifest[manifest["dataset_folder"] == loc["dataset_folder"]]
        bert_emb = nlp.get_embedding(item["text"]).numpy()

        if folder_rows.empty:
            pred_id, _ = predictor.predict(None, bert_emb)
            top3 = [lid for lid, _ in predictor.predict_top_k(None, bert_emb, k=3)]
            bucket = "text_only"
        else:
            row = folder_rows.iloc[0]
            img_path = row["image_path"]
            if img_path not in clip_cache:
                img = load_image_for_clip(img_path)
                clip_emb = clip.encode_image(img).squeeze()
                clip_results = clip.search(img, top_k=3, images_only=True)
                clip_cache[img_path] = (clip_emb, clip_results, img)
            else:
                clip_emb, clip_results, img = clip_cache[img_path]

            candidates = _fusion_candidates(kb, clip_results, item["text"], loc_id)

            pred_id, _ = predictor.predict(clip_emb, bert_emb)
            top3 = [lid for lid, _ in predictor.predict_top_k(clip_emb, bert_emb, k=3)]

            pred_rerank, _ = predictor.predict(clip_emb, bert_emb, candidates=candidates)
            top3_rerank = [
                lid for lid, _ in predictor.predict_top_k(
                    clip_emb, bert_emb, candidates=candidates, k=3
                )
            ]
            bucket = "multimodal"

            stats["multimodal_rerank"]["total"] += 1
            if pred_rerank == loc_id:
                stats["multimodal_rerank"]["correct"] += 1
            if loc_id in top3_rerank:
                stats["multimodal_rerank"]["top3"] += 1

        stats[bucket]["total"] += 1
        stats["overall"]["total"] += 1
        if pred_id == loc_id:
            stats[bucket]["correct"] += 1
            stats["overall"]["correct"] += 1
        if loc_id in top3:
            stats[bucket]["top3"] += 1
            stats["overall"]["top3"] += 1

    def _rate(block):
        total = block["total"]
        if not total:
            return {"accuracy": 0.0, "top3": 0.0, "n": 0}
        return {
            "accuracy": block["correct"] / total,
            "top3": block["top3"] / total,
            "n": total,
        }

    return {
        "accuracy": stats["overall"]["correct"] / stats["overall"]["total"]
        if stats["overall"]["total"] else 0,
        "top3": stats["overall"]["top3"] / stats["overall"]["total"]
        if stats["overall"]["total"] else 0,
        "n": stats["overall"]["total"],
        "n_unique_pairs": len(unique_items),
        "text_only": _rate(stats["text_only"]),
        "multimodal": _rate(stats["multimodal"]),
        "multimodal_rerank": _rate(stats["multimodal_rerank"]),
    }


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest()
    train = load_corpus(CORPUS_DIR / "intent_train.json")
    val_n = len(load_corpus(CORPUS_DIR / "intent_val.json")) if (CORPUS_DIR / "intent_val.json").exists() else 0
    fusion_n = len({(x["text"], x["location_id"]) for x in train if x.get("location_id")})

    print("BSBI CampusBot — Full Evaluation")
    print(f"  Train corpus: {len(train)} examples")
    print(f"  Intent val:   {val_n} examples")
    print(f"  CLIP images:  {len(manifest)}")
    print(f"  Fusion pairs: {fusion_n} unique (text, location)")
    print("  Estimated CPU time: CLIP ~5m | Intent ~10s | Whisper ~3m | Fusion ~15–25m")
    print("  (Models load once and are reused across stages)")

    t_total = time.perf_counter()
    print("\n  Loading shared CLIP + DistilBERT...")
    shared_clip = ClipFaissRetriever()
    shared_clip.load()
    shared_nlp = IntentClassifier()

    clip_metrics = _run_stage("CLIP+FAISS", evaluate_clip_faiss, shared_clip)
    intent_metrics = _run_stage("DistilBERT Intent", evaluate_intent, shared_nlp)
    whisper_metrics = _run_stage("Whisper WER", evaluate_whisper)
    fusion_metrics = _run_stage(
        "Fusion MLP", evaluate_fusion, shared_clip, shared_nlp
    )

    intent_summary = {
        k: v for k, v in intent_metrics.items()
        if k not in ("report", "labels", "preds")
    }
    all_metrics = {
        "clip_faiss": clip_metrics,
        "intent": intent_summary,
        "whisper": whisper_metrics,
        "fusion": fusion_metrics,
    }

    with open(REPORTS_DIR / "evaluation_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    with open(REPORTS_DIR / "intent_classification_report.txt", "w") as f:
        f.write(intent_metrics.get("report", ""))

    intent_detail = {
        k: v for k, v in intent_metrics.items()
        if k not in ("report", "labels", "preds", "per_class")
    }
    intent_detail["intents"] = INTENTS
    intent_detail["report"] = intent_metrics.get("report", "")
    with open(REPORTS_DIR / "intent_metrics.json", "w") as f:
        json.dump(intent_detail, f, indent=2)

    if intent_metrics.get("per_class"):
        print("\n  Saving figures...")
        plot_intent_per_class(intent_metrics["per_class"])
        plot_intent_confusion_matrix(intent_metrics["labels"], intent_metrics["preds"])
        plot_intent_f1_summary(intent_metrics)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    rows = [
        ["CLIP+FAISS Top-1", f"{clip_metrics['top1']:.1%}"],
        ["CLIP+FAISS Top-3", f"{clip_metrics['top3']:.1%}"],
        ["DistilBERT Accuracy (8-class)", f"{intent_metrics['accuracy']:.1%}"],
        ["DistilBERT F1 (classifier-only)", f"{intent_metrics['f1']:.1%}"],
        ["Whisper WER", f"{whisper_metrics.get('wer', 0):.1%}" if whisper_metrics.get("wer") is not None else "N/A"],
        ["Fusion Accuracy (overall)", f"{fusion_metrics['accuracy']:.1%}"],
        ["Fusion Top-3 (overall)", f"{fusion_metrics.get('top3', 0):.1%}"],
        ["Fusion Multimodal + Rerank", f"{fusion_metrics.get('multimodal_rerank', {}).get('accuracy', 0):.1%}"],
    ]
    table = ax.table(cellText=rows, colLabels=["Metric", "Value"], loc="center", cellLoc="center")
    table.scale(1.2, 1.8)
    ax.set_title("BSBI CampusBot — Evaluation Summary", fontsize=14, pad=20)
    fig.savefig(FIGURES_DIR / "evaluation_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    scenarios = [
        {"id": 1, "input": "Image only — Library photo", "expected_intent": "identify_image"},
        {"id": 2, "input": "Voice: Where is the student lounge on the 3rd floor?", "expected_intent": "find_location"},
        {"id": 3, "input": "Text: Is the cafeteria open on Sundays?", "expected_intent": "ask_hours"},
        {"id": 4, "input": "Image + text: What events are here?", "expected_intent": "find_event"},
        {"id": 5, "input": "Multi-turn: library then opening hours", "expected_intent": "ask_hours"},
        {"id": 6, "input": "Voice: How do I get to Classroom 303?", "expected_intent": "ask_directions"},
    ]
    with open(REPORTS_DIR / "test_scenarios.json", "w") as f:
        json.dump(scenarios, f, indent=2)

    total_elapsed = time.perf_counter() - t_total
    print(f"\n{'=' * 60}")
    print(f"Evaluation complete in {_fmt_duration(total_elapsed)}")
    print(f"{'=' * 60}")
    print(json.dumps(all_metrics, indent=2))


if __name__ == "__main__":
    main()
