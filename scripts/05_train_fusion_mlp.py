#!/usr/bin/env python3
"""Train fusion MLP on multimodal embedding pairs."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.config import CORPUS_DIR, FIGURES_DIR
from src.fusion.fusion_mlp import FusionMLP, FusionPredictor, _l2_normalize
from src.knowledge.retriever import KnowledgeBase
from src.nlp.intent_classifier import IntentClassifier
from src.nlp.preprocess import load_corpus
from src.vision.clip_faiss import ClipFaissRetriever
from src.vision.preprocess import build_manifest, load_image_for_clip


def _append_sample(X_list, y_list, clip_emb, bert_emb, label_idx):
    clip = np.zeros(512, dtype=np.float32)
    bert = np.zeros(768, dtype=np.float32)
    has_clip, has_bert = 0.0, 0.0
    if clip_emb is not None:
        clip = np.asarray(_l2_normalize(clip_emb), dtype=np.float32).flatten()[:512]
        has_clip = 1.0
    if bert_emb is not None:
        bert = np.asarray(_l2_normalize(bert_emb), dtype=np.float32).flatten()[:768]
        has_bert = 1.0
    modality = np.array([has_clip, has_bert], dtype=np.float32)
    X_list.append(np.concatenate([clip, bert, modality]))
    y_list.append(label_idx)


def build_training_data(kb, clip_model, nlp, manifest, corpus, id2idx):
    X_list, y_list = [], []

    for _, row in manifest.iterrows():
        loc = kb.by_folder.get(row["dataset_folder"])
        if not loc:
            continue
        img = load_image_for_clip(row["image_path"])
        clip_emb = clip_model.encode_image(img).squeeze()
        _append_sample(X_list, y_list, clip_emb, None, id2idx[loc["id"]])

    for item in corpus:
        loc_id = item.get("location_id")
        if not loc_id or loc_id not in id2idx:
            continue
        bert_emb = nlp.get_embedding(item["text"]).numpy()
        _append_sample(X_list, y_list, None, bert_emb, id2idx[loc_id])

    for item in corpus:
        loc_id = item.get("location_id")
        if not loc_id or loc_id not in id2idx:
            continue
        loc = kb.get_by_id(loc_id)
        if not loc:
            continue
        folder_rows = manifest[manifest["dataset_folder"] == loc["dataset_folder"]]
        if folder_rows.empty:
            continue
        bert_emb = nlp.get_embedding(item["text"]).numpy()
        for _, row in folder_rows.iterrows():
            img = load_image_for_clip(row["image_path"])
            clip_emb = clip_model.encode_image(img).squeeze()
            _append_sample(X_list, y_list, clip_emb, bert_emb, id2idx[loc_id])

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)


def main():
    kb = KnowledgeBase()
    location_ids = [loc["id"] for loc in kb.locations]
    id2idx = {lid: i for i, lid in enumerate(location_ids)}

    clip_model = ClipFaissRetriever()
    clip_model.load()
    nlp = IntentClassifier()
    manifest = build_manifest()
    corpus = load_corpus(CORPUS_DIR / "intent_train.json")

    X, y = build_training_data(kb, clip_model, nlp, manifest, corpus, id2idx)
    print(f"Training samples: {len(y)} ({len(manifest)} image-only + text + multimodal pairs)")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FusionMLP(X.shape[1], len(location_ids)).to(device)

    class_weights = compute_class_weight(
        "balanced", classes=np.unique(y_train), y=y_train
    )
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    train_losses, val_accs = [], []
    best_val_acc = 0.0
    best_state = None
    patience, no_improve = 7, 0

    for epoch in range(50):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_losses.append(epoch_loss / len(train_loader))

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.tensor(X_val).to(device))
            val_preds = val_logits.argmax(dim=-1).cpu().numpy()
            val_acc = float((val_preds == y_val).mean())
            val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0:
            print(f"Epoch {epoch}: loss={train_losses[-1]:.4f}, val_acc={val_acc:.4f}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    predictor = FusionPredictor(location_ids, device=device, load_weights=False)
    predictor.model = model
    predictor.save()

    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(train_losses, label="train loss", color="#1a3a6b")
    ax1.set_ylabel("Loss")
    ax2 = ax1.twinx()
    ax2.plot(val_accs, label="val acc", color="#c9a227")
    ax2.set_ylabel("Accuracy")
    ax1.set_title("Fusion MLP Training")
    fig.savefig(FIGURES_DIR / "fusion_training.png", dpi=150)
    plt.close()

    print(f"Fusion MLP saved. Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
