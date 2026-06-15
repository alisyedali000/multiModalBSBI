#!/usr/bin/env python3
"""Fine-tune DistilBERT intent classifier with out_of_scope and bot_identity classes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.config import CORPUS_DIR, DISTILBERT_MODEL_NAME, FIGURES_DIR, INTENT_MODEL_DIR, INTENTS
from src.nlp.preprocess import load_corpus


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weights = self.class_weights.to(outputs.logits.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "f1_macro": f1, "precision_macro": precision, "recall_macro": recall}


def main():
    corpus_path = CORPUS_DIR / "intent_train.json"
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"{corpus_path} not found. Run: python scripts/build_intent_corpus.py"
        )

    train_data = load_corpus(corpus_path)
    val_path = CORPUS_DIR / "intent_val.json"
    if not val_path.exists():
        raise FileNotFoundError(
            f"{val_path} not found. Keep hand-written validation examples for honest eval."
        )
    val_data = load_corpus(val_path)

    intent2id = {label: i for i, label in enumerate(INTENTS)}
    id2intent = {i: label for label, i in intent2id.items()}

    train_labels = [intent2id[x["intent"]] for x in train_data]
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(INTENTS)),
        y=train_labels,
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float)

    tokenizer = DistilBertTokenizer.from_pretrained(DISTILBERT_MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(
        DISTILBERT_MODEL_NAME,
        num_labels=len(INTENTS),
        id2label=id2intent,
        label2id=intent2id,
    )

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

    train_ds = Dataset.from_list([
        {"text": x["text"], "labels": intent2id[x["intent"]]} for x in train_data
    ])
    val_ds = Dataset.from_list([
        {"text": x["text"], "labels": intent2id[x["intent"]]} for x in val_data
    ])
    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)

    INTENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = INTENT_MODEL_DIR / "checkpoints"

    args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=10,
        use_mps_device=False,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()
    trainer.save_model(str(INTENT_MODEL_DIR))
    tokenizer.save_pretrained(str(INTENT_MODEL_DIR))

    import matplotlib.pyplot as plt

    log_history = trainer.state.log_history
    train_loss = [x["loss"] for x in log_history if "loss" in x]
    eval_loss = [x["eval_loss"] for x in log_history if "eval_loss" in x]
    if train_loss:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(train_loss, label="train loss")
        if eval_loss:
            ax.plot(eval_loss, label="eval loss")
        ax.set_title("DistilBERT Intent Training Loss")
        ax.legend()
        fig.savefig(FIGURES_DIR / "intent_training_loss.png", dpi=150)
        plt.close()

    metrics = trainer.evaluate()
    print("Intent model metrics:", metrics)

    model.cpu()
    clf_preds, clf_labels = [], []
    for item in val_data:
        inputs = tokenizer(
            item["text"], return_tensors="pt", truncation=True, padding=True, max_length=128
        )
        with torch.no_grad():
            logits = model(**inputs).logits
        pred_id = int(logits.argmax(dim=-1).item())
        clf_preds.append(id2intent[pred_id])
        clf_labels.append(item["intent"])
    report = classification_report(clf_labels, clf_preds, zero_division=0)
    print(report)

    out = {
        **{k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
        "report": report,
        "n_train": len(train_data),
        "n_val": len(val_data),
        "intents": INTENTS,
    }
    with open(FIGURES_DIR.parent / "intent_metrics.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
