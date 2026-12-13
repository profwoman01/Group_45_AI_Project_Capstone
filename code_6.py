import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class IntentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=96):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def verify_no_family_leakage(df: pd.DataFrame):
    splits = {s: set(df[df["split"] == s]["family_id"]) for s in ["train", "val", "test"]}
    assert len(splits["train"] & splits["val"]) == 0, "Train/Val family overlap!"
    assert len(splits["train"] & splits["test"]) == 0, "Train/Test family overlap!"
    assert len(splits["val"] & splits["test"]) == 0, "Val/Test family overlap!"


def run_tfidf_baseline(train_df, val_df, test_df, labels, seed):
    best_val_f1 = -1.0
    best_cfg = None

    for analyzer, ngram_range in [("word", (1, 2)), ("char_wb", (3, 5))]:
        for c_val in [0.5, 1.0, 2.0, 5.0]:
            vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, lowercase=True, sublinear_tf=True)
            x_tr = vec.fit_transform(train_df["text"])
            x_va = vec.transform(val_df["text"])
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
            clf.fit(x_tr, train_df["intent"])
            val_f1 = f1_score(val_df["intent"], clf.predict(x_va), average="macro")
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_cfg = (analyzer, ngram_range, c_val)

    analyzer, ngram_range, c_val = best_cfg
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, lowercase=True, sublinear_tf=True)
    x_tr = vec.fit_transform(train_df["text"])
    x_te = vec.transform(test_df["text"])
    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
    clf.fit(x_tr, train_df["intent"])

    test_preds = clf.predict(x_te)
    test_f1 = f1_score(test_df["intent"], test_preds, average="macro")
    return {
        "best_val_f1": best_val_f1,
        "config": {"analyzer": analyzer, "ngram_range": ngram_range, "C": c_val},
        "test_macro_f1": test_f1,
        "preds": test_preds,
        "cm": confusion_matrix(test_df["intent"], test_preds, labels=labels),
        "report": classification_report(test_df["intent"], test_preds, labels=labels, digits=4),
    }


def train_and_eval_encoder(
    train_df,
    val_df,
    test_df,
    labels,
    model_name,
    seed,
    epochs=6,
    lr=3e-5,
    batch_size=16,
    out_dir="artifacts/encoder",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels), id2label=id2label, label2id=label2id
    ).to(device)

    train_ds = IntentDataset(train_df["text"], train_df["intent"].map(label2id), tokenizer)
    val_ds = IntentDataset(val_df["text"], val_df["intent"].map(label2id), tokenizer)
    test_ds = IntentDataset(test_df["text"], test_df["intent"].map(label2id), tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    best_val_f1 = -1.0
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items()}
            loss = model(**inputs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                y = batch.pop("labels").numpy()
                inputs = {k: v.to(device) for k, v in batch.items()}
                logits = model(**inputs).logits.cpu().numpy()
                val_preds.extend(logits.argmax(axis=1))
                val_true.extend(y)

        val_f1 = f1_score(val_true, val_preds, average="macro")
        print(f"Epoch {epoch}/{epochs} - Val Macro-F1: {val_f1:.4f}")
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    with open(os.path.join(out_dir, "label_map.json"), "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)

    best_model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    best_model.eval()
    test_preds, test_true = [], []
    with torch.no_grad():
        for batch in test_loader:
            y = batch.pop("labels").numpy()
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = best_model(**inputs).logits.cpu().numpy()
            test_preds.extend(logits.argmax(axis=1))
            test_true.extend(y)

    pred_labels = [id2label[i] for i in test_preds]
    test_f1 = f1_score(test_df["intent"], pred_labels, average="macro")
    return {
        "best_val_f1": best_val_f1,
        "model_name": model_name,
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "test_macro_f1": test_f1,
        "preds": pred_labels,
        "cm": confusion_matrix(test_df["intent"], pred_labels, labels=labels),
        "report": classification_report(test_df["intent"], pred_labels, labels=labels, digits=4),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="bilingual_intent_dataset.csv")
    parser.add_argument("--model_name", default="distilbert-base-multilingual-cased")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    args, _ = parser.parse_known_args(argv)

    set_seed(args.seed)
    df = pd.read_csv(args.data)
    verify_no_family_leakage(df)

    labels = sorted(df["intent"].unique())
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    base_res = run_tfidf_baseline(train_df, val_df, test_df, labels, args.seed)
    print("\n=== TF-IDF + Logistic Regression ===")
    print(
        "Config:",
        base_res["config"],
        "| Val Macro-F1:",
        round(base_res["best_val_f1"], 4),
        "| Test Macro-F1:",
        round(base_res["test_macro_f1"], 4),
    )
    print(base_res["report"])

    enc_res = train_and_eval_encoder(
        train_df, val_df, test_df, labels, args.model_name, args.seed, args.epochs, args.lr, args.batch_size
    )
    print("\n=== Fine-Tuned Encoder ===")
    print(
        "Model:",
        enc_res["model_name"],
        "| Val Macro-F1:",
        round(enc_res["best_val_f1"], 4),
        "| Test Macro-F1:",
        round(enc_res["test_macro_f1"], 4),
    )
    print(enc_res["report"])
    print("Confusion Matrix (rows=true, cols=pred):\n", pd.DataFrame(enc_res["cm"], index=labels, columns=labels))

    pred_arr = np.array(enc_res["preds"])
    err_mask = test_df["intent"].to_numpy() != pred_arr
    enc_err = test_df[err_mask].copy()
    enc_err["pred_intent"] = pred_arr[err_mask]
    print("\nEncoder Test Misclassifications:\n", enc_err[["request_id", "family_id", "language", "intent", "pred_intent", "text"]])


main()