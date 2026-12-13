import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

SEED = 42
np.random.seed(SEED)

df = pd.read_csv("bilingual_intent_dataset.csv")
labels = sorted(df["intent"].unique())
label2id = {lbl: i for i, lbl in enumerate(labels)}
id2label = {i: lbl for i, lbl in enumerate(labels)}

train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df   = df[df["split"] == "val"].reset_index(drop=True)
test_df  = df[df["split"] == "test"].reset_index(drop=True)

# Tune TF-IDF + Logistic Regression on validation set
best_val_f1 = -1.0
best_cfg = None

for analyzer in ["word", "char_wb"]:
    ngram_ranges = [(1, 2)] if analyzer == "word" else [(3, 5)]
    for C in [0.5, 1.0, 2.0, 5.0, 10.0]:
        vec = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_ranges[0],
            lowercase=True,
            sublinear_tf=True
        )
        X_tr = vec.fit_transform(train_df["text"])
        X_va = vec.transform(val_df["text"])

        clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED)
        clf.fit(X_tr, train_df["intent"])
        va_preds = clf.predict(X_va)
        va_f1 = f1_score(val_df["intent"], va_preds, average="macro")

        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_cfg = (analyzer, ngram_ranges[0], C, vec, clf)

analyzer, ngram_range, best_C, best_vec, best_clf = best_cfg
print(f"Best Val Config -> analyzer={analyzer}, ngram_range={ngram_range}, C={best_C}, val_macro_F1={best_val_f1:.4f}")

# Refit on train with best config and evaluate on untouched test set
X_tr = best_vec.fit_transform(train_df["text"])
X_te = best_vec.transform(test_df["text"])
best_clf.fit(X_tr, train_df["intent"])

test_preds = best_clf.predict(X_te)
test_macro_f1 = f1_score(test_df["intent"], test_preds, average="macro")
print(f"\nHeld-out Test Macro-F1: {test_macro_f1:.4f}\n")
print("Classification Report (Test Set):")
print(classification_report(test_df["intent"], test_preds, labels=labels, digits=4))

cm = confusion_matrix(test_df["intent"], test_preds, labels=labels)
print("Confusion Matrix (rows=true, cols=pred):")
print(pd.DataFrame(cm, index=labels, columns=labels))

# Print any misclassified test examples
misclassified = test_df[test_df["intent"] != test_preds].copy()
misclassified["pred_intent"] = test_preds[test_df["intent"] != test_preds]
print(f"\nMisclassified count on test set: {len(misclassified)} / {len(test_df)}")
if len(misclassified) > 0:
    print(misclassified[["request_id", "family_id", "language", "intent", "pred_intent", "text"]])

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title(f"TF-IDF + LogReg Test Confusion Matrix (Macro-F1 = {test_macro_f1:.3f})")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("tfidf_logreg_confusion_matrix.png", dpi=150)
plt.show()