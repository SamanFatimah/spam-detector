"""
train.py - Train the spam classifiers (run ONCE before starting the app)

    python train.py                       # uses data/emails.csv
    python train.py data/my_dataset.csv   # any other CSV

Steps:
 1. Load dataset           4. Split 80% train / 20% test
 2. Clean text (BFS + DFS) 5. Train Naive Bayes + Logistic Regression
 3. TF-IDF vectorise       6. Evaluate and save everything to models/
"""

import json
import os
import re
import sys
from collections import Counter

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

import cleaning

MODELS_DIR = "models"
TEXT_COLUMNS = ["text", "message", "email", "body", "v2", "content"]
LABEL_COLUMNS = ["spam", "label", "v1", "category", "class", "target"]


def load_dataset(path):
    """Loads most Kaggle spam datasets and returns (texts, labels 0/1)."""
    df = pd.read_csv(path, encoding="latin-1")
    lower = {c.lower().strip(): c for c in df.columns}
    text_col = next((lower[c] for c in TEXT_COLUMNS if c in lower), None)
    label_col = next((lower[c] for c in LABEL_COLUMNS if c in lower), None)
    if text_col is None or label_col is None:
        sys.exit(f"Could not find text/label columns in {path}. Columns: {list(df.columns)}")

    df = df[[text_col, label_col]].dropna()
    labels = df[label_col]
    if labels.dtype == object:  # "spam"/"ham" strings
        labels = labels.astype(str).str.lower().str.strip().map(lambda v: 1 if v == "spam" else 0)
    return df[text_col].astype(str).tolist(), labels.astype(int).tolist()


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    m = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, pred, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    print(f"\n{name}")
    for k in ["accuracy", "precision", "recall", "f1"]:
        print(f"  {k:9}: {m[k]:.2%}")
    print(f"  confusion matrix [[TN FP] [FN TP]]: {m['confusion_matrix']}")
    return m


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/emails.csv"
    if not os.path.exists(path):
        print(f"{path} not found -> using the small sample dataset instead.")
        path = "data/sample_emails.csv"

    # 1. Load
    texts, labels = load_dataset(path)
    print(f"Loaded {len(texts)} emails from {path} ({sum(labels)} spam, {len(labels) - sum(labels)} ham)")

    # Build dictionary for BFS/DFS from words that appear often in the dataset
    counts = Counter(w for t in texts for w in re.findall(r"[a-z]+", t.lower()))
    vocab = sorted(w for w, c in counts.items() if c >= 3 and 2 <= len(w) <= 15)
    cleaning.load_dictionary(vocab)
    # Joined-up words like "clickhere" must NOT be in the dictionary,
    # otherwise DFS would never split them. Remove any word that splits
    # into 2+ real words of 3+ letters each.
    joined = set()
    for w in vocab:
        if w in cleaning.BASE_WORDS or len(w) < 6:
            continue
        cleaning.DICTIONARY.discard(w)
        parts = cleaning.dfs_split(w)
        if parts and len(parts) > 1 and all(len(p) >= 3 for p in parts):
            joined.add(w)
        else:
            cleaning.DICTIONARY.add(w)
    vocab = [w for w in vocab if w not in joined]
    cleaning._cache.clear()
    print(f"Removed {len(joined)} joined-up words from dictionary, e.g. {sorted(joined)[:5]}")
    print(f"Dictionary size: {len(cleaning.DICTIONARY)} words")

    # 2. Clean (BFS + DFS)
    print("Cleaning text with BFS + DFS ...")
    cleaned = [cleaning.clean_text(t) for t in texts]

    # 3. TF-IDF
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vectorizer.fit_transform(cleaned)

    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels)

    # 5. Train
    nb = MultinomialNB().fit(X_train, y_train)
    lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)

    # 6. Evaluate + save
    metrics = {
        "dataset": os.path.basename(path),
        "total_emails": len(texts),
        "spam_emails": int(sum(labels)),
        "test_size": len(y_test),
        "Naive Bayes": evaluate("Naive Bayes (classification)", nb, X_test, y_test),
        "Logistic Regression": evaluate("Logistic Regression (regression)", lr, X_test, y_test),
    }

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(vectorizer, f"{MODELS_DIR}/vectorizer.joblib")
    joblib.dump(nb, f"{MODELS_DIR}/naive_bayes.joblib")
    joblib.dump(lr, f"{MODELS_DIR}/logistic_regression.joblib")
    with open(f"{MODELS_DIR}/vocab.json", "w") as f:
        json.dump(vocab, f)
    with open(f"{MODELS_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved models to {MODELS_DIR}/  ->  now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
