"""
detector.py - Loads the trained models and classifies one email.
Used by app.py (both for pasted emails and for emails read from Gmail).
"""

import json

import joblib

import cleaning

MODELS_DIR = "models"


class SpamDetector:
    def __init__(self, models_dir=MODELS_DIR):
        self.vectorizer = joblib.load(f"{models_dir}/vectorizer.joblib")
        self.nb = joblib.load(f"{models_dir}/naive_bayes.joblib")
        self.lr = joblib.load(f"{models_dir}/logistic_regression.joblib")
        with open(f"{models_dir}/vocab.json") as f:
            cleaning.load_dictionary(json.load(f))
        self.features = self.vectorizer.get_feature_names_out()

    def predict(self, text):
        """Clean -> vectorise -> both models -> final verdict."""
        cleaned, steps = cleaning.clean_text(text, return_steps=True)
        x = self.vectorizer.transform([cleaned])

        nb_prob = float(self.nb.predict_proba(x)[0][1])   # P(spam)
        lr_prob = float(self.lr.predict_proba(x)[0][1])   # P(spam)
        spam_prob = (nb_prob + lr_prob) / 2               # average of both

        # Words that pushed the result towards spam (Logistic Regression weights)
        row = x.tocoo()
        contrib = [(self.features[j], v * self.lr.coef_[0][j]) for j, v in zip(row.col, row.data)]
        spam_words = [w for w, c in sorted(contrib, key=lambda p: -p[1]) if c > 0][:8]

        return {
            "is_spam": spam_prob >= 0.5,
            "spam_probability": spam_prob,
            "confidence": spam_prob if spam_prob >= 0.5 else 1 - spam_prob,
            "naive_bayes": nb_prob,
            "logistic_regression": lr_prob,
            "cleaned_text": cleaned,
            "steps": steps,          # list of ("BFS"/"DFS", before, after)
            "spam_words": spam_words,
        }


if __name__ == "__main__":
    d = SpamDetector()
    for t in ["W1N a FR33 iPh0ne!!! clickhere to cl@im your prize",
              "Hi team, the project meeting is moved to Monday at 10am. Please bring your slides."]:
        r = d.predict(t)
        print("SPAM" if r["is_spam"] else "SAFE", f"{r['confidence']:.0%}", "|", r["cleaned_text"])
