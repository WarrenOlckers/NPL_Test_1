"""
Trains a lightweight, explainable text classifier that scores a sales-call
transcript snippet for whether consent was obtained.

Why this approach:
- No GPU, no deep learning, no large downloads. TF-IDF + Logistic Regression
  trains in under a second on a normal laptop CPU.
- It's explainable by design: every prediction can be traced back to which
  words pushed the score toward "consent obtained" vs "not obtained", which
  matters a lot in a regulated compliance context where a black-box score
  isn't good enough on its own.

Run: python train.py
Produces: model.joblib
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

DATA_PATH = "train_data.csv"
MODEL_PATH = "model.joblib"


def main():
    df = pd.read_csv(DATA_PATH)
    X_text = df["text"]
    y = df["consent_obtained"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.25, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_vec, y_train)

    preds = clf.predict(X_test_vec)
    print("Held-out evaluation (small dataset, illustrative only):")
    print(classification_report(y_test, preds, target_names=["no_consent", "consent"]))

    joblib.dump({"vectorizer": vectorizer, "model": clf}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
