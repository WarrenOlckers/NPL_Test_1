"""
Loads the trained model and scores new transcript text, showing which
words drove the score. This is the "explainable" part.

Run:
  python score.py "Do you consent to this call being recorded yes that is fine"

Or with no argument, it scores a few built-in examples.
"""

import sys
import joblib
import numpy as np

MODEL_PATH = "model.joblib"


def explain(text, vectorizer, model, top_n=5):
    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0][1]  # probability of "consent_obtained"
    pred = "CONSENT OBTAINED" if prob >= 0.5 else "NO CONSENT DETECTED"

    # Explainability: which words/ngrams in THIS text contributed most
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    row = vec.toarray()[0]
    present_idx = np.nonzero(row)[0]
    contributions = [(feature_names[i], row[i] * coefs[i]) for i in present_idx]
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)

    print(f"\nText: {text}")
    print(f"Score: {prob:.2f}  ->  {pred}")
    if contributions:
        print("Top contributing terms:")
        for term, weight in contributions[:top_n]:
            direction = "+consent" if weight > 0 else "-consent"
            print(f"  {term!r:30s} {direction:10s} weight={weight:+.3f}")
    else:
        print("No recognised terms from training vocabulary were found.")


def main():
    saved = joblib.load(MODEL_PATH)
    vectorizer, model = saved["vectorizer"], saved["model"]

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        explain(text, vectorizer, model)
        return
    
    text = input("Enter transcript text to score: ")
    # if text.strip():
    explain(text, vectorizer, model)
    # else:
    #     examples = [
    #         "Do you consent to this call being recorded yes that is fine",
    #         "Let's move straight into the policy benefits and pricing",
    #         "May I have your permission to proceed yes go ahead",
    #         "I will now capture your banking details for the debit order",
    #     ]
    # for ex in examples:
    #     explain(ex, vectorizer, model)


if __name__ == "__main__":
    main()
