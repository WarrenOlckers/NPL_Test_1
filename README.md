Consent Detector

A small, local, CPU-only demo that scores a sales-call transcript snippet
for whether consent was obtained, and explains "why" it scored the way it
did. Built as a talking point for an interview about explainable AI in a
regulated compliance context, not as a production system.

## Why this approach instead of an "LLM"

Training or running a real LLM locally needs serious GPU/RAM. This uses
classical NLP instead: TF-IDF (turns text into weighted word/phrase counts)
feeding a Logistic Regression classifier. It:

- Trains in under a second on any laptop CPU, Potatoes included (mine)
- Needs no internet access or model downloads at run time
- Is fully explainable: every prediction can be traced back to exactly
  which words or phrases pushed the score up or down, and by how much

That last point is very important because a black-box "pass/fail" isn't good 
enough when the score has to justify itself in an audit trail (like at Pakati).

## Requirements
I used python 3.14 and the newest version of pip (26.2.1)

```
pip install pandas scikit-learn joblib
```

(All lightweight, libraries. Run on the CPU quickly.)

## How to run

```
python train.py (optional or when training and improving the model)
```

Trains the model on `train_data.csv` (labelled example transcript
snippets) and saves it to `model.joblib`. For simplicity's sake I have 
also uploaded the model I created so only "python score.py" will work as well.
```
python score.py
```

When you enter a string the model detects consent
```
For example: "Do you consent to this call being recorded yes that is fine"
```


## What this is a proof of concept for

This mirrors, at a very small scale, what an explainable, non-black box, 
compliance-scoring pipeline for recorded sales calls needs to do: take a 
transcript, score it against a specific criterion (here: consent obtained), 
and produce a human-readable justification for that score rather than a "random" number.
