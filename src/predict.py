"""Shared inference, plus a demo:
    python src/predict.py "some text"      or      python src/predict.py --file essay.txt
"""
import argparse
from pathlib import Path

import joblib
import numpy as np

from common import MODELS, normalise

NAMES = {"logreg": "TF-IDF + LogReg", "svm": "TF-IDF + SVM", "distilbert": "DistilBERT"}


def ai_scores(model, texts, bs=32, max_len=512):
    """Higher = more AI-like. LogReg/DistilBERT: probability (cut 0.5). SVM: margin (cut 0)."""
    if model == "logreg":
        return joblib.load(MODELS / "logreg.joblib").predict_proba(texts)[:, 1]
    if model == "svm":
        return joblib.load(MODELS / "svm.joblib").decision_function(texts)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODELS / "distilbert")
    net = AutoModelForSequenceClassification.from_pretrained(MODELS / "distilbert").to(dev).eval()
    order = np.argsort([len(t) for t in texts]); out = np.zeros(len(texts))
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            e = tok([texts[j] for j in idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            e.pop("token_type_ids", None)
            out[idx] = net(**e).logits.float().softmax(-1)[:, 1].cpu().numpy()
    return out


def threshold(model):
    return 0.0 if model == "svm" else 0.5


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?"); ap.add_argument("--file")
    a = ap.parse_args()
    raw = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    if not raw:
        ap.error("give some text or --file")
    t = normalise(raw)
    if len(t.split()) < 50:
        print("Warning: under 50 words, so the prediction is less reliable.")
    for m, n in NAMES.items():
        s = float(ai_scores(m, [t])[0])
        kind = "margin" if m == "svm" else "P(AI)"
        print(f"{n:18s} {'AI' if s >= threshold(m) else 'Human':6s} {kind} = {s:.3f}")
    print("Not proof of authorship: these detectors are unreliable outside Wikipedia-style text.")
