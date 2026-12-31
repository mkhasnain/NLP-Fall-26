"""Shared paths, text normalisation and metrics."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
RESULTS, FIGURES, MODELS = ROOT / "results", ROOT / "figures", ROOT / "models"
for _p in (PROC, RESULTS, FIGURES, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
LABELS = {0: "Human", 1: "AI"}

_PUNCT = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-",
    "\u2026": "...",
})


def normalise(text: str) -> str:
    """Put every corpus into the same surface format.

    HWAI had its line breaks deleted ("...power.Under...") and contains no
    parentheses, while HC3 and RAID keep both. Without this step a detector could
    separate corpora (or classes) by formatting instead of by writing style.
    """
    t = str(text).translate(_PUNCT)
    t = re.sub(r"[\u200a\u200b\u200e\u200f\ufeff]", " ", t)
    t = re.sub(r"\([^()]*\)", " ", t)                       # parentheticals
    t = re.sub(r"[*#_`|]+", " ", t)                         # markdown marks
    t = re.sub(r"(?<=[a-z0-9\"'][.!?])(?=[A-Z])", " ", t)   # restore lost breaks
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"\s+([,.;:!?])", r"\1", t).strip()


def metrics(y, pred, score=None) -> dict:
    """Positive class = AI-generated (1)."""
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = dict(n=int(len(y)), accuracy=accuracy_score(y, pred),
               precision=precision_score(y, pred, zero_division=0),
               recall=recall_score(y, pred, zero_division=0),
               f1=f1_score(y, pred, zero_division=0),
               macro_f1=f1_score(y, pred, average="macro", zero_division=0),
               fpr=fp / max(fp + tn, 1),
               tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    if score is not None and len(set(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, score)
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


def save_json(obj, name):
    (RESULTS / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))
