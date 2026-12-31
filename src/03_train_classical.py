"""Phase 2: TF-IDF + Logistic Regression / linear SVM, tuned with 3-fold grouped CV."""
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from common import MODELS, PROC, RESULTS, SEED, save_json

NGRAMS = [(1, 1), (1, 2)]
CS = {"logreg": [0.1, 1, 10, 100, 1000], "svm": [0.01, 0.1, 1, 10, 100]}


def vec(ng):
    return TfidfVectorizer(ngram_range=ng, min_df=3, max_features=200_000,
                           sublinear_tf=True, dtype=np.float32)


def clf(name, C):
    return (LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=SEED) if name == "logreg"
            else LinearSVC(C=C, random_state=SEED, max_iter=5000))


def run_fold(fold, tr, va, ng, text, y):
    v = vec(ng)                       # fitted inside the fold: no vocabulary leakage
    A, B = v.fit_transform(text[tr]), v.transform(text[va])
    return [dict(model=m, ngram=str(ng), C=C, fold=fold,
                 f1=f1_score(y[va], clf(m, C).fit(A, y[tr]).predict(B))) for m in CS for C in CS[m]]


if __name__ == "__main__":
    df = pd.read_parquet(PROC / "hwai.parquet")
    tr = df[df.split == "train"]
    text, y, g = tr.text.to_numpy(dtype=object), tr.label.to_numpy(), tr.group.to_numpy()
    t0 = time.time()
    folds = list(GroupKFold(3).split(text, y, g))
    res = Parallel(n_jobs=4)(delayed(run_fold)(i, a, b, ng, text, y)
                             for ng in NGRAMS[::-1] for i, (a, b) in enumerate(folds))
    cv = pd.DataFrame([r for x in res for r in x])
    cv.to_csv(RESULTS / "cv_folds.csv", index=False)
    cv = cv.groupby(["model", "ngram", "C"]).f1.agg(["mean", "std"]).reset_index()
    cv.to_csv(RESULTS / "cv_results.csv", index=False)
    print(cv.to_string())
    info = {"cv_seconds": time.time() - t0}
    for m in CS:
        b = cv[cv.model == m].sort_values("mean").iloc[-1]
        ng = eval(b.ngram)
        t = time.time()
        p = make_pipeline(vec(ng), clf(m, b.C)).fit(text, y)
        info[m] = dict(ngram=b.ngram, C=float(b.C), cv_f1=float(b["mean"]), cv_std=float(b["std"]),
                       fit_seconds=time.time() - t, n_features=len(p[0].vocabulary_))
        joblib.dump(p, MODELS / f"{m}.joblib", compress=3)
        info[m]["size_mb"] = (MODELS / f"{m}.joblib").stat().st_size / 1e6
    save_json(info, "classical_training.json")
    print(info)
