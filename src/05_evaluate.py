"""Phase 4: in-domain test, robustness checks, cross-domain test, error analysis."""
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

from common import PROC, RESULTS, SEED, load_json, metrics, save_json
from predict import NAMES, ai_scores, threshold

hw = pd.read_parquet(PROC / "hwai.parquet")
tr, te = hw[hw.split == "train"], hw[hw.split == "test"].reset_index(drop=True)
ext = pd.read_parquet(PROC / "external.parquet")
y = te.label.to_numpy()
R = {"test": {}, "by_length": [], "truncated": [], "external": [], "external_overall": [], "generator": [], "mcnemar": []}
cut = {k: te.text.str.split().str[:k].str.join(" ") for k in (25, 50, 100)}

for m, name in NAMES.items():
    t0 = time.time(); s = ai_scores(m, te.text.tolist()); sec = time.time() - t0
    p = (s >= threshold(m)).astype(int)
    te[f"score_{m}"], te[f"pred_{m}"] = s, p
    r = metrics(y, p, s)
    rng = np.random.default_rng(SEED); ok = p == y
    r["acc_ci95"] = np.percentile([ok[rng.integers(0, len(y), len(y))].mean() for _ in range(1000)], [2.5, 97.5]).tolist()
    r["ms_per_text_incl_load"] = 1000 * sec / len(y)
    R["test"][m] = r
    for lg, i in te.groupby("length_group").groups.items():
        R["by_length"].append(dict(model=m, group=lg, **metrics(y[i], p[i])))
    for k, txt in cut.items():
        sk = ai_scores(m, txt.tolist())
        R["truncated"].append(dict(model=m, words=k, **metrics(y, (sk >= threshold(m)).astype(int), sk)))
    se = ai_scores(m, ext.text.tolist())
    ext[f"score_{m}"], ext[f"pred_{m}"] = se, (se >= threshold(m)).astype(int)
    for ds, g in ext.groupby("dataset"):
        R["external_overall"].append(dict(model=m, dataset=ds, **metrics(g.label, g[f"pred_{m}"], g[f"score_{m}"])))
        for dom, d in g.groupby("domain"):
            R["external"].append(dict(model=m, dataset=ds, domain=dom, **metrics(d.label, d[f"pred_{m}"], d[f"score_{m}"])))
    for gen, g in ext[(ext.dataset == "RAID") & (ext.label == 1)].groupby("generator"):
        R["generator"].append(dict(model=m, generator=gen, n=len(g), recall=float(g[f"pred_{m}"].mean())))
    print(name, {k: v for k, v in r.items()}, flush=True)

# Is length alone enough? (shortcut check)
lr = LogisticRegression().fit(np.log(tr[["words"]].to_numpy()), tr.label)
R["length_only"] = metrics(y, lr.predict(np.log(te[["words"]].to_numpy())))

ks = list(NAMES)
for i, a in enumerate(ks):
    for b in ks[i + 1:]:
        A, B = te[f"pred_{a}"].to_numpy() == y, te[f"pred_{b}"].to_numpy() == y
        x, z = int((A & ~B).sum()), int((~A & B).sum())
        R["mcnemar"].append(dict(a=a, b=b, only_a_right=x, only_b_right=z,
                                 p=float(binomtest(x, x + z).pvalue) if x + z else 1.0))

# strongest words for each class (Logistic Regression)
import joblib
from common import MODELS
pipe = joblib.load(MODELS / "logreg.joblib")
w, v = pipe[-1].coef_[0], pipe[0].get_feature_names_out(); o = np.argsort(w)
R["top_features"] = {"human": [[v[i], float(w[i])] for i in o[:20]], "ai": [[v[i], float(w[i])] for i in o[::-1][:20]]}

wrong = np.column_stack([te[f"pred_{m}"] != y for m in NAMES])
te["n_wrong"] = wrong.sum(1)
R["errors"] = dict(all_models_wrong=int((te.n_wrong == 3).sum()), any_wrong=int((te.n_wrong > 0).sum()),
                   median_words_correct=float(te[te.n_wrong == 0].words.median()),
                   median_words_any_wrong=float(te[te.n_wrong > 0].words.median()))
te[te.n_wrong > 0].drop(columns=["raw", "group", "split"]).sort_values("n_wrong", ascending=False).to_csv(
    RESULTS / "misclassified_test.csv", index=False, encoding="utf-8-sig")
te.drop(columns=["raw"]).to_parquet(RESULTS / "predictions_test.parquet")
ext.drop(columns=["raw"]).to_parquet(RESULTS / "predictions_external.parquet")
save_json(R, "evaluation.json")
for k in ("external_overall", "external", "generator", "truncated", "by_length"):
    d = pd.DataFrame(R[k]); d.to_csv(RESULTS / f"{k}.csv", index=False)
    print(k); print(d[[c for c in ("model", "dataset", "domain", "generator", "words", "group", "n", "accuracy", "precision", "recall", "f1", "fpr", "roc_auc") if c in d]].round(3).to_string())
print(R["length_only"], R["mcnemar"], R["errors"], R["top_features"], sep="\n")
