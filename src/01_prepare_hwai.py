"""Phase 1: clean HWAI, detect human/AI topic pairs, make a leakage-free split."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

from common import PROC, RAW, SEED, normalise, save_json

parts = []
for f in sorted((RAW / "hwai").glob("*/*.csv")):
    d = pd.read_csv(f, encoding="utf-8", keep_default_na=False)
    d["length_group"] = f.stem.split("-", 1)[1]
    parts.append(d)
df = pd.concat(parts, ignore_index=True).rename(columns={"Text": "raw", "Class": "label"})
info = {"rows_raw": len(df), "raw_class_counts": df.label.value_counts().to_dict()}
df["text"] = df.raw.map(normalise)
df = df[df.text.str.split().str.len() >= 5]
info["removed_too_short"] = info["rows_raw"] - len(df)
n = len(df)
key = df.text.str.lower()
info["texts_with_conflicting_labels"] = int((df.groupby(key).label.nunique() > 1).sum())
df = df[~key.duplicated()].reset_index(drop=True)
info["removed_duplicates"] = n - len(df)
info["rows_clean"] = len(df)
info["clean_class_counts"] = df.label.value_counts().to_dict()

# The release has no title column, so recover topic pairs: mutual nearest neighbours
# (TF-IDF cosine) between the human and the AI articles.
X = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True,
                    dtype=np.float32).fit_transform(df.text)
h, a = np.where(df.label == 0)[0], np.where(df.label == 1)[0]


def nearest(A, B):
    idx, sim = [], []
    for s in range(0, A.shape[0], 1000):
        S = (A[s:s + 1000] @ B.T).toarray()
        idx.append(S.argmax(1)); sim.append(S.max(1))
    return np.concatenate(idx), np.concatenate(sim)


h2a, sim = nearest(X[h], X[a])
a2h, _ = nearest(X[a], X[h])
mutual = (a2h[h2a] == np.arange(len(h))) & (sim >= 0.2)
group = np.arange(len(df))
group[a[h2a[mutual]]] = h[mutual]
df["group"] = group
info["topic_pairs_found"] = int(mutual.sum())
info["median_pair_similarity"] = float(np.median(sim[mutual]))

# 80/10/10 by topic group
df["split"] = "train"
tr, rest = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=group))
va, te = next(GroupShuffleSplit(1, test_size=0.5, random_state=SEED).split(rest, groups=group[rest]))
df.loc[rest[va], "split"], df.loc[rest[te], "split"] = "val", "test"
assert df.groupby("group").split.nunique().max() == 1
info["split"] = {s: {str(k): int(v) for k, v in g.label.value_counts().items()} for s, g in df.groupby("split")}
df["words"] = df.text.str.split().str.len()
df.to_parquet(PROC / "hwai.parquet")
info = {k: ({str(a): int(b) for a, b in v.items()} if "counts" in k else v) for k, v in info.items()}
save_json(info, "data_summary.json")
print(info)
