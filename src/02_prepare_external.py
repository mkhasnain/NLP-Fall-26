"""Cross-domain sets. Used ONLY for testing, never for training or tuning.

HC3  : human vs ChatGPT answers in 5 domains (Guo et al., 2023)
RAID : human vs 11 generators in 8 domains, non-adversarial part (Dugan et al., 2024)
Both are sampled 50/50 human/AI within every domain.
"""
import json
import re

import pandas as pd

from common import PROC, RAW, SEED, normalise, save_json

MIN_WORDS = 20


def detokenise(t):
    """HC3 human answers are space-tokenised ("do n't", "it 's"); undo that giveaway."""
    t = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t)
    t = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', t)
    t = re.sub(r"\s+-\s+(?=[a-z])", "-", t)
    return t


rows = []
with open(RAW / "hc3/all.jsonl", encoding="utf-8") as fh:
    for i, line in enumerate(fh):
        r = json.loads(line)
        for lab, field in ((0, "human_answers"), (1, "chatgpt_answers")):
            if r[field]:
                rows.append((i, r["source"], lab, "human" if lab == 0 else "chatgpt", r[field][0]))
hc3 = pd.DataFrame(rows, columns=["doc", "domain", "label", "generator", "raw"])
hc3["text"] = hc3.raw.map(detokenise).map(normalise)
hc3 = hc3[hc3.text.str.split().str.len() >= MIN_WORDS].drop_duplicates("text")
out = []
for _, g in hc3.groupby("domain"):
    k = min(400, g.label.value_counts().min())
    out += [x.sample(k, random_state=SEED) for _, x in g.groupby("label")]
hc3 = pd.concat(out).assign(dataset="HC3")

raid = pd.read_csv(RAW / "raid/train_none.csv",
                   usecols=["source_id", "model", "attack", "domain", "generation"])
assert set(raid.attack) == {"none"}
raid = raid.rename(columns={"source_id": "doc", "model": "generator", "generation": "raw"}).dropna(subset=["raw"])
raid["label"] = (raid.generator != "human").astype(int)
# oversample, then normalise, to avoid processing the entire 800 MB file
raid = pd.concat([g.sample(min(len(g), 1000 if m == "human" else 150), random_state=SEED)
                  for (_, m), g in raid.groupby(["domain", "generator"])])
raid["text"] = raid.raw.map(normalise)
raid = raid[raid.text.str.split().str.len() >= MIN_WORDS].drop_duplicates("text")
out = []
for _, g in raid.groupby("domain"):
    ai = pd.concat([x.sample(min(40, len(x)), random_state=SEED) for _, x in g[g.label == 1].groupby("generator")])
    out += [ai, g[g.label == 0].sample(len(ai), random_state=SEED)]
raid = pd.concat(out).assign(dataset="RAID")

ext = pd.concat([hc3, raid], ignore_index=True)
ext["doc"] = ext.doc.astype(str)
ext["words"] = ext.text.str.split().str.len()
ext.to_parquet(PROC / "external.parquet")
s = ext.groupby(["dataset", "domain", "label"]).size().unstack().reset_index()
s.columns = ["dataset", "domain", "human", "ai"]
save_json(s.to_dict("records"), "external_summary.json")
print(s.to_string()); print(ext[ext.dataset == "RAID"].generator.value_counts())
