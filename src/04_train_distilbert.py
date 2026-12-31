"""Phase 3: fine-tune DistilBERT. `--speed-test` times 60 steps and exits.
Re-running after an interruption resumes from the last finished epoch."""
import argparse
import math
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import MODELS, PROC, RESULTS, SEED, save_json

ap = argparse.ArgumentParser()
ap.add_argument("--speed-test", action="store_true")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--lr", type=float, default=2e-5)
a = ap.parse_args()

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
NAME = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(dev)

df = pd.read_parquet(PROC / "hwai.parquet")
D = {}
for s in ("train", "val"):
    d = df[df.split == s]
    D[s] = (tok(d.text.tolist(), truncation=True, max_length=a.max_len)["input_ids"], d.label.to_numpy())
trunc = float(np.mean([len(x) == a.max_len for x in D["train"][0]]))


def batches(ids, bs, rng=None):
    """Similar lengths together (less padding); batch order shuffled when training."""
    L = np.array([len(x) for x in ids])
    order = np.argsort(L + (rng.uniform(-20, 20, len(L)) if rng is not None else 0))
    bl = [order[i:i + bs] for i in range(0, len(order), bs)]
    if rng is not None:
        rng.shuffle(bl)
    return bl


def tensors(ids, idx):
    e = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt", pad_to_multiple_of=8)
    return {k: v.to(dev) for k, v in e.items() if k != "token_type_ids"}


def evaluate():
    model.eval(); ids, y = D["val"]
    pred, loss = np.zeros(len(y), int), 0.0
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        for idx in batches(ids, 64):
            o = model(**tensors(ids, idx), labels=torch.tensor(y[idx]).to(dev))
            pred[idx] = o.logits.argmax(-1).cpu().numpy(); loss += o.loss.item() * len(idx)
    return dict(val_loss=loss / len(y), val_acc=accuracy_score(y, pred), val_f1=f1_score(y, pred))


ids, y = D["train"]
spe = math.ceil(len(ids) / a.batch); total = spe * a.epochs
nd = ("bias", "LayerNorm.weight", "layer_norm.weight")
opt = torch.optim.AdamW([
    {"params": [p for n, p in model.named_parameters() if not n.endswith(nd)], "weight_decay": 0.01},
    {"params": [p for n, p in model.named_parameters() if n.endswith(nd)], "weight_decay": 0.0}], lr=a.lr)
sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
hist, steps, start, best = [], [], 0, -1.0
ck, out = MODELS / "distilbert_checkpoint.pt", MODELS / "distilbert"
if ck.exists() and not a.speed_test:
    c = torch.load(ck, map_location=dev, weights_only=False)
    model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"])
    scaler.load_state_dict(c["scaler"]); hist, steps, start, best = c["hist"], c["steps"], c["epoch"], c["best"]
    print("resumed after epoch", start)

print(f"device={dev} train={len(ids)} steps/epoch={spe} truncated={trunc:.1%}", flush=True)
for ep in range(start, a.epochs):
    model.train(); t0 = time.time(); run = 0.0
    for i, idx in enumerate(batches(ids, a.batch, np.random.default_rng(SEED + ep)), 1):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            loss = model(**tensors(ids, idx), labels=torch.tensor(y[idx]).to(dev)).loss
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True)
        run += loss.item()
        if a.speed_test and i == 10:
            t0 = time.time()
        if a.speed_test and i == 60:
            r = 50 / (time.time() - t0)
            print(f"{r:.2f} steps/s -> {total / r / 60:.1f} min for {a.epochs} epochs; "
                  f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB"); raise SystemExit
        if i % 50 == 0:
            steps.append(dict(step=ep * spe + i, loss=run / 50)); run = 0.0
        if i % 200 == 0:
            print(f"epoch {ep + 1} step {i}/{spe} loss {steps[-1]['loss']:.4f} {i / (time.time() - t0):.2f} it/s", flush=True)
    m = dict(epoch=ep + 1, train_seconds=time.time() - t0,
             train_loss=float(np.mean([s["loss"] for s in steps if s["step"] > ep * spe])), **evaluate())
    hist.append(m); print(m, flush=True)
    if m["val_f1"] > best:
        best = m["val_f1"]; model.save_pretrained(out); tok.save_pretrained(out)
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(),
                    hist=hist, steps=steps, epoch=ep + 1, best=best), ck)

pd.DataFrame(steps).to_csv(RESULTS / "distilbert_loss.csv", index=False)
save_json(dict(config=vars(a), history=hist, truncated_share=trunc, best_epoch=max(hist, key=lambda h: h["val_f1"])["epoch"],
               train_seconds=sum(h["train_seconds"] for h in hist), peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9,
               parameters=sum(p.numel() for p in model.parameters()),
               size_mb=sum(f.stat().st_size for f in out.iterdir()) / 1e6,
               gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"), "distilbert_training.json")
