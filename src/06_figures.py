"""All report figures, drawn only from saved result files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import FIGURES, PROC, RESULTS, load_json

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
CLS = {0: BLUE, 1: ORANGE}
MOD = {"logreg": BLUE, "svm": ORANGE, "distilbert": AQUA}
MRK = {"logreg": "o", "svm": "s", "distilbert": "D"}
NAME = {"logreg": "TF-IDF + LogReg", "svm": "TF-IDF + SVM", "distilbert": "DistilBERT"}
SEQ = LinearSegmentedColormap.from_list("b", ["#f3f8fe", "#8fbef2", "#257de0", "#0d3f7a"])
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 200})


def save(fig, n):
    fig.tight_layout(); fig.savefig(FIGURES / f"{n}.png", bbox_inches="tight"); plt.close(fig)


E = load_json("evaluation.json"); T = load_json("distilbert_training.json")
hw = pd.read_parquet(PROC / "hwai.parquet", columns=["label", "words", "text"])

fig, ax = plt.subplots(figsize=(6.5, 3))
for c, n in ((0, "Human"), (1, "AI")):
    ax.hist(hw[hw.label == c].words, bins=np.arange(0, 620, 20), histtype="step", lw=2, color=CLS[c], label=n)
ax.set(xlabel="Words per article (axis cut at 600)", ylabel="Articles", title="Article length by class"); ax.legend(); ax.grid(axis="x", visible=False)
save(fig, "fig1_length")

cv = pd.read_csv(RESULTS / "cv_results.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
for ax, m in zip(axs, ("logreg", "svm")):
    for (ng, g), col, mk in zip(cv[cv.model == m].groupby("ngram"), (BLUE, ORANGE), "os"):
        ax.plot(g.C, g["mean"], marker=mk, lw=2, color=col, label="unigrams" if ng == "(1, 1)" else "uni + bigrams")
    ax.set_xscale("log"); ax.set(title=NAME[m], xlabel="C (log scale)")
axs[0].set_ylabel("Mean CV F1"); axs[0].legend()
save(fig, "fig2_cv")

L = pd.read_csv(RESULTS / "distilbert_loss.csv"); H = pd.DataFrame(T["history"])
spe = L.step.max() / len(H) if len(H) else 1
fig, ax = plt.subplots(figsize=(6.5, 2.9))
ax.plot(L.step, L.loss, lw=1.5, color=BLUE, label="Training loss (50-step mean)")
ends = [np.ceil(35159 / T["config"]["batch"]) * e for e in H.epoch]
ax.plot(ends, H.val_loss, "D", ms=8, color=ORANGE, label="Validation loss (end of epoch)")
for x, v, a in zip(ends, H.val_loss, H.val_acc):
    ax.annotate(f"acc {a:.2%}", (x, v), xytext=(-4, 12), textcoords="offset points", ha="right", fontsize=9)
ax.set(xlabel="Training step", ylabel="Cross-entropy loss", title="DistilBERT training"); ax.legend()
save(fig, "fig3_training")

fig, axs = plt.subplots(1, 3, figsize=(7, 2.7))
for ax, m in zip(axs, NAME):
    r = E["test"][m]; M = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=M.sum() / 2); ax.grid(False)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13, color="white" if v > M.sum() / 5 else INK)
    ax.set_xticks([0, 1], ["Human", "AI"]); ax.set_yticks([0, 1], ["Human", "AI"])
    ax.set(title=NAME[m], xlabel="Predicted"); ax.spines[:].set_visible(False)
axs[0].set_ylabel("Actual")
save(fig, "fig4_confusion")

x = pd.DataFrame(E["external"])
rows = [("HWAI test (in-domain)", [E["test"][m]["accuracy"] for m in NAME])]
for (ds, dom), g in x.groupby(["dataset", "domain"]):
    rows.append((f"{ds}: {dom}", [g[g.model == m].accuracy.iloc[0] for m in NAME]))
M = np.array([r[1] for r in rows])
fig, ax = plt.subplots(figsize=(6.2, 5.2))
ax.imshow(M, cmap=SEQ, vmin=0.4, vmax=1, aspect="auto"); ax.grid(False); ax.spines[:].set_visible(False)
for (i, j), v in np.ndenumerate(M):
    ax.text(j, i, f"{v:.1%}", ha="center", va="center", color="white" if v > 0.74 else INK)
ax.set_xticks(range(3), NAME.values()); ax.set_yticks(range(len(rows)), [r[0] for r in rows])
for h in (0.5, 5.5):
    ax.axhline(h, color="white", lw=5)
ax.set_title("Accuracy by domain (50% = guessing)")
save(fig, "fig5_cross_domain")

g = pd.DataFrame(E["generator"]).pivot(index="generator", columns="model", values="recall")
g = g.loc[g.mean(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(6.5, 4))
for i, r in enumerate(g.itertuples()):
    v = [getattr(r, m) for m in NAME]; ax.plot([min(v), max(v)], [i, i], color="#cccccc", lw=2, zorder=1)
for m in NAME:
    ax.scatter(g[m], range(len(g)), s=60, marker=MRK[m], color=MOD[m], edgecolor="white", lw=1, label=NAME[m], zorder=2)
ax.set_yticks(range(len(g)), g.index); ax.set_xlim(-0.02, 1.02); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.set(xlabel="AI texts correctly flagged (recall)", title="RAID: detection rate by generator"); ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
save(fig, "fig6_generators")

t = pd.DataFrame(E["truncated"])
fig, ax = plt.subplots(figsize=(6.5, 3))
for m in NAME:
    v = t[t.model == m].sort_values("words").accuracy.tolist() + [E["test"][m]["accuracy"]]
    ax.plot(range(4), v, marker=MRK[m], ms=7, lw=2, color=MOD[m], label=NAME[m])
ax.set_xticks(range(4), ["First 25", "First 50", "First 100", "Full text"]); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set(xlabel="Words shown to the model", ylabel="Accuracy", title="HWAI test accuracy on shortened articles"); ax.legend(loc="lower right"); ax.grid(axis="x", visible=False)
save(fig, "fig7_length_robustness")

F = E["top_features"]; h, a = F["human"][:12], F["ai"][:12]
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.4), sharex=True)
for ax, d, c, n in ((axs[0], h, BLUE, "Pushes towards Human"), (axs[1], a, ORANGE, "Pushes towards AI")):
    ax.barh([w for w, _ in d][::-1], [abs(v) for _, v in d][::-1], color=c, height=0.65)
    ax.set(title=n, xlabel="|weight|"); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", colors=INK)
save(fig, "fig8_features")
print("figures:", len(list(FIGURES.glob("*.png"))))
