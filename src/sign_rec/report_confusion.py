"""Step 6 add-on: confusion matrix and precision / recall / F1 per sign, from the SAVED test confusion matrices.

Version: v1 (2026-12-06). No training, no new predictions: it only reads
    results/step06/rec_s{0,1,2}_test_confusion_v1.npy   (rows = true sign, columns = predicted sign; 3 unseen test signers)
    exports/step08/app_assets_v1/labels_v1.json          (sign index -> gloss, same order as training)
and writes
    results/tables/step06_table4_prf_v1.md               macro and weighted precision / recall / F1 per seed + mean ± std
    results/tables/step06_table5_prf_signs_v1.md         the 10 best and 10 worst signs of the release model (rec_s1)
    results/figures/step06_prf_per_sign_v1.csv           precision / recall / F1 / support of all 250 signs (rec_s1)
    results/figures/step06_fig3_confusion_v1.png/.pdf    (a) full 250 x 250 matrix, (b) the 20 most-confused signs
    results/figures/step06_fig4_prf_v1.png/.pdf          per-sign precision vs recall, coloured by F1
Usage (from the repository root):  python src/sign_rec/report_confusion.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sign_nlp import viz_style as vs  # noqa: E402,F401  (sets the shared figure style)

V = "v1"
RES, TAB, FIG = ROOT / "results" / "step06", ROOT / "results" / "tables", ROOT / "results" / "figures"
RELEASE = "rec_s1"
labels = [x["gloss"] for x in json.loads((ROOT / "exports/step08/app_assets_v1/labels_v1.json").read_text())]


def prf(cm):
    tp = np.diag(cm).astype(float)
    pred, true = cm.sum(0).astype(float), cm.sum(1).astype(float)
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    keep = true > 0
    w = true[keep] / true[keep].sum()
    return {"p": p, "r": r, "f": f, "support": true.astype(int), "predicted": pred.astype(int),
            "macro_p": 100 * p[keep].mean(), "macro_r": 100 * r[keep].mean(), "macro_f": 100 * f[keep].mean(),
            "weighted_p": 100 * (p[keep] * w).sum(), "weighted_r": 100 * (r[keep] * w).sum(),
            "weighted_f": 100 * (f[keep] * w).sum(), "accuracy": 100 * tp.sum() / cm.sum(), "n": int(cm.sum())}


cms = {s: np.load(RES / f"{s}_test_confusion_{V}.npy") for s in ["rec_s0", "rec_s1", "rec_s2"]}
stats = {s: prf(c) for s, c in cms.items()}

# ---- table 4: macro / weighted P, R, F1 per seed
keys = ["macro_p", "macro_r", "macro_f", "weighted_p", "weighted_r", "weighted_f", "accuracy"]
md = ["# Step 6, Table 4: precision, recall and F1 on the 3 unseen test signers (v1)", "",
      "Computed from the saved test confusion matrices (`results/step06/rec_s*_test_confusion_v1.npy`). "
      "**Macro** = every sign counts equally; **weighted** = signs weighted by their number of test clips "
      "(weighted recall = accuracy).", "",
      "| Run | Clips | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 | Top-1 accuracy |",
      "|---|---|---|---|---|---|---|---|---|"]
for s, st in stats.items():
    tag = " (release)" if s == RELEASE else ""
    md.append(f"| {s}{tag} | {st['n']} | " + " | ".join(f"{st[k]:.2f}" for k in keys) + " |")
arr = np.array([[stats[s][k] for k in keys] for s in stats])
md.append("| **mean ± std** | | " + " | ".join(f"**{m:.2f} ± {sd:.2f}**" for m, sd in zip(arr.mean(0), arr.std(0, ddof=1))) + " |")
(TAB / f"step06_table4_prf_{V}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

# ---- per-sign numbers of the release model
st = stats[RELEASE]
order = np.argsort(-st["f"])
rows = ["sign,precision,recall,f1,test_clips,times_predicted"]
for i in order:
    rows.append(f"{labels[i]},{100*st['p'][i]:.2f},{100*st['r'][i]:.2f},{100*st['f'][i]:.2f},{st['support'][i]},{st['predicted'][i]}")
(FIG / f"step06_prf_per_sign_{V}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

cm = cms[RELEASE]
off = cm.copy()
np.fill_diagonal(off, 0)


def most_confused_with(i):
    j = int(np.argmax(off[i]))
    return f"{labels[j]} ({100 * off[i, j] / cm[i].sum():.0f}%)" if off[i, j] else "—"


md = ["# Step 6, Table 5: best and worst signs of the release model rec_s1 (v1)", "",
      "Per-sign precision, recall and F1 (%) on the 3 unseen test signers. All 250 signs: "
      "`results/figures/step06_prf_per_sign_v1.csv`.", "",
      "| | Sign | Precision | Recall | F1 | Test clips | Most often confused with |", "|---|---|---|---|---|---|---|"]
for tag, idx in [("best", order[:10]), ("worst", order[::-1][:10])]:
    for i in idx:
        md.append(f"| {tag} | {labels[i]} | {100*st['p'][i]:.1f} | {100*st['r'][i]:.1f} | {100*st['f'][i]:.1f} | "
                  f"{st['support'][i]} | {most_confused_with(i)} |")
(TAB / f"step06_table5_prf_signs_{V}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

# ---- figure 3: confusion matrix (full + zoom on the 20 most-confused signs)
rown = cm / cm.sum(1, keepdims=True).clip(min=1)
conf_rate = 1 - np.diag(rown)
# zoom: the signs that take part in the most frequent confusions (true -> predicted, as % of the true sign's clips)
pair_rate = off / cm.sum(1, keepdims=True).clip(min=1)
pairs = np.dstack(np.unravel_index(np.argsort(-pair_rate, axis=None), pair_rate.shape))[0]
top20 = []
for a_, b_ in pairs:
    for x in (int(a_), int(b_)):
        if x not in top20 and len(top20) < 20:
            top20.append(x)
    if len(top20) >= 20:
        break
top20 = np.array(sorted(top20, key=lambda i: labels[i]))     # alphabetical, so pairs are easy to find
top_pairs = [(labels[a_], labels[b_], round(100 * pair_rate[a_, b_], 1)) for a_, b_ in pairs[:12]]
fig, ax = plt.subplots(1, 2, figsize=(vs.FULL_WIDTH_IN, 3.6), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.55})
im0 = ax[0].imshow(rown * 100, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
ax[0].set(xlabel="Predicted sign (index)", ylabel="True sign (index)")
ax[0].set_xticks([0, 50, 100, 150, 200, 249]); ax[0].set_yticks([0, 50, 100, 150, 200, 249])
sub = rown[np.ix_(top20, top20)] * 100
im1 = ax[1].imshow(sub, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
ax[1].set_xticks(range(20)); ax[1].set_yticks(range(20))
ax[1].set_xticklabels([labels[i] for i in top20], rotation=90, fontsize=5.5)
ax[1].set_yticklabels([labels[i] for i in top20], fontsize=5.5)
ax[1].set(xlabel="Predicted sign", ylabel="True sign")
for a in range(20):
    for b in range(20):
        if sub[a, b] >= 10:
            ax[1].text(b, a, f"{sub[a, b]:.0f}", ha="center", va="center", fontsize=4.2,
                       color="white" if sub[a, b] > 55 else "black")
cb = fig.colorbar(im1, ax=ax, fraction=0.025, pad=0.02)
cb.set_label("% of the true sign's test clips")
for a_, lab in zip(ax, ["(a)", "(b)"]):
    a_.text(-0.12, 1.02, lab, transform=a_.transAxes, fontweight="bold")
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"step06_fig3_confusion_{V}.{ext}", dpi=300)
plt.close(fig)

# ---- figure 4: precision vs recall per sign, coloured by F1
fig, ax = plt.subplots(figsize=(vs.SINGLE_COL_IN, 3.0))
sc = ax.scatter(100 * st["r"], 100 * st["p"], c=100 * st["f"], cmap="viridis", s=9, vmin=0, vmax=100, edgecolors="none")
ax.plot([0, 100], [0, 100], color="grey", lw=0.6, ls=":")
ax.axvline(st["macro_r"], color="#D55E00", lw=0.7, ls="--")
ax.axhline(st["macro_p"], color="#D55E00", lw=0.7, ls="--")
for i in list(order[:3]):          # best signs: label to the lower left, away from the colour bar
    ax.annotate(labels[i], (100 * st["r"][i], 100 * st["p"][i]), fontsize=5.5, xytext=(-4, -2),
                textcoords="offset points", ha="right", va="top")
for i in list(order[::-1][:4]):    # worst signs: label to the right
    ax.annotate(labels[i], (100 * st["r"][i], 100 * st["p"][i]), fontsize=5.5, xytext=(3, 2), textcoords="offset points")
ax.set(xlabel="Recall (%)", ylabel="Precision (%)", xlim=(0, 102), ylim=(0, 102))
c = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
c.set_label("F1 (%)")
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"step06_fig4_prf_{V}.{ext}", dpi=300)
plt.close(fig)

summary = {s: {k: round(v, 2) for k, v in st_.items() if k in keys + ["n"]} for s, st_ in stats.items()}
(RES / f"prf_summary_{V}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
print("zoom signs:", [labels[i] for i in top20]); print("top pairs:", top_pairs)
