"""Step 6 report: tables, figures, the release model for the demo, and files for Step 7.

Usage:
    python -m sign_rec.report_step06 --project <PROJECT_DIR> --config configs/step6_v1.yaml

Version: v1. Everything is computed from the saved result files (Training Guide §15), never re-trained.
Release model = the seed with the best VALIDATION top-1 (test is not used to choose).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from sign_nlp.common import load_paths, save_json, ledger, sha256_file, log
from sign_nlp import viz_style  # noqa: F401  (sets the figure style)
from sign_nlp.viz_style import SINGLE_COL_IN, FULL_WIDTH_IN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

__version__ = "v1"
STEP = "step06"
OKABE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    P = load_paths(a.project)
    cfg = yaml.safe_load((Path(a.project) / a.config).read_text())
    V = cfg["version"]
    rd, td, fd = P["results"] / STEP, P["results"] / "tables", P["results"] / "figures"
    td.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    runs = {}
    for r in cfg["runs"]:
        f = rd / f"{r['name']}_{V}.json"
        if f.exists():
            runs[r["name"]] = json.loads(f.read_text())
    missing = [r["name"] for r in cfg["runs"] if r["name"] not in runs]
    if not runs:
        raise SystemExit("no finished runs yet")
    labels = json.loads((P["processed"] / f"asl_signs_labels_{V}.json").read_text())

    # ---------------- table 1: accuracy per seed and mean ± std
    rows = ["| Run | Best epoch | Val top-1 | Test top-1 (95% CI) | Test top-5 | Test macro-F1 |", "|---|---|---|---|---|---|"]
    for n, r in runs.items():
        t = r["metrics"]["test"]
        rows.append(f"| {n} | {r['best_epoch']} / {r['epochs_done']} | {r['metrics']['val']['top1']:.2f} | "
                    f"{t['top1']:.2f} [{t['top1_ci95'][0]:.2f}, {t['top1_ci95'][1]:.2f}] | {t['top5']:.2f} | {t['macro_f1']:.2f} |")
    g = lambda s, k: [r["metrics"][s][k] for r in runs.values()]
    rows.append(f"| **mean ± std** | | {ms(g('val', 'top1'))} | **{ms(g('test', 'top1'))}** | {ms(g('test', 'top5'))} | {ms(g('test', 'macro_f1'))} |")
    (td / f"step06_table1_accuracy_{V}.md").write_text("\n".join(rows) + "\n")

    # ---------------- release model (best validation accuracy)
    rel_name = max(runs, key=lambda n: runs[n]["metrics"]["val"]["top1"])
    rel = runs[rel_name]
    md_dir = P["project"] / "models" / STEP
    md_dir.mkdir(parents=True, exist_ok=True)
    src_onnx = P["project"] / rel["onnx"]["file"]
    dst_onnx = md_dir / f"sign_rec_{V}.onnx"
    shutil.copy2(src_onnx, dst_onnx)
    save_json(labels, md_dir / f"sign_rec_labels_{V}.json")
    shutil.copy2(P["project"] / "src/sign_rec/features.py", md_dir / "features.py")
    for kind, ext in (("top_predictions", None), ("confusion", None)):
        src = rd / rel["outputs"][kind]
        shutil.copy2(src, rd / src.name.replace(rel_name, "release"))
    release = {"version": V, "release_run": rel_name, "chosen_by": "best validation top-1",
               "val_top1": rel["metrics"]["val"]["top1"], "test": rel["metrics"]["test"],
               "onnx": {"file": str(dst_onnx.relative_to(P["project"])), "sha256": sha256_file(dst_onnx),
                        "inputs": {"x": "float32 (batch, seq_len, 95, 2): raw MediaPipe x, y; NaN = point not detected",
                                   "length": "int64 (batch,): real frames in x (rest is padding)"},
                        "outputs": {"logits": "float32 (batch, 250); softmax gives probabilities"},
                        "seq_len": cfg["data"]["seq_len"], "prepare_with": "features.to_model_input(frames, seq_len)",
                        "check": rel["onnx"]},
               "labels_file": f"models/{STEP}/sign_rec_labels_{V}.json"}
    save_json(release, md_dir / f"release_{V}.json")

    # ---------------- table 2: the demo signs (Jeem's and Mayesha's sentences)
    ps = rel["test_per_sign"]
    demo = cfg["report"]["demo_signs"]
    rows = ["| Sign | Test clips | Accuracy % | Most often confused with (% of clips) |", "|---|---|---|---|"]
    for s in sorted(demo, key=lambda s: ps.get(s, {}).get("acc", -1)):
        if s not in ps:
            rows.append(f"| {s} | 0 | — | NOT IN TEST SET / LABELS |"); continue
        d = ps[s]
        conf = f"{d['most_confused_with']} ({d['confused_share']})" if d["most_confused_with"] else "—"
        rows.append(f"| {s} | {d['n']} | {d['acc']:.1f} | {conf} |")
    (td / f"step06_table2_demo_signs_{V}.md").write_text("\n".join(rows) + "\n")

    # ---------------- table 3: most confused sign pairs (release model, test)
    cm = np.load(rd / rel["outputs"]["confusion"])
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = []
    for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:15], off.shape)):
        if off[i, j]:
            pairs.append(f"| {labels[i]} | {labels[j]} | {off[i, j]} | {100 * off[i, j] / cm[i].sum():.1f} |")
    (td / f"step06_table3_confusions_{V}.md").write_text(
        "| True sign | Predicted as | Clips | % of that sign |\n|---|---|---|---|\n" + "\n".join(pairs) + "\n")

    # ---------------- fig 1: training curves
    fig, ax = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 2.2))
    for k, (n, r) in enumerate(runs.items()):
        e = [h["epoch"] for h in r["history"]]
        ax[0].plot(e, [h["val_top1"] for h in r["history"]], color=OKABE[k % 6], label=n)
        ax[1].plot(e, [h["train_loss"] for h in r["history"]], color=OKABE[k % 6], label=n)
        ax[0].axvline(r["best_epoch"], color=OKABE[k % 6], lw=0.6, ls=":")
    ax[0].set(xlabel="Epoch", ylabel="Validation top-1 (%)"); ax[1].set(xlabel="Epoch", ylabel="Training loss")
    ax[0].legend(frameon=False)
    for i, t in enumerate("ab"):
        ax[i].text(-0.12, 1.02, f"({t})", transform=ax[i].transAxes, fontweight="bold")
    fig.savefig(fd / f"step06_fig1_training_{V}.png", dpi=300); fig.savefig(fd / f"step06_fig1_training_{V}.pdf")
    plt.close(fig)
    curves = [{"run": n, **h} for n, r in runs.items() for h in r["history"]]
    import csv
    with open(fd / f"step06_fig1_training_{V}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curves[0].keys())); w.writeheader(); w.writerows(curves)

    # ---------------- fig 2: per-sign accuracy (release model) + the demo signs
    accs = sorted(((d["acc"], s) for s, d in ps.items()), reverse=True)
    fig, ax = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].plot(range(1, len(accs) + 1), [x for x, _ in accs], color=OKABE[0], lw=1)
    pos = {s: i + 1 for i, (_, s) in enumerate(accs)}
    dm = [s for s in demo if s in pos]
    ax[0].scatter([pos[s] for s in dm], [ps[s]["acc"] for s in dm], color=OKABE[4], s=10, zorder=3, label="demo signs")
    ax[0].set(xlabel="Sign rank (best to worst)", ylabel="Test accuracy (%)", ylim=(0, 102)); ax[0].legend(frameon=False)
    dd = sorted(dm, key=lambda s: ps[s]["acc"])
    ax[1].barh(range(len(dd)), [ps[s]["acc"] for s in dd], color=OKABE[4])
    ax[1].set_yticks(range(len(dd))); ax[1].set_yticklabels(dd, fontsize=5.5)
    ax[1].set(xlabel="Test accuracy (%)", xlim=(0, 100))
    for i, t in enumerate("ab"):
        ax[i].text(-0.12 if i == 0 else -0.3, 1.02, f"({t})", transform=ax[i].transAxes, fontweight="bold")
    fig.savefig(fd / f"step06_fig2_per_sign_{V}.png", dpi=300); fig.savefig(fd / f"step06_fig2_per_sign_{V}.pdf")
    plt.close(fig)
    with open(fd / f"step06_fig2_per_sign_{V}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["sign", "n", "acc", "most_confused_with", "confused_share", "demo_sign"])
        for s, d in ps.items():
            w.writerow([s, d["n"], d["acc"], d["most_confused_with"], d["confused_share"], s in demo])

    summary = {"version": V, "report_script": __version__, "runs_found": list(runs), "runs_missing": missing,
               "test_top1_mean_std": ms(g("test", "top1")), "test_top5_mean_std": ms(g("test", "top5")),
               "test_macro_f1_mean_std": ms(g("test", "macro_f1")), "val_top1_mean_std": ms(g("val", "top1")),
               "per_run": {n: {"val": r["metrics"]["val"], "test": r["metrics"]["test"], "best_epoch": r["best_epoch"],
                               "epochs_done": r["epochs_done"], "test_per_participant_top1": r["test_per_participant_top1"],
                               "onnx_check": r["onnx"]} for n, r in runs.items()},
               "release": release,
               "signs_below_50pct": sorted([s for s, d in ps.items() if d["acc"] < 50]),
               "demo_signs": {s: ps.get(s) for s in demo}}
    save_json(summary, rd / f"summary_{V}.json")
    ledger(P, rd / f"summary_{V}.json", "sign_rec.report_step06", "Step 6 summary + release model")
    print((td / f"step06_table1_accuracy_{V}.md").read_text())
    print(f"Release model: {rel_name} (best val top-1) -> {dst_onnx.relative_to(P['project'])}")
    print("\nDemo signs (release model, test signers):")
    print((td / f"step06_table2_demo_signs_{V}.md").read_text())
    print("Most confused pairs:")
    print((td / f"step06_table3_confusions_{V}.md").read_text())
    if missing:
        print("MISSING RUNS:", missing)


if __name__ == "__main__":
    main()
