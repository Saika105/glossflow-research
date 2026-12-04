"""Step 7 report (v2): sign-level and translation tables, paired tests, figures, examples, choice for the web app.

Usage:
    python -m sign_nlp.report_step07 --project <PROJECT_DIR> --config configs/step7_v2.yaml

Version: v2. Everything is computed from saved result files (Training Guide §15).
The system for the web app is chosen on DEV (validation signers), never on test.
"""
import argparse
import csv
import json

import numpy as np
import yaml

from sign_nlp.common import load_paths, save_json, ledger
from sign_nlp.metrics import paired_bootstrap
from sign_nlp import viz_style  # noqa: F401
from sign_nlp.viz_style import SINGLE_COL_IN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

__version__ = "v2"
NAMES = {"oracle": "Correct signs (oracle)", "top1": "Recognizer top-1", "lm": "Top-k + n-gram LM"}


def ms(v):
    v = np.array(v, dtype=float)
    return f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}" if len(v) else "—"


def base_id(r):
    """'<item>_r<draw>_top1' / '_lm' -> '<item>_r<draw>' so the two inputs of one sentence pair up."""
    return dict(r, id=r["id"].rsplit("_", 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    P = load_paths(a.project)
    cfg = yaml.safe_load((P["project"] / a.config).read_text())
    V = cfg["version"]
    rd, td, fd = P["results"] / "step07", P["results"] / "tables", P["results"] / "figures"
    td.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    prep = json.loads((rd / f"prepare_summary_{V}.json").read_text())
    lmr = json.loads((rd / f"lm_rescore_{V}.json").read_text())
    runs = {}
    for r in cfg["runs"]:
        f = rd / f"{r['name']}_{V}.json"
        if f.exists():
            runs[r["name"]] = (r, json.loads(f.read_text()))
    missing = [r["name"] for r in cfg["runs"] if r["name"] not in runs]
    systems = [s for s in cfg["systems"] if any(r["system"] == s for r, _ in runs.values())]
    label = {k: v.get("label", k) for k, v in cfg["systems"].items()}
    color = {k: v.get("color", "#000000") for k, v in cfg["systems"].items()}
    by_seed = {(r["system"], r["seed"]): res for r, res in runs.values()}

    def metric_list(sysname, set_name, key):
        return [res["metrics"][set_name][key] for (s, _), res in by_seed.items() if s == sysname and set_name in res["metrics"]]

    # ---------------- table 1: sign level
    ra, ls, t = prep["recognizer_accuracy"], prep["lattice_stats"]["everyday_test"], lmr["test"]
    ch = lmr["chosen"]
    rows = ["| Measure | Value |", "|---|---|",
            f"| Recognizer (release {prep['release_recognizer']}) test top-1 / top-5 | {ra['test']['top1']} / {ra['test']['top5']} (Step 6: {ra['step6_reported_test_top1']}; reproduced: {ra['reproduced']}) |",
            f"| Correct sign within top-1 / 3 / 5 / 10 (test lattices) | {' / '.join(str(ls['correct_sign_in_top_k'][k]) for k in ('1', '3', '5', '10'))} % |",
            f"| LM chosen on dev | {ch['order']}-gram, D = {ch['discount']}, k = {ch['k']}, λ = {ch['lambda']} (dev SER {lmr['dev_top1_ser']} → {ch['dev_ser']}) |"]
    for d, b in lmr["best_per_discount_on_dev"].items():
        rows.append(f"| Best on dev with D = {d} | {b['order']}-gram, k = {b['k']}, λ = {b['lambda']}: dev SER {b['dev_ser']} |")
    rows += [f"| **Sign error rate, test: top-1 → LM** | **{t['ser_top1_mean']} → {t['ser_lm_mean']} %** |",
             f"| Sentences with every sign right: top-1 → LM | {t['sentences_right_top1_mean']} → {t['sentences_right_lm_mean']} % |",
             f"| Signs fixed / broken by the LM (3 draws) | {sum(d['lm_fixed_signs'] for d in t['per_draw'])} / {sum(d['lm_broke_signs'] for d in t['per_draw'])} |"]
    (td / f"step07_table1_signs_{V}.md").write_text("\n".join(rows) + "\n")
    prow = ["| Language model | Perplexity train | dev | test |", "|---|---|---|---|"]
    prow += [f"| {k} | {v['train']} | {v['dev']} | {v['test']} |" for k, v in lmr["perplexity"].items()]
    prow += ["", "Discounts estimated from our counts, D = n1/(n1+2·n2) (Ney, Essen & Kneser 1994):", ""]
    prow += [f"- {k}: {v}" for k, v in lmr["ney_discounts"].items()]
    (td / f"step07_table1b_perplexity_{V}.md").write_text("\n".join(prow) + "\n")

    # ---------------- table 2: translation, test and dev
    t2 = []
    for split in ("test", "dev"):
        rows = [f"| System ({split}) | ASLG BLEU-4 | " + " | ".join(f"{NAMES[i]} BLEU-4 / chrF" for i in NAMES) + " |",
                "|---|---|---|---|---|"]
        for s in systems:
            cells = [ms(metric_list(s, "aslg_test", "bleu4")) if metric_list(s, "aslg_test", "bleu4") else "—"]
            for i in NAMES:
                sn = f"everyday_{split}_rec_{i}"
                b, c = metric_list(s, sn, "bleu4"), metric_list(s, sn, "chrf")
                cells.append(f"{ms(b)} / {ms(c)}" if b else "—")
                if b:
                    t2.append({"split": split, "system": s, "input": i, "bleu4_mean": float(np.mean(b)),
                               "bleu4_std": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
                               "chrf_mean": float(np.mean(c)), "chrf_std": float(np.std(c, ddof=1)) if len(c) > 1 else 0.0,
                               "seeds": len(b)})
            rows.append(f"| {label[s]} | " + " | ".join(cells) + " |")
        (td / f"step07_table2_translation_{split}_{V}.md").write_text("\n".join(rows) + "\n")

    # ---------------- choice for the web app: best DEV chrF on LM-rescored input (BLEU-4 breaks ties)
    rule = cfg["report"]["app_choice"]
    cand = [x for x in t2 if x["split"] == "dev" and x["input"] == rule["input"]]
    app = max(cand, key=lambda x: (x[rule["metric"] + "_mean"], x["bleu4_mean"])) if cand else None

    # ---------------- table 3: paired bootstrap on test, per seed
    pairs = []
    for comp in cfg["report"]["comparisons"]:
        for seed in (0, 1, 2):
            ra_res, rb_res = by_seed.get((comp["base_system"], seed)), by_seed.get((comp["system"], seed))
            if not (ra_res and rb_res):
                continue
            A = [base_id(x) for x in ra_res["records"] if x["set"] == f"everyday_test_rec_{comp['base_input']}"]
            Bv = [base_id(x) for x in rb_res["records"] if x["set"] == f"everyday_test_rec_{comp['input']}"]
            if A and Bv:
                pb = paired_bootstrap(A, Bv, n_boot=cfg["eval"]["bootstrap"], seed=0)
                pairs.append({**comp, "seed": seed, **pb})
    rows = ["| Comparison (test) | Seed | Δ BLEU-4 | p | Δ chrF | p |", "|---|---|---|---|---|---|"]
    for x in pairs:
        rows.append(f"| {label[x['system']]} + {NAMES[x['input']]} vs {label[x['base_system']]} + {NAMES[x['base_input']]} | {x['seed']} | "
                    f"{x['diff_bleu4']:+.2f} | {x['p_bleu4']:.3f} | {x['diff_chrf']:+.2f} | {x['p_chrf']:.3f} |")
    (td / f"step07_table3_paired_{V}.md").write_text("\n".join(rows) + "\n")

    # ---------------- fig 1: LM tuning on dev (chosen discount solid, the other discount dashed)
    g = list(csv.DictReader(open(rd / f"lm_grid_{V}.csv")))
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.4))
    cols = ["#56B4E9", "#0072B2", "#009E73"]
    for di, d in enumerate(sorted({x["discount"] for x in g}, key=lambda d: d != ch["discount"])):
        for i, k in enumerate(sorted({int(x["k"]) for x in g})):
            pts = sorted((float(x["lambda"]), float(x["dev_ser"])) for x in g
                         if x["discount"] == d and int(x["k"]) == k and int(x["order"]) == int(ch["order"]))
            ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], marker="o" if di == 0 else None, ms=2.5,
                    ls="-" if di == 0 else "--", lw=1 if di == 0 else 0.8, color=cols[i % 3],
                    label=f"k = {k}, D = {d}")
    ax.axhline(lmr["dev_top1_ser"], color="#7F7F7F", ls=":", lw=0.8, label="recognizer top-1")
    ax.scatter([ch["lambda"]], [ch["dev_ser"]], color="#D55E00", zorder=4, s=14, label="chosen")
    ax.set(xlabel="LM weight λ", ylabel="Sign error rate, dev (%)")
    ax.legend(frameon=False, fontsize=5, ncol=2)
    fig.savefig(fd / f"step07_fig1_lm_tuning_{V}.png", dpi=300); fig.savefig(fd / f"step07_fig1_lm_tuning_{V}.pdf"); plt.close(fig)

    # ---------------- fig 2: test BLEU-4 by input and system
    tt = [x for x in t2 if x["split"] == "test"]
    if tt:
        fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.5))
        w = 0.8 / len(systems)
        for j, s in enumerate(systems):
            xs, ys, es = [], [], []
            for i, inp in enumerate(NAMES):
                v = [x for x in tt if x["system"] == s and x["input"] == inp]
                if v:
                    xs.append(i + (j - (len(systems) - 1) / 2) * w); ys.append(v[0]["bleu4_mean"]); es.append(v[0]["bleu4_std"])
            ax.bar(xs, ys, w, yerr=es, capsize=2, color=color[s], label=label[s], edgecolor="black", linewidth=0.4)
        ax.set_xticks(range(len(NAMES))); ax.set_xticklabels(list(NAMES.values()), fontsize=6)
        ax.set(ylabel="BLEU-4 (everyday test)"); ax.legend(frameon=False, fontsize=5.5)
        fig.savefig(fd / f"step07_fig2_translation_{V}.png", dpi=300); fig.savefig(fd / f"step07_fig2_translation_{V}.pdf"); plt.close(fig)
        with open(fd / f"step07_fig2_translation_{V}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(t2[0])); wr.writeheader(); wr.writerows(t2)

    # ---------------- examples (draw 0, app system seed 0 if available)
    ex_sys = app["system"] if app else systems[0]
    ex_rows = [f"Translations by: {label[ex_sys]} (seed 0)", "",
               "| Correct signs | Recognizer top-1 → BART | LM-rescored → BART | Reference |", "|---|---|---|---|"]
    r0 = by_seed.get((ex_sys, 0))
    if r0:
        recs = {x["id"]: x for x in r0["records"]}
        for e in lmr["examples_fixed"][:6] + lmr["examples_broken"][:2]:
            i0 = f"{e['item_id']}_r0"
            a_, b_ = recs.get(f"{i0}_top1"), recs.get(f"{i0}_lm")
            if a_ and b_:
                ex_rows.append(f"| {e['gloss_true']} | {e['everyday_test_rec_top1']} → *{a_['hyp']}* | "
                               f"{e['everyday_test_rec_lm']} → *{b_['hyp']}* | {a_['ref']} |")
    (td / f"step07_table4_examples_{V}.md").write_text("\n".join(ex_rows) + "\n")

    summary = {"version": V, "report_script": __version__, "runs_found": list(runs), "runs_missing": missing,
               "recognizer": prep["recognizer_accuracy"], "lattices": prep["lattice_stats"],
               "lm": {k: lmr[k] for k in ("perplexity", "ney_discounts", "best_per_discount_on_dev", "chosen", "dev_top1_ser", "test")},
               "translation": t2, "paired": pairs,
               "app_choice": {"rule": rule, "system": app["system"] if app else None, "dev": app}}
    save_json(summary, rd / f"summary_{V}.json")
    ledger(P, rd / f"summary_{V}.json", "sign_nlp.report_step07", "Step 7 v2 summary")
    for f in ("table1_signs", "table1b_perplexity", "table2_translation_test", "table2_translation_dev", "table3_paired", "table4_examples"):
        print((td / f"step07_{f}_{V}.md").read_text())
    print(f"Web-app choice (dev {rule['metric']} on {rule['input']} input): {label[app['system']] if app else None}")
    if missing:
        print("MISSING RUNS:", missing)


if __name__ == "__main__":
    main()
