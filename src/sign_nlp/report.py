"""Step 4 report: tables and figures from saved result files only (no GPU, Training Guide §15, §24).

Usage:
    python -m sign_nlp.report --project <PROJECT_DIR> --config configs/step4_v1.yaml

Version: v1. Reads results/step04/<run>_<version>.json for every run in the config; missing runs are
listed and skipped. Writes:
    results/tables/step04_table1_baselines_<v>.csv/.md   mean ± std over seeds, per system and test set
    results/tables/step04_table2_by_length_<v>.csv/.md   everyday BLEU-4 by number of signs
    results/figures/step04_fig1_domain_gap_<v>.pdf/.png  (+ data/*.csv with the plotted numbers)
    results/figures/step04_fig2_by_length_<v>.pdf/.png   (+ data/*.csv)
    results/figures/step04_fig3_training_curves_<v>.pdf/.png  (a) dev BLEU per epoch, (b) training loss; one thin line per seed
    results/step04/summary_<v>.json
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

__version__ = "v2"

METRICS = ["bleu1", "bleu2", "bleu3", "bleu4", "chrf", "rougeL", "meteor"]
SETS = ["aslg_test", "everyday_test", "everyday_test_no_trap_patterns"]


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return round(st.mean(vals), 2), (round(st.stdev(vals), 2) if len(vals) > 1 else 0.0)


def fmt(m, s, n):
    if m is None:
        return "–"
    return f"{m:.2f}" if n == 1 else f"{m:.2f} ± {s:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    import yaml
    import pandas as pd
    from .common import load_paths, save_json, ledger
    from .metrics import compute_metrics

    paths = load_paths(a.project)
    cfg = yaml.safe_load((paths["project"] / a.config).read_text())
    V = cfg["version"]
    res_dir = paths["results"] / "step04"
    tab_dir, fig_dir = paths["results"] / "tables", paths["results"] / "figures"
    (fig_dir / "data").mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    loaded, missing = {}, []
    for r in cfg["runs"]:
        f = res_dir / f"{r['name']}_{V}.json"
        if f.exists():
            loaded[r["name"]] = (r, json.loads(f.read_text()))
        else:
            missing.append(r["name"])
    print(f"runs found: {len(loaded)} / {len(cfg['runs'])}; missing: {missing or 'none'}")
    if not loaded:
        raise SystemExit("No finished runs yet.")

    # ---------------- per-run rows
    rows = []
    for name, (r, res) in loaded.items():
        for s in SETS:
            m = res["metrics"].get(s)
            if not m:
                continue
            row = {"run": name, "system": r["system"], "seed": r["seed"], "set": s, "n": m["n"]}
            row.update({k: m.get(k) for k in METRICS})
            ci = res.get("bootstrap_95ci", {}).get(s, {})
            row["bleu4_ci95"] = ci.get("bleu4")
            row["chrf_ci95"] = ci.get("chrf")
            rows.append(row)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(tab_dir / f"step04_per_run_{V}.csv", index=False)

    # ---------------- table 1: mean ± std over seeds
    t1 = []
    for (system, s), g in per_run.groupby(["system", "set"], sort=False):
        row = {"system": system, "set": s, "seeds": len(g), "n_items": int(g["n"].iloc[0])}
        for k in METRICS:
            m, sd = mean_std(g[k].tolist())
            row[f"{k}_mean"], row[f"{k}_std"] = m, sd
        t1.append(row)
    t1 = pd.DataFrame(t1)
    t1.to_csv(tab_dir / f"step04_table1_baselines_{V}.csv", index=False)
    md = ["| System | Test set | Seeds | BLEU-1 | BLEU-4 | chrF | ROUGE-L | METEOR |", "|---|---|---|---|---|---|---|---|"]
    for _, x in t1.iterrows():
        md.append(f"| {x.system} | {x.set} ({x.n_items}) | {x.seeds} | {fmt(x.bleu1_mean, x.bleu1_std, x.seeds)} | "
                  f"{fmt(x.bleu4_mean, x.bleu4_std, x.seeds)} | {fmt(x.chrf_mean, x.chrf_std, x.seeds)} | "
                  f"{fmt(x.rougeL_mean, x.rougeL_std, x.seeds)} | {fmt(x.meteor_mean, x.meteor_std, x.seeds)} |")
    (tab_dir / f"step04_table1_baselines_{V}.md").write_text("\n".join(md) + "\n")

    # ---------------- domain gap per system (ASLG minus everyday, per seed, then mean ± std)
    gap = []
    for system, g in per_run.groupby("system", sort=False):
        piv = g.pivot_table(index="seed", columns="set", values=["bleu4", "chrf"])
        if ("bleu4", "aslg_test") in piv and ("bleu4", "everyday_test") in piv:
            d_b = (piv[("bleu4", "aslg_test")] - piv[("bleu4", "everyday_test")]).tolist()
            d_c = (piv[("chrf", "aslg_test")] - piv[("chrf", "everyday_test")]).tolist()
            gap.append({"system": system, "seeds": len(d_b), "bleu4_drop": mean_std(d_b), "chrf_drop": mean_std(d_c)})

    # ---------------- table 2: everyday BLEU-4 by number of signs (per seed, then mean ± std)
    t2 = []
    for name, (r, res) in loaded.items():
        ev = [x for x in res["records"] if x["set"] == "everyday_test"]
        for k in sorted({x["n_signs"] for x in ev}):
            sub = [x for x in ev if x["n_signs"] == k]
            m = compute_metrics(sub)
            t2.append({"system": r["system"], "seed": r["seed"], "n_signs": k, "n": len(sub), "bleu4": m["bleu4"], "chrf": m["chrf"]})
    t2 = pd.DataFrame(t2)
    t2_agg = t2.groupby(["system", "n_signs"], sort=False).agg(n=("n", "first"), bleu4_mean=("bleu4", "mean"),
                                                               bleu4_std=("bleu4", "std"), chrf_mean=("chrf", "mean")).reset_index().round(2)
    t2_agg.to_csv(tab_dir / f"step04_table2_by_length_{V}.csv", index=False)
    md2 = ["| System | Signs | Items | BLEU-4 | chrF |", "|---|---|---|---|---|"]
    for _, x in t2_agg.iterrows():
        md2.append(f"| {x.system} | {x.n_signs} | {x.n} | {x.bleu4_mean:.2f} | {x.chrf_mean:.2f} |")
    (tab_dir / f"step04_table2_by_length_{V}.md").write_text("\n".join(md2) + "\n")

    # ---------------- figures
    import matplotlib.pyplot as plt
    from . import viz_style as vs
    systems = [s for s in cfg["systems"] if s in set(t1["system"])]
    sets2 = ["aslg_test", "everyday_test"]
    fig, ax = plt.subplots(figsize=(vs.SINGLE_COL_IN, 2.2))
    w = 0.38
    data1 = []
    for j, s in enumerate(sets2):
        for i, system in enumerate(systems):
            x = t1[(t1.system == system) & (t1.set == s)]
            if x.empty:
                continue
            m, sd = float(x.bleu4_mean.iloc[0]), float(x.bleu4_std.iloc[0] or 0)
            ax.bar(i + (j - 0.5) * w, m, w, yerr=sd, capsize=2, color=vs.SYSTEM_STYLE[system]["color"],
                   alpha=1.0 if j == 0 else 0.45, edgecolor="black", linewidth=0.4,
                   label=vs.SET_LABEL[s] if i == 0 else None)
            data1.append({"system": system, "set": s, "bleu4_mean": m, "bleu4_std": sd})
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([vs.SYSTEM_STYLE[s]["label"] for s in systems], rotation=12, ha="right")
    ax.set_ylabel("BLEU-4")
    ax.legend(frameon=False, handlelength=1)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"step04_fig1_domain_gap_{V}.{ext}", dpi=300)
    plt.close(fig)
    pd.DataFrame(data1).to_csv(fig_dir / "data" / f"step04_fig1_domain_gap_{V}.csv", index=False)

    fig, ax = plt.subplots(figsize=(vs.SINGLE_COL_IN, 2.2))
    for system in systems:
        x = t2_agg[t2_agg.system == system]
        st_ = vs.SYSTEM_STYLE[system]
        ax.errorbar(x.n_signs, x.bleu4_mean, yerr=x.bleu4_std.fillna(0), color=st_["color"], marker=st_["marker"],
                    capsize=2, label=st_["label"])
    ax.set_xlabel("Number of signs in the gloss")
    ax.set_ylabel("BLEU-4 (everyday test)")
    ax.set_xticks(sorted(t2_agg.n_signs.unique()))
    ax.legend(frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"step04_fig2_by_length_{V}.{ext}", dpi=300)
    plt.close(fig)
    t2_agg.to_csv(fig_dir / "data" / f"step04_fig2_by_length_{V}.csv", index=False)

    # ---------------- figure 3: training curves (overfitting check: dev BLEU vs training loss)
    curves = []
    for name, (r, res) in loaded.items():
        h = paths["checkpoints"] / "step04" / f"{name}_{V}" / "trainer_history.json"
        if not h.exists():
            continue
        for e in json.loads(h.read_text()):
            if "eval_bleu" in e:
                curves.append({"system": r["system"], "seed": r["seed"], "epoch": e["epoch"], "kind": "dev_bleu", "value": e["eval_bleu"]})
            elif "loss" in e:
                curves.append({"system": r["system"], "seed": r["seed"], "epoch": e["epoch"], "kind": "train_loss", "value": e["loss"]})
    if curves:
        cdf = pd.DataFrame(curves)
        cdf.to_csv(fig_dir / "data" / f"step04_fig3_training_curves_{V}.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(vs.FULL_WIDTH_IN, 2.2))
        for ax, kind, ylab in [(axes[0], "dev_bleu", "Dev BLEU (ASLG dev subset)"), (axes[1], "train_loss", "Training loss")]:
            for (system, seed), g in cdf[cdf.kind == kind].groupby(["system", "seed"]):
                st_ = vs.SYSTEM_STYLE[system]
                ax.plot(g.epoch, g.value.astype(float), color=st_["color"], linewidth=0.8, alpha=0.8,
                        marker=st_["marker"] if kind == "dev_bleu" else None,
                        label=st_["label"] if seed == min(cdf[cdf.system == system].seed) else None)
            ax.set_xlabel("Epoch"); ax.set_ylabel(ylab)
        axes[0].legend(frameon=False)
        for ax, lab in zip(axes, ["(a)", "(b)"]):
            ax.text(-0.15, 1.02, lab, transform=ax.transAxes, fontweight="bold")
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"step04_fig3_training_curves_{V}.{ext}", dpi=300)
        plt.close(fig)

    commits = {}
    for name, (r, res) in loaded.items():
        commits.setdefault(r["system"], set()).add(str(res["meta"].get("resolved_model_commit")))
    commit_check = {k: {"commits": sorted(v), "all_runs_same_commit": len(v) == 1} for k, v in commits.items()}

    summary = {"version": V, "model_commits": commit_check, "report_script": __version__, "runs_found": sorted(loaded), "runs_missing": missing,
               "table1": t1.to_dict("records"), "domain_gap": gap,
               "everyday_by_length": t2_agg.to_dict("records")}
    save_json(summary, res_dir / f"summary_{V}.json")
    ledger(paths, res_dir / f"summary_{V}.json", "Step04 notebook / sign_nlp.report", "Step 4 baseline tables and figures")
    print((tab_dir / f"step04_table1_baselines_{V}.md").read_text())
    print("Domain gap (ASLG minus everyday; mean, std over seeds):")
    for x in gap:
        print(f"  {x['system']}: BLEU-4 drop {x['bleu4_drop']}, chrF drop {x['chrf_drop']} ({x['seeds']} seeds)")
    print("\n" + (tab_dir / f"step04_table2_by_length_{V}.md").read_text())
    print("Model commit check:", json.dumps(commit_check))


if __name__ == "__main__":
    main()
