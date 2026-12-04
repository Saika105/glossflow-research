"""Step 5 report: does everyday-style training data close the domain gap? From saved results only (no GPU).

Usage:
    python -m sign_nlp.report_step05 --project <PROJECT_DIR> --config configs/step5_v1.yaml

Version: v1. Writes (all names carry the config version):
    results/tables/step05_table1_<v>.csv/.md        mean ± std over seeds, every system x test set
    results/tables/step05_table2_paired_<v>.csv/.md paired bootstrap vs the baseline, per seed (everyday tests)
    results/figures/step05_fig1_everyday_<v>.pdf/.png      everyday BLEU-4: normal vs shuffled sign order
    results/figures/step05_fig2_dev_curves_<v>.pdf/.png    (a) ASLG dev BLEU, (b) everyday dev BLEU per epoch
    results/step05/summary_<v>.json
"""
import argparse
import json
import statistics as st

__version__ = "v1"

METRICS = ["bleu1", "bleu4", "chrf", "rougeL", "meteor"]
SETS = ["aslg_test", "everyday_test", "everyday_test_no_trap_patterns", "everyday_test_shuffled"]


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return round(st.mean(vals), 2), (round(st.stdev(vals), 2) if len(vals) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    import yaml
    import pandas as pd
    import matplotlib.pyplot as plt
    from .common import load_paths, save_json, ledger
    from .metrics import paired_bootstrap
    from . import viz_style as vs

    paths = load_paths(a.project)
    cfg = yaml.safe_load((paths["project"] / a.config).read_text())
    V, STEP = cfg["version"], cfg["step"]
    base = cfg["report"]["baseline_system"]
    res_dir = paths["results"] / STEP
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
    label = {k: v.get("label", k) for k, v in cfg["systems"].items()}
    color = {k: v.get("color", "#777777") for k, v in cfg["systems"].items()}

    # ---------------- table 1
    rows = []
    for name, (r, res) in loaded.items():
        for s in SETS:
            m = res["metrics"].get(s)
            if m:
                rows.append({"run": name, "system": r["system"], "seed": r["seed"], "set": s, "n": m["n"],
                             **{k: m.get(k) for k in METRICS}})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(tab_dir / f"{STEP}_per_run_{V}.csv", index=False)
    t1 = []
    for (system, s), g in per_run.groupby(["system", "set"], sort=False):
        row = {"system": system, "set": s, "seeds": len(g), "n_items": int(g["n"].iloc[0])}
        for k in METRICS:
            row[f"{k}_mean"], row[f"{k}_std"] = ms(g[k].tolist())
        t1.append(row)
    t1 = pd.DataFrame(t1)
    t1.to_csv(tab_dir / f"{STEP}_table1_{V}.csv", index=False)

    def cell(system, s, k):
        x = t1[(t1.system == system) & (t1.set == s)]
        if x.empty:
            return "–"
        m, sd, n = x[f"{k}_mean"].iloc[0], x[f"{k}_std"].iloc[0], x["seeds"].iloc[0]
        return f"{m:.2f}" if n == 1 else f"{m:.2f} ± {sd:.2f}"
    md = ["| System | ASLG BLEU-4 | Everyday BLEU-4 | Everyday chrF | Everyday (no traps) BLEU-4 | Everyday shuffled BLEU-4 | Shuffled chrF |",
          "|---|---|---|---|---|---|---|"]
    for system in [s for s in cfg["systems"] if s in set(t1.system)]:
        md.append(f"| {label[system]} | {cell(system, 'aslg_test', 'bleu4')} | {cell(system, 'everyday_test', 'bleu4')} | "
                  f"{cell(system, 'everyday_test', 'chrf')} | {cell(system, 'everyday_test_no_trap_patterns', 'bleu4')} | "
                  f"{cell(system, 'everyday_test_shuffled', 'bleu4')} | {cell(system, 'everyday_test_shuffled', 'chrf')} |")
    (tab_dir / f"{STEP}_table1_{V}.md").write_text("\n".join(md) + "\n")

    # ---------------- table 2: paired bootstrap vs baseline, same seed (everyday tests)
    by = {(r["system"], r["seed"]): res for r, res in loaded.values()}
    pairs = []
    for (system, seed), res in by.items():
        if system == base or (base, seed) not in by or cfg["systems"][system].get("type") == "llm":
            continue
        for s in ["everyday_test", "everyday_test_shuffled", "aslg_test"]:
            ra = [x for x in by[(base, seed)]["records"] if x["set"] == s]
            rb = [x for x in res["records"] if x["set"] == s]
            if ra and rb:
                pb = paired_bootstrap(ra, rb, n_boot=cfg["eval"]["bootstrap"], seed=0)
                pairs.append({"system": system, "seed": seed, "set": s, **pb})
    t2 = pd.DataFrame(pairs)
    if not t2.empty:
        t2.to_csv(tab_dir / f"{STEP}_table2_paired_{V}.csv", index=False)
        md2 = [f"| System vs {label[base]} | Test set | Seed | Δ BLEU-4 | p (BLEU-4) | Δ chrF | p (chrF) |", "|---|---|---|---|---|---|---|"]
        for _, x in t2.iterrows():
            md2.append(f"| {label[x.system]} | {x.set} | {x.seed} | {x.diff_bleu4:+.2f} | {x.p_bleu4:.3f} | {x.diff_chrf:+.2f} | {x.p_chrf:.3f} |")
        (tab_dir / f"{STEP}_table2_paired_{V}.md").write_text("\n".join(md2) + "\n")

    # ---------------- figure 1: everyday BLEU-4, normal vs shuffled order
    systems = [s for s in cfg["systems"] if s in set(t1.system)]
    fig, ax = plt.subplots(figsize=(vs.SINGLE_COL_IN, 2.3))
    w = 0.38
    data1 = []
    for j, s in enumerate(["everyday_test", "everyday_test_shuffled"]):
        for i, system in enumerate(systems):
            x = t1[(t1.system == system) & (t1.set == s)]
            if x.empty:
                continue
            m, sd = float(x.bleu4_mean.iloc[0]), float(x.bleu4_std.iloc[0] or 0)
            ax.bar(i + (j - 0.5) * w, m, w, yerr=sd, capsize=2, color=color[system], alpha=1.0 if j == 0 else 0.45,
                   edgecolor="black", linewidth=0.4, label=("English sign order" if j == 0 else "Shuffled sign order") if i == 0 else None)
            data1.append({"system": system, "set": s, "bleu4_mean": m, "bleu4_std": sd})
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels([label[s] for s in systems], rotation=15, ha="right")
    ax.set_ylabel("BLEU-4 (everyday test)")
    ax.legend(frameon=False, handlelength=1)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"{STEP}_fig1_everyday_{V}.{ext}", dpi=300)
    plt.close(fig)
    pd.DataFrame(data1).to_csv(fig_dir / "data" / f"{STEP}_fig1_everyday_{V}.csv", index=False)

    # ---------------- figure 2: dev curves (ASLG dev and everyday dev) for trained systems
    curves = []
    for name, (r, res) in loaded.items():
        h = paths["checkpoints"] / STEP / f"{name}_{V}" / "trainer_history.json"
        if h.exists():
            for e in json.loads(h.read_text()):
                for k, kind in [("eval_aslg_bleu", "aslg_dev"), ("eval_everyday_bleu", "everyday_dev")]:
                    if k in e:
                        curves.append({"system": r["system"], "seed": r["seed"], "epoch": e["epoch"], "kind": kind, "value": e[k]})
    if curves:
        cdf = pd.DataFrame(curves)
        cdf.to_csv(fig_dir / "data" / f"{STEP}_fig2_dev_curves_{V}.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(vs.FULL_WIDTH_IN, 2.2))
        for ax, kind, ylab in [(axes[0], "aslg_dev", "Dev BLEU (ASLG dev subset)"), (axes[1], "everyday_dev", "Dev BLEU (everyday dev, rule glosses)")]:
            for (system, seed), g in cdf[cdf.kind == kind].groupby(["system", "seed"]):
                ax.plot(g.epoch, g.value.astype(float), color=color[system], linewidth=0.8, marker="o", markersize=2.5,
                        label=label[system] if seed == min(cdf[cdf.system == system].seed) else None)
            ax.set_xlabel("Epoch"); ax.set_ylabel(ylab)
        axes[1].legend(frameon=False)
        for ax, lab in zip(axes, ["(a)", "(b)"]):
            ax.text(-0.15, 1.02, lab, transform=ax.transAxes, fontweight="bold")
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"{STEP}_fig2_dev_curves_{V}.{ext}", dpi=300)
        plt.close(fig)

    # ---------------- sanity check: the re-evaluated Step 4 baseline must match Step 4's own numbers
    sanity = {}
    from .common import find_path
    for r, res in loaded.values():
        if r["system"] == base:
            f = find_path(paths, f"results/step04/bart_base_s{r['seed']}_v2.json")
            if f is not None:
                old = json.loads(f.read_text())["metrics"]
                sanity[f"seed{r['seed']}"] = {s: [old.get(s, {}).get("bleu4"), res["metrics"].get(s, {}).get("bleu4")]
                                              for s in ["aslg_test", "everyday_test"]}
    summary = {"version": V, "report_script": __version__, "runs_found": sorted(loaded), "runs_missing": missing,
               "table1": t1.to_dict("records"), "paired_vs_baseline": pairs,
               "training_data": {n: res["meta"].get("training_data") for n, (r, res) in loaded.items()},
               "baseline_reproduction_check_step04_vs_step05_bleu4": sanity or "step04 result files not available here"}
    save_json(summary, res_dir / f"summary_{V}.json")
    ledger(paths, res_dir / f"summary_{V}.json", f"{STEP} notebook / sign_nlp.report_step05", "Step 5 tables and figures")
    print((tab_dir / f"{STEP}_table1_{V}.md").read_text())
    if not t2.empty:
        print((tab_dir / f"{STEP}_table2_paired_{V}.md").read_text())
    print("Baseline reproduction check (Step 4 vs Step 5 BLEU-4):", json.dumps(sanity))


if __name__ == "__main__":
    main()
