"""Step 7, part 2: n-gram language model rescoring of the recognizer output.

Usage:
    python -m sign_nlp.lm_rescore --project <PROJECT_DIR> --config configs/step7_v1.yaml

Version: v1.
- Trains Kneser-Ney n-gram LMs (orders 1-3) on the everyday TRAINING pool glosses (2,774 sentences; the same
  sentences BART saw in Step 5) and reports perplexity on the dev and test glosses (course topic: perplexity).
- v2: the Kneser-Ney discount is also compared on dev: the common default 0.75 vs. "ney" = estimated per order
  from our own counts (Ney, Essen & Kneser 1994). Dev lattices are decoded too (for choosing BART systems on dev).
- Tunes the LM weight (lambda), the number of candidates per sign (k) and the n-gram order on the DEV lattices
  (validation signers), choosing the lowest sign error rate. The test lattices are decoded once, with the chosen setting.
- Writes data/processed/step07_decoded_v1.csv: for every test lattice the gloss from (a) the truth (oracle),
  (b) the recognizer's top-1, (c) LM rescoring. Step 7 BART runs translate these three inputs.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sign_nlp.common import load_paths, save_json, ledger, log, run_meta
from sign_nlp.data import load_set
from sign_nlp.lm import KneserNeyLM, decode_lattice
from text_utils import GLOSS_NAME

__version__ = "v2"


def ser(items, hyps):
    err = sum(sum(h != t for h, t in zip(hy, x["gloss_true"])) for x, hy in zip(items, hyps))
    return 100 * err / sum(len(x["gloss_true"]) for x in items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    P = load_paths(a.project)
    cfg = yaml.safe_load((P["project"] / a.config).read_text())
    V, D, S, G = cfg["version"], cfg["data"], cfg["step7"], cfg["lm"]
    res = P["results"] / "step07"
    res.mkdir(parents=True, exist_ok=True)

    lat = [json.loads(l) for l in (P["processed"] / f"step07_lattices_{V}.jsonl").read_text().splitlines() if l.strip()]
    dev = [x for x in lat if x["set"] == "everyday_dev"]
    test = [x for x in lat if x["set"] == "everyday_test"]
    pool = load_set(P["processed"], "everyday_pool", D).sample(frac=1, random_state=0).reset_index(drop=True)
    train_sents = [g.split() for g in pool.iloc[S["holdout_dev"]:]["gloss_raw"]]       # same split as Step 5
    labels_vocab = sorted({c for x in lat for cc in x["cands"] for c in cc} | {t for s in train_sents for t in s})
    log(f"LM training sentences {len(train_sents)} | dev lattices {len(dev)} | test lattices {len(test)} | vocab {len(labels_vocab)}")

    # ---------------- perplexity (course topic): unigram / bigram / trigram
    dev_true = [x["gloss_true"] for x in dev if x["draw"] == 0]
    test_true = [x["gloss_true"] for x in test if x["draw"] == 0]
    lms, ppl, ney_d = {}, {}, {}
    discounts = G["discounts"]
    for d in discounts:
        for n in (1, 2, 3):
            lm_ = KneserNeyLM(n, d, vocab=labels_vocab).fit(train_sents)
            lms[(n, str(d))] = lm_
            ppl[f"{n}-gram, D={d}"] = {"train": round(lm_.perplexity(train_sents), 2), "dev": round(lm_.perplexity(dev_true), 2),
                                       "test": round(lm_.perplexity(test_true), 2)}
            if d == "ney":
                ney_d[f"{n}-gram"] = {f"order {k}": round(v, 4) for k, v in sorted(lm_.Dk.items())}
                if getattr(lm_, "ney_fallback", []):
                    ney_d[f"{n}-gram"]["fallback_0.75_at_orders"] = lm_.ney_fallback
    ppl["uniform (no LM)"] = {"train": lm_.V, "dev": lm_.V, "test": lm_.V}
    log(f"discounts estimated from our counts (Ney et al. 1994): {ney_d}")
    log(f"perplexity: {ppl}")

    # ---------------- tune on DEV lattices (validation signers)
    grid = []
    top1_dev = ser(dev, [[c[0] for c in x["cands"]] for x in dev])
    for d in discounts:
        for n in G["orders"]:
            for k in G["ks"]:
                for lam in G["lambdas"]:
                    hyps = [decode_lattice(x["cands"], x["logps"], lms[(n, str(d))], lam, k) for x in dev]
                    grid.append({"discount": str(d), "order": n, "k": k, "lambda": lam, "dev_ser": round(ser(dev, hyps), 3)})
    best = min(grid, key=lambda g: (g["dev_ser"], g["lambda"], g["k"], g["order"], g["discount"]))
    best_by_discount = {str(d): min((g for g in grid if g["discount"] == str(d)), key=lambda g: g["dev_ser"]) for d in discounts}
    log(f"best per discount on dev: {best_by_discount}")
    log(f"dev: top-1 SER {top1_dev:.2f} | best {best}")
    with open(res / f"lm_grid_{V}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0])); w.writeheader(); w.writerows(grid)

    # ---------------- decode TEST once with the chosen setting
    lm = lms[(best["order"], best["discount"])]
    rows, per_draw = [], []
    for r in sorted({x["draw"] for x in test}):
        items = [x for x in test if x["draw"] == r]
        h1 = [[c[0] for c in x["cands"]] for x in items]
        hl = [decode_lattice(x["cands"], x["logps"], lm, best["lambda"], best["k"]) for x in items]
        per_draw.append({"draw": r, "ser_top1": round(ser(items, h1), 2), "ser_lm": round(ser(items, hl), 2),
                         "sentences_right_top1": round(100 * float(np.mean([h == x["gloss_true"] for h, x in zip(h1, items)])), 2),
                         "sentences_right_lm": round(100 * float(np.mean([h == x["gloss_true"] for h, x in zip(hl, items)])), 2),
                         "lm_fixed_signs": int(sum((a_ != t) and (b_ == t) for x, a, b in zip(items, h1, hl)
                                                   for a_, b_, t in zip(a, b, x["gloss_true"]))),
                         "lm_broke_signs": int(sum((a_ == t) and (b_ != t) for x, a, b in zip(items, h1, hl)
                                                   for a_, b_, t in zip(a, b, x["gloss_true"])))})
        for x, a_, b_ in zip(items, h1, hl):
            base = {"item_id": x["item_id"], "draw": r, "english_norm": x["english_norm"], "english": x["english"],
                    "n_signs": x["n_signs"], "gloss_true": " ".join(x["gloss_true"])}
            if r == 0:
                rows.append({**base, "set": "everyday_test_rec_oracle", "uid": f"{x['item_id']}_oracle", "gloss": " ".join(x["gloss_true"])})
            rows.append({**base, "set": "everyday_test_rec_top1", "uid": f"{x['uid']}_top1", "gloss": " ".join(a_)})
            rows.append({**base, "set": "everyday_test_rec_lm", "uid": f"{x['uid']}_lm", "gloss": " ".join(b_)})
    for x in dev:                                  # dev: for choosing BART systems on dev (validation signers)
        a_ = [c[0] for c in x["cands"]]
        b_ = decode_lattice(x["cands"], x["logps"], lm, best["lambda"], best["k"])
        base = {"item_id": x["item_id"], "draw": x["draw"], "english_norm": x["english_norm"], "english": x["english"],
                "n_signs": x["n_signs"], "gloss_true": " ".join(x["gloss_true"])}
        if x["draw"] == 0:
            rows.append({**base, "set": "everyday_dev_rec_oracle", "uid": f"{x['item_id']}_oracle", "gloss": " ".join(x["gloss_true"])})
        rows.append({**base, "set": "everyday_dev_rec_top1", "uid": f"{x['uid']}_top1", "gloss": " ".join(a_)})
        rows.append({**base, "set": "everyday_dev_rec_lm", "uid": f"{x['uid']}_lm", "gloss": " ".join(b_)})
    dec = pd.DataFrame(rows)
    out_csv = P["processed"] / f"step07_decoded_{V}.csv"
    dec.to_csv(out_csv.with_name(out_csv.name + ".tmp"), index=False)
    out_csv.with_name(out_csv.name + ".tmp").replace(out_csv)
    log(f"test per draw: {per_draw}")

    # examples where the LM changed the result (first draw), for the report
    ex = dec[(dec["draw"] == 0) & dec["set"].isin(["everyday_test_rec_top1", "everyday_test_rec_lm"])]
    piv = ex.pivot_table(index=["item_id", "gloss_true", "english"], columns="set", values="gloss", aggfunc="first").reset_index()
    piv = piv[piv["everyday_test_rec_top1"] != piv["everyday_test_rec_lm"]]
    fixed = piv[piv["everyday_test_rec_lm"] == piv["gloss_true"]].head(8)
    broke = piv[piv["everyday_test_rec_top1"] == piv["gloss_true"]].head(4)
    m = lambda v: float(np.mean(v))
    summary = {"version": V, "script": __version__, "lm_training_sentences": len(train_sents), "vocab": len(labels_vocab),
               "perplexity": ppl, "ney_discounts": ney_d, "best_per_discount_on_dev": best_by_discount,
               "dev_top1_ser": round(top1_dev, 2), "chosen": best,
               "test": {"ser_top1_mean": round(m([d["ser_top1"] for d in per_draw]), 2),
                        "ser_lm_mean": round(m([d["ser_lm"] for d in per_draw]), 2),
                        "sentences_right_top1_mean": round(m([d["sentences_right_top1"] for d in per_draw]), 2),
                        "sentences_right_lm_mean": round(m([d["sentences_right_lm"] for d in per_draw]), 2),
                        "per_draw": per_draw},
               "examples_fixed": fixed.to_dict("records"), "examples_broken": broke.to_dict("records"),
               "meta": run_meta(cfg, [P["processed"] / f"step07_lattices_{V}.jsonl"])}
    save_json(summary, res / f"lm_rescore_{V}.json")
    ledger(P, res / f"lm_rescore_{V}.json", "sign_nlp.lm_rescore", f"LM rescoring: test SER {summary['test']['ser_top1_mean']} -> {summary['test']['ser_lm_mean']}")
    log(json.dumps({k: summary[k] for k in ("perplexity", "ney_discounts", "best_per_discount_on_dev", "dev_top1_ser", "chosen", "test")}, indent=1))


if __name__ == "__main__":
    main()
