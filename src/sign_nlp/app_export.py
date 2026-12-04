"""Step 8.1a: export the app's language parts (n-gram LM + BART) and check they reproduce Step 7.

Usage:
    python -m sign_nlp.app_export --project <PROJECT_DIR> --config configs/step8_export_v1.yaml

Version: v1.
- LM: the Step 7 v2 choice (2-gram, Kneser-Ney with per-order discount from our counts), retrained on the same
  2,774 training-pool glosses, exported as a full table logP[previous sign][next sign] (JSON). The browser decodes
  with this table; check: decoding the Step 7 v2 dev and test lattices with the table must give the same signs
  as Step 7 (same sign error rate).
- BART: the Step 5 "all clean" model; seed chosen on dev (Step 7 v2: highest dev chrF on LM-rescored input).
  Check: translating Step 7 test glosses one at a time (as the app does) must give Step 7's translations.
- Writes everything to exports/step08/app_assets_v1/ (+ a model card README.md).
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import yaml

from sign_nlp.common import load_paths, find_path, save_json, ledger, log, sha256_file, lib_versions
from sign_nlp.data import load_set, prep_gloss
from sign_nlp.lm import KneserNeyLM, BOS, EOS
from text_utils import GLOSS_NAME

__version__ = "v1"


def decode_with_table(cands, logps, table, lam, k):
    """Same Viterbi as sign_nlp.lm.decode_lattice, but for a bigram table (this is what the browser runs)."""
    states = {BOS: (0.0, [])}
    for i in range(len(cands)):
        new = {}
        for st, (sc, path) in states.items():
            row = table[st]
            for w, rl in zip(cands[i][:k], logps[i][:k]):
                s2 = sc + rl + lam * row[w]
                if w not in new or s2 > new[w][0]:
                    new[w] = (s2, path + [w])
        states = new
    return max(states.values(), key=lambda v: v[0] + lam * table[v[1][-1]][EOS])[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    P = load_paths(a.project)
    cfg = yaml.safe_load((P["project"] / a.config).read_text())
    V, D = cfg["version"], cfg["data"]
    out = P["project"] / "exports" / "step08" / f"app_assets_{V}"
    out.mkdir(parents=True, exist_ok=True)
    res = P["results"] / "step08"
    res.mkdir(parents=True, exist_ok=True)
    summary = {"version": V, "script": __version__}

    # ---------------- inputs from earlier steps
    need = {"labels": "data/processed/asl_signs_labels_v1.json", "lm7": "results/step07/lm_rescore_v2.json",
            "lattices": "data/processed/step07_lattices_v2.jsonl", "decoded": "data/processed/step07_decoded_v2.csv"}
    found = {k: find_path(P, v) for k, v in need.items()}
    miss = [need[k] for k, v in found.items() if v is None]
    if miss:
        raise SystemExit(f"not found: {miss}. Kaggle: add the Step 6 and Step 7 (v2) notebook outputs as inputs.")
    labels = json.loads(Path(found["labels"]).read_text())
    gloss_names = [GLOSS_NAME.get(l, l.upper()) for l in labels]
    lm7 = json.loads(Path(found["lm7"]).read_text())
    ch = lm7["chosen"]
    if int(ch["order"]) != 2:
        raise SystemExit(f"this exporter writes a bigram table, but Step 7 chose a {ch['order']}-gram")

    # ---------------- LM: retrain exactly as Step 7 v2, export the full bigram table
    pool = load_set(P["processed"], "everyday_pool", D).sample(frac=1, random_state=0).reset_index(drop=True)
    train_sents = [g.split() for g in pool.iloc[cfg["step7"]["holdout_dev"]:]["gloss_raw"]]
    disc = ch["discount"] if ch["discount"] == "ney" else float(ch["discount"])
    lm = KneserNeyLM(2, disc, vocab=gloss_names).fit(train_sents)
    words = sorted(gloss_names)
    table = {h: {w: lm.logprob(w, [] if h == BOS else [h]) for w in words + [EOS]} for h in [BOS] + words}
    lm_file = out / f"lm_bigram_{V}.json"
    save_json({"order": 2, "discount": ch["discount"], "discounts_used": {str(k): v for k, v in lm.Dk.items()},
               "bos": BOS, "eos": EOS, "vocab": words, "train_sentences": len(train_sents),
               "logp": table}, lm_file)                       # full precision: rounding can flip near-ties
    tab = json.loads(lm_file.read_text())["logp"]                 # check with the table exactly as the app reads it

    lat = [json.loads(l) for l in Path(found["lattices"]).read_text().splitlines() if l.strip()]
    dec = pd.read_csv(found["decoded"], keep_default_na=False)
    lm_rows = dec[dec["set"].isin(["everyday_test_rec_lm", "everyday_dev_rec_lm"])]
    ref = {u.rsplit("_", 1)[0]: g for u, g in zip(lm_rows["uid"], lm_rows["gloss"])}
    same, ser_num, ser_den = 0, {"everyday_test": 0, "everyday_dev": 0}, {"everyday_test": 0, "everyday_dev": 0}
    for x in lat:
        hyp = decode_with_table(x["cands"], x["logps"], tab, float(ch["lambda"]), int(ch["k"]))
        same += " ".join(hyp) == ref[x["uid"]]
        ser_num[x["set"]] += sum(h != t for h, t in zip(hyp, x["gloss_true"])); ser_den[x["set"]] += len(x["gloss_true"])
    summary["lm"] = {"file": lm_file.name, "setting": ch, "same_decoding_as_step7_share": round(same / len(lat), 4),
                     "vocab_app": len(words), "vocab_step7": lm7.get("vocab"),
                     "dev_ser": round(100 * ser_num["everyday_dev"] / ser_den["everyday_dev"], 3),
                     "step7_dev_ser": ch["dev_ser"],
                     "test_ser": round(100 * ser_num["everyday_test"] / ser_den["everyday_test"], 2),
                     "step7_test_ser": lm7["test"]["ser_lm_mean"]}
    log(f"LM export check: {summary['lm']}")

    # ---------------- BART: seed chosen on dev, copied, and checked one sentence at a time
    rule = cfg["bart"]["choose_seed_by"]
    scores = {}
    for s in cfg["bart"]["seeds"]:
        f = find_path(P, f"results/step07/{cfg['bart']['step7_run']}_s{s}_v2.json")
        if f:
            m = json.loads(Path(f).read_text())["metrics"][rule["set"]]
            scores[s] = (m[rule["metric"]], m["bleu4"])
    seed = max(scores, key=lambda s: scores[s])
    ck = find_path(P, cfg["bart"]["checkpoint"].format(seed=seed))
    if ck is None:
        raise SystemExit("Step 5 BART checkpoint not found: add the Step 5 notebook output as input")
    bdir = out / "bart"
    if not (bdir / "config.json").exists():
        shutil.copytree(ck, bdir, dirs_exist_ok=True)
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(bdir)
    model = AutoModelForSeq2SeqLM.from_pretrained(bdir).to(device).eval()
    recs = json.loads(Path(find_path(P, f"results/step07/{cfg['bart']['step7_run']}_s{seed}_v2.json")).read_text())["records"]
    recs = [r for r in recs if r["set"] == "everyday_test_rec_oracle"][:cfg["bart"]["check_items"]]
    t0, agree, examples = time.time(), 0, []
    for r in recs:
        enc = tok(r["gloss"], max_length=D["max_source_len"], truncation=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            o = model.generate(**enc, num_beams=cfg["bart"]["num_beams"], max_new_tokens=cfg["bart"]["max_new_tokens"])
        h = tok.decode(o[0], skip_special_tokens=True)
        agree += h == r["hyp"]
        if len(examples) < 5:
            examples.append({"gloss": r["gloss"], "app": h, "step7": r["hyp"]})
    summary["bart"] = {"seed_scores_on_dev": {str(s): v for s, v in scores.items()}, "chosen_seed": seed,
                       "rule": rule, "source": str(ck), "one_at_a_time_same_as_step7_share": round(agree / len(recs), 4),
                       "items_checked": len(recs), "seconds_per_sentence": round((time.time() - t0) / len(recs), 3),
                       "device": str(device), "examples": examples}
    log(f"BART export check: { {k: v for k, v in summary['bart'].items() if k != 'examples'} }")

    # ---------------- labels, decoding settings, model card
    save_json([{"index": i, "label": l, "gloss": g} for i, (l, g) in enumerate(zip(labels, gloss_names))],
              out / f"labels_{V}.json")
    save_json({"version": V, "lm": {"file": lm_file.name, "order": 2, "k": int(ch["k"]), "lambda": float(ch["lambda"])},
               "bart": {"dir": "bart", "num_beams": cfg["bart"]["num_beams"], "max_new_tokens": cfg["bart"]["max_new_tokens"],
                        "max_source_len": D["max_source_len"], "lowercase_gloss": D["lowercase_gloss"]},
               "recognizer": cfg["recognizer"]}, out / f"app_config_{V}.json")
    (out / "README.md").write_text(cfg["model_card"])
    summary["files"] = {f.name: sha256_file(f) for f in out.iterdir() if f.is_file()}
    summary["versions"] = lib_versions()
    save_json(summary, res / f"export_summary_{V}.json")
    ledger(P, res / f"export_summary_{V}.json", "sign_nlp.app_export", "app assets: LM table + BART")
    ok = summary["lm"]["same_decoding_as_step7_share"] >= 0.999 and summary["bart"]["one_at_a_time_same_as_step7_share"] >= 0.9
    print(json.dumps(summary, indent=1)[:6000])
    print("\nEXPORT CHECKS PASSED" if ok else "\nEXPORT CHECK DIFFERENCE: send this output to Claude")


if __name__ == "__main__":
    main()
