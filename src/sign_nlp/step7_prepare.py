"""Step 7, part 1: realistic recognizer mistakes for every gloss sentence.

Usage:
    python -m sign_nlp.step7_prepare --project <PROJECT_DIR> --config configs/step7_v1.yaml

Version: v1. What it does:
1. Runs the Step 6 release recognizer on the VALIDATION and TEST signers' clips -> top-10 signs + log-probs
   per clip (and checks that the test accuracy equals the Step 6 number).
2. For each sign in a gloss sentence, picks a random real clip of that sign and uses the recognizer's
   output for that clip. So a sentence becomes a "lattice": for each position, 10 candidate signs with scores.
   - everyday TEST sentences use TEST-signer clips (people never seen anywhere before),
   - everyday DEV sentences and the noisy TRAINING glosses use VALIDATION-signer clips.
   This keeps the evaluation clean: nothing tuned or trained here has seen the test signers.
3. Writes noisy copies of the training pool (recognizer top-1 per sign) for the noise-trained BART.
Deterministic (fixed seeds); rerunning overwrites the same files with the same content.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sign_nlp.common import load_paths, find_path, save_json, ledger, log, run_meta, gpu_info
from sign_nlp.data import load_set
from text_utils import GLOSS_NAME

__version__ = "v1"


def predictions(P, cfg6_path, ck_path, index_csv, cache_dir, labels, split_names, topk):
    """Top-k predictions of the release recognizer for the clips of the given splits."""
    import torch
    from sign_rec.model import build_model
    from sign_rec.train_rec import predict
    from sign_nlp.common import precision_flags
    cfg6 = yaml.safe_load(Path(cfg6_path).read_text())
    df = pd.read_csv(index_csv)
    Xs, Ls, ids = [], [], []
    for s in sorted(Path(cache_dir).glob("shard_*_v1.npz")):
        with np.load(s) as z:
            keep = df.loc[df["sequence_id"].isin(z["sequence_id"]) & df["split"].isin(split_names)]
            pos = np.searchsorted(z["sequence_id"], keep["sequence_id"].to_numpy())
            Xs.append(z["X"][pos]); Ls.append(z["L"][pos].astype(np.int64)); ids.append(z["sequence_id"][pos])
    X, L, ids = np.concatenate(Xs), np.concatenate(Ls), np.concatenate(ids)
    meta = df.set_index("sequence_id").loc[ids].reset_index()
    ok = L > 0
    X, L, meta = X[ok], L[ok], meta[ok].reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pf = precision_flags()
    amp = torch.bfloat16 if pf["bf16"] else (torch.float16 if pf["fp16"] else None)
    model = build_model(len(labels), cfg6["systems"]["sign_rec"]["model"]).to(device)
    model.load_state_dict(torch.load(ck_path, map_location=device, weights_only=False)["model"])
    logp = predict(model, X, L, cfg6["data"]["seq_len"], 512, device, amp)
    top = np.argsort(-logp, axis=1)[:, :topk]
    out = meta[["sequence_id", "participant_id", "split", "sign", "label"]].copy()
    out["cand_labels"] = [list(map(int, r)) for r in top]
    out["cand_logps"] = [list(np.round(logp[i, r], 4).astype(float)) for i, r in enumerate(top)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    P = load_paths(a.project)
    cfg = yaml.safe_load((P["project"] / a.config).read_text())
    V, D, S = cfg["version"], cfg["data"], cfg["step7"]
    res = P["results"] / "step07"
    res.mkdir(parents=True, exist_ok=True)

    # ---------------- Step 6 artefacts (from the attached Step 6 notebook output)
    need = {"release": "models/step06/release_v1.json", "cfg6": "configs/step6_v1.yaml",
            "index": "data/processed/asl_signs_index_v1.csv", "labels": "data/processed/asl_signs_labels_v1.json",
            "shard": "data/cache/step06/shard_000_v1.npz", "summary6": "results/step06/summary_v1.json"}
    found = {k: find_path(P, v) for k, v in need.items()}
    miss = [need[k] for k, v in found.items() if v is None]
    if miss:
        raise SystemExit(f"Step 6 files not found: {miss}. Kaggle: Add Input > Your Work > Notebooks > "
                         "'Step 6 — Sign recognizer (v1)'.")
    release = json.loads(Path(found["release"]).read_text())
    rel = release["release_run"]
    ck = find_path(P, f"checkpoints/step06/{rel}_v1/best.pt")
    if ck is None:
        raise SystemExit(f"checkpoints/step06/{rel}_v1/best.pt not found in the Step 6 output")
    labels = json.loads(Path(found["labels"]).read_text())
    label2gloss = [GLOSS_NAME.get(l, l.upper()) for l in labels]
    gloss2label = {g: i for i, g in enumerate(label2gloss)}
    assert len(gloss2label) == len(labels), "two labels share a gloss name"
    log(f"release recognizer: {rel} ({ck}) | gpu={gpu_info()}")

    pred_file = res / f"recognizer_val_test_top{S['topk']}_{V}.pkl"
    if pred_file.exists():
        pr = pd.read_pickle(pred_file)
        log(f"recognizer predictions loaded from {pred_file.name}")
    else:
        pr = predictions(P, found["cfg6"], ck, found["index"], Path(found["shard"]).parent, labels, ["val", "test"], S["topk"])
        if a.smoke:
            pr = pr.groupby(["split", "label"]).head(3).reset_index(drop=True)
        else:
            pr.to_pickle(pred_file)
    acc = {}
    for sp in ("val", "test"):
        d = pr[pr["split"] == sp]
        acc[sp] = {"clips": len(d), "top1": round(100 * float(np.mean([c[0] == y for c, y in zip(d["cand_labels"], d["label"])])), 2),
                   "top5": round(100 * float(np.mean([y in c[:5] for c, y in zip(d["cand_labels"], d["label"])])), 2)}
    s6 = json.loads(Path(found["summary6"]).read_text())
    acc["step6_reported_test_top1"] = s6["per_run"][rel]["test"]["top1"]
    acc["reproduced"] = abs(acc["test"]["top1"] - acc["step6_reported_test_top1"]) < 0.05 if not a.smoke else None
    log(f"recognizer accuracy: {acc}")

    pools = {sp: {} for sp in ("val", "test")}
    for i, (sp, y) in enumerate(zip(pr["split"], pr["label"])):
        pools[sp].setdefault(int(y), []).append(i)
    cand_l, cand_p = pr["cand_labels"].tolist(), pr["cand_logps"].tolist()

    # ---------------- sentences
    ev = load_set(P["processed"], "everyday_test", D)
    pool = load_set(P["processed"], "everyday_pool", D).sample(frac=1, random_state=0).reset_index(drop=True)
    hold = S["holdout_dev"]
    dev, train_pool = pool.iloc[:hold], pool.iloc[hold:]       # identical split to Step 5 build_train
    unmapped = sorted({t for g in pd.concat([ev["gloss_raw"], pool["gloss_raw"]]) for t in g.split() if t not in gloss2label})
    if unmapped:
        raise SystemExit(f"gloss tokens with no recognizer label: {unmapped[:20]}")

    def lattice(tokens, signer_split, rng):
        cands, logps, top1 = [], [], []
        for t in tokens:
            choices = pools[signer_split].get(gloss2label[t])
            if not choices:
                raise SystemExit(f"no {signer_split} clip for sign {t}")
            j = choices[rng.integers(len(choices))]
            cands.append([label2gloss[c] for c in cand_l[j]]); logps.append(cand_p[j])
        return cands, logps

    lat = []
    for set_name, df, signer_split, code in (("everyday_test", ev, "test", 1), ("everyday_dev", dev, "val", 2)):
        for r in range(S["draws"]):
            rng = np.random.default_rng([S["seed"], code, r])
            for _, row in df.iterrows():
                toks = row["gloss_raw"].split()
                c, lp = lattice(toks, signer_split, rng)
                lat.append({"uid": f"{row['id']}_r{r}", "item_id": row["id"], "set": set_name, "draw": r,
                            "signers": signer_split, "gloss_true": toks, "english_norm": row["ref"],
                            "english": row.get("english", row["ref"]), "n_signs": int(row["n_signs"]),
                            "cands": c, "logps": lp})
    lat_file = P["processed"] / f"step07_lattices_{V}.jsonl"
    tmp = lat_file.with_name(lat_file.name + ".tmp")
    tmp.write_text("\n".join(json.dumps(x) for x in lat) + "\n")
    tmp.replace(lat_file)

    # ---------------- noisy copies of the training pool (validation signers, recognizer top-1)
    rows = []
    for c in range(S["noisy_copies"]):
        rng = np.random.default_rng([S["seed"], 3, c])
        for _, row in train_pool.iterrows():
            cands, _ = lattice(row["gloss_raw"].split(), "val", rng)
            rows.append({"id": row["id"], "copy": c, "gloss_true": row["gloss_raw"], "gloss_noisy": " ".join(x[0] for x in cands)})
    noisy = pd.DataFrame(rows)
    noisy_file = P["processed"] / f"everyday_pool_noisy_{V}.csv"
    noisy.to_csv(noisy_file.with_name(noisy_file.name + ".tmp"), index=False)
    noisy_file.with_name(noisy_file.name + ".tmp").replace(noisy_file)

    def ser(items, choose):
        err = tot = 0
        for x in items:
            hyp = choose(x)
            err += sum(h != t for h, t in zip(hyp, x["gloss_true"])); tot += len(x["gloss_true"])
        return round(100 * err / tot, 2)
    stats = {}
    for set_name in ("everyday_test", "everyday_dev"):
        items = [x for x in lat if x["set"] == set_name]
        stats[set_name] = {"lattices": len(items), "sign_error_rate_top1": ser(items, lambda x: [c[0] for c in x["cands"]]),
                           "correct_sign_in_top_k": {k: round(100 * float(np.mean([t in c[:k] for x in items for t, c in zip(x["gloss_true"], x["cands"])])), 2)
                                                     for k in (1, 3, 5, 10)},
                           "sentences_fully_right_top1": round(100 * float(np.mean([all(c[0] == t for t, c in zip(x["gloss_true"], x["cands"])) for x in items])), 2)}
    nt = [(t, n) for g, h in zip(noisy["gloss_true"], noisy["gloss_noisy"]) for t, n in zip(g.split(), h.split())]
    summary = {"version": V, "script": __version__, "release_recognizer": rel, "recognizer_accuracy": acc,
               "lattice_stats": stats, "draws": S["draws"], "topk": S["topk"],
               "noisy_training_pool": {"pairs": len(noisy), "copies": int(noisy["copy"].nunique()),
                                       "sign_error_rate": round(100 * float(np.mean([t != n for t, n in nt])), 2)},
               "files": {"lattices": lat_file.name, "noisy_pool": noisy_file.name},
               "meta": run_meta(cfg, [found["release"], ck, found["index"]])}
    out = res / (f"smoke_prepare_summary_{V}.json" if a.smoke else f"prepare_summary_{V}.json")
    save_json(summary, out)
    if not a.smoke:
        ledger(P, out, "sign_nlp.step7_prepare", "recognizer lattices + noisy training pool")
    log(json.dumps({k: summary[k] for k in ("recognizer_accuracy", "lattice_stats", "noisy_training_pool")}, indent=1))


if __name__ == "__main__":
    main()
