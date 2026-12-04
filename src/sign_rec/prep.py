"""Read the 94k Kaggle asl-signs parquet files once, keep 95 landmarks (x, y), save compact shards.

Usage:
    python -m sign_rec.prep --project <PROJECT_DIR> --config configs/step6_v1.yaml [--smoke]

Version: v1.
- Split is by PARTICIPANT (signer-independent): the val and test signers are never seen in training,
  like the friends who will use the demo. Seeded, saved to data/processed/asl_signs_index_v1.csv.
- Clips longer than max_frames are sampled down evenly (features.resample_index).
- Resumable: each shard is written atomically; finished shards are skipped on a rerun.
- Uses all CPU cores (process pool), works on Linux, macOS and Windows.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sign_nlp.common import load_paths, save_json, sha256_file, log, ledger, run_meta
from sign_rec.features import read_parquet_xy, resample_index, N_POINTS, __version__ as FEAT_VERSION

__version__ = "v1"


def find_asl_dir(cfg_dir=None):
    """Folder that holds train.csv + sign_to_prediction_index_map.json (Kaggle mounts it in different places)."""
    cands = []
    if cfg_dir:
        cands.append(Path(cfg_dir))
    if os.environ.get("ASL_SIGNS_DIR"):
        cands.append(Path(os.environ["ASL_SIGNS_DIR"]))
    root = Path("/kaggle/input")
    if root.exists():
        for depth in ("*", "*/*", "*/*/*", "*/*/*/*"):
            cands += [p.parent for p in root.glob(f"{depth}/sign_to_prediction_index_map.json")]
    for c in cands:
        if (c / "train.csv").exists() and (c / "sign_to_prediction_index_map.json").exists():
            return c
    raise SystemExit("asl-signs data not found. Kaggle: Add Input > Competitions > "
                     "'Google - Isolated Sign Language Recognition'. Elsewhere: set ASL_SIGNS_DIR.")


def build_index(asl_dir, data_cfg):
    df = pd.read_csv(asl_dir / "train.csv")
    label_map = json.loads((asl_dir / "sign_to_prediction_index_map.json").read_text())
    df["label"] = df["sign"].map(label_map).astype(int)
    parts = sorted(df["participant_id"].unique().tolist())
    rng = np.random.default_rng(data_cfg["split_seed"])
    order = [int(p) for p in rng.permutation(parts)]
    n_te, n_va = data_cfg["n_test_participants"], data_cfg["n_val_participants"]
    test_p, val_p = order[:n_te], order[n_te:n_te + n_va]
    df["split"] = np.where(df["participant_id"].isin(test_p), "test",
                           np.where(df["participant_id"].isin(val_p), "val", "train"))
    df = df.sort_values("sequence_id").reset_index(drop=True)
    return df, label_map, {"test_participants": test_p, "val_participants": val_p,
                           "train_participants": [p for p in order if p not in test_p + val_p]}


def _one(args):
    path, max_frames = args
    try:
        fr = read_parquet_xy(path)
    except Exception as e:                      # a broken file must not kill the whole pass
        return None, 0, f"{type(e).__name__}: {e}"
    n = len(fr)
    if n > max_frames:
        fr = fr[resample_index(n, max_frames)]
    return fr.astype(np.float16), n, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((Path(a.project) / a.config).read_text())
    P = load_paths(a.project)
    D, V = cfg["data"], cfg["version"]
    asl_dir = find_asl_dir(D.get("asl_signs_dir"))
    log(f"asl-signs data: {asl_dir}")

    df, label_map, split_info = build_index(asl_dir, D)
    idx_file = P["processed"] / f"asl_signs_index_{V}.csv"
    full_counts = df["split"].value_counts().to_dict()
    labels = [None] * len(label_map)
    for name, i in label_map.items():
        labels[i] = name
    if a.smoke:
        df = df.sample(n=min(cfg["smoke"]["n_sequences"], len(df)), random_state=0).sort_values("sequence_id")
        df = df.reset_index(drop=True)
        cache = P["scratch"] / "smoke/cache/step06"
        idx_file = P["scratch"] / f"smoke/asl_signs_index_{V}.csv"
    else:
        cache = P["project"] / "data/cache/step06"
    cache.mkdir(parents=True, exist_ok=True)
    idx_file.parent.mkdir(parents=True, exist_ok=True)
    save_json(labels, idx_file.parent / f"asl_signs_labels_{V}.json")      # index -> sign name (Kaggle's order)

    counts = df["split"].value_counts().to_dict()
    log(f"sequences {len(df):,} | signs {df['label'].nunique()} | participants {df['participant_id'].nunique()} | "
        f"split {counts} | test signers {split_info['test_participants']} | val signers {split_info['val_participants']}")

    S, maxf = D["prep_shard_size"], D["max_frames"]
    n_shards = (len(df) + S - 1) // S
    workers = max(1, (os.cpu_count() or 2))
    t0 = time.time()
    n_frames_all, errors = np.zeros(len(df), dtype=np.int32), []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k in range(n_shards):
            out = cache / f"shard_{k:03d}_{V}.npz"
            part = df.iloc[k * S:(k + 1) * S]
            if out.exists():
                with np.load(out) as z:
                    n_frames_all[k * S:k * S + len(part)] = z["n_raw"]
                continue
            jobs = [(str(asl_dir / p), maxf) for p in part["path"]]
            X = np.full((len(part), maxf, N_POINTS, 2), np.nan, dtype=np.float16)
            L = np.zeros(len(part), dtype=np.int16)
            n_raw = np.zeros(len(part), dtype=np.int32)
            for i, (fr, n, err) in enumerate(ex.map(_one, jobs, chunksize=32)):
                if err:
                    errors.append({"sequence_id": int(part["sequence_id"].iloc[i]), "error": err})
                    continue
                X[i, :len(fr)] = fr
                L[i], n_raw[i] = len(fr), n
            tmp = cache / f"shard_{k:03d}_{V}.tmp.npz"
            np.savez(tmp, X=X, L=L, n_raw=n_raw, sequence_id=part["sequence_id"].to_numpy())
            tmp.replace(out)
            n_frames_all[k * S:k * S + len(part)] = n_raw
            done = k + 1
            el = time.time() - t0
            log(f"  shard {done}/{n_shards} written ({el / 60:.1f} min, about {el / done * (n_shards - done) / 60:.1f} min left)")

    df["n_frames"] = n_frames_all
    df["row"] = np.arange(len(df))
    tmp = idx_file.with_name(idx_file.name + ".tmp")
    df[["row", "sequence_id", "participant_id", "sign", "label", "split", "n_frames", "path"]].to_csv(tmp, index=False)
    tmp.replace(idx_file)
    nf = df["n_frames"]
    summary = {"version": V, "prep_version": __version__, "features_version": FEAT_VERSION, "smoke": a.smoke,
               "asl_dir": str(asl_dir), "n_sequences": len(df), "n_signs": int(df["label"].nunique()),
               "n_participants": int(df["participant_id"].nunique()), "split_counts": counts, "full_split_counts": full_counts, **split_info,
               "frames": {"mean": round(float(nf.mean()), 1), "median": float(nf.median()), "p95": float(nf.quantile(.95)),
                          "max": int(nf.max()), "share_longer_than_max_frames": round(float((nf > maxf).mean()), 4),
                          "share_longer_than_seq_len": round(float((nf > D["seq_len"]).mean()), 4)},
               "points_per_frame": N_POINTS, "n_shards": n_shards, "read_errors": errors[:50], "n_read_errors": len(errors),
               "minutes": round((time.time() - t0) / 60, 1),
               "meta": run_meta({"data": D}, [asl_dir / "train.csv", asl_dir / "sign_to_prediction_index_map.json"])}
    out_json = (P["scratch"] / "smoke" if a.smoke else P["results"] / "step06") / f"prep_summary_{V}.json"
    save_json(summary, out_json)
    if not a.smoke:
        ledger(P, out_json, "sign_rec.prep", "asl-signs preprocessing + participant split")
    log(f"done: {json.dumps({k: summary[k] for k in ('n_sequences', 'split_counts', 'frames', 'n_read_errors', 'minutes')})}")


if __name__ == "__main__":
    main()
