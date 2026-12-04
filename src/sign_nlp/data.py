"""Loading and preparing the test and training data for gloss -> English.

Version: v1.
ASLG-PC12 facts checked on the real files (Step 2, 2026-11-18): 81,092 pairs after
de-duplication; 92.3% of rows contain prefixed gloss tokens such as X-WE, DESC-CLEARLY.
Everyday test set facts (Step 3 v3, 2026-11-19): 270 hand-checked pairs, 2-6 signs each.
"""
import re
from pathlib import Path

import pandas as pd

from text_utils import normalize_text

__version__ = "v5"

ASLG_FILES = {"aslg_train": "aslg_train.csv", "aslg_dev": "aslg_dev.csv", "aslg_test": "aslg_test.csv"}
EVERYDAY_FILE = "everyday_test_{version}.csv"
POOL_FILE = "everyday_pool_no_test_{version}.csv"   # Step 3: 3,074 rule-glossed everyday pairs, NOT hand-checked
DECODED_FILE = "step07_decoded_{version}.csv"       # Step 7: oracle / recognizer top-1 / LM-rescored glosses


def shuffle_gloss(gloss, rng, tries=10):
    """Random sign order (Moryossef et al. 2021, random permutation). Tries to return a different order."""
    toks = str(gloss).split()
    if len(toks) < 2:
        return gloss
    for _ in range(tries):
        perm = toks[:]
        rng.shuffle(perm)
        if perm != toks:
            return " ".join(perm)
    return " ".join(perm)


def strip_prefixes(gloss, prefixes):
    """Remove ASLG prefix markers, e.g. X-WE -> WE, DESC-CLEARLY -> CLEARLY (as in Yin & Read 2020)."""
    if not prefixes:
        return gloss
    pat = re.compile(r"\b(?:" + "|".join(map(re.escape, prefixes)) + r")-")
    return pat.sub("", gloss)


def prep_gloss(gloss, data_cfg, for_llm=False):
    g = strip_prefixes(str(gloss), data_cfg.get("aslg_strip_prefixes", []))
    g = re.sub(r"\s+", " ", g).strip()
    if data_cfg.get("lowercase_gloss", True) and not for_llm:
        g = g.lower()  # pretrained BPE vocabularies know lowercase words; uppercase splits into many pieces
    return g


def load_set(processed_dir, name, data_cfg):
    """Return a DataFrame with columns: id, set, gloss_raw, ref, n_signs (everyday only)."""
    processed_dir = Path(processed_dir)
    if name in ASLG_FILES:
        df = pd.read_csv(processed_dir / ASLG_FILES[name], keep_default_na=False)
        out = pd.DataFrame({"id": [f"{name}_{i:05d}" for i in range(len(df))], "set": name,
                            "gloss_raw": df["gloss"], "ref": df["text"].map(normalize_text)})
    elif name == "everyday_test":
        f = processed_dir / EVERYDAY_FILE.format(version=data_cfg["everyday_version"])
        df = pd.read_csv(f, keep_default_na=False)
        out = pd.DataFrame({"id": df["item_id"], "set": name, "gloss_raw": df["gloss"],
                            "ref": df["english_norm"].map(normalize_text), "english": df["english"],
                            "n_signs": df["n_signs"]})
    elif name == "everyday_test_shuffled":
        # Same 270 items with the signs in a random (seeded) order: tests robustness to word order,
        # because real ASL order often differs from English order.
        import random as _r
        base = load_set(processed_dir, "everyday_test", data_cfg)
        rng = _r.Random(12345)
        base["gloss_raw"] = [shuffle_gloss(g, rng) for g in base["gloss_raw"]]
        base["set"] = name
        base["id"] = [f"{i}_shuf" for i in base["id"]]
        return base
    elif name == "everyday_pool":
        f = processed_dir / POOL_FILE.format(version=data_cfg["everyday_version"])
        df = pd.read_csv(f, keep_default_na=False)
        out = pd.DataFrame({"id": [f"pool_{t}" for t in df["tatoeba_id"]], "set": name, "gloss_raw": df["gloss"],
                            "ref": df["english_norm"].map(normalize_text), "english": df["english"], "n_signs": df["n_signs"]})
    elif name.startswith(("everyday_test_rec_", "everyday_dev_rec_")):
        # Step 7: the 270 everyday test sentences as the recognizer saw them (3 random draws of real
        # test-signer clips per sentence), decoded as oracle / top-1 / LM-rescored (sign_nlp.lm_rescore).
        f = processed_dir / DECODED_FILE.format(version=data_cfg["step7_version"])
        df = pd.read_csv(f, keep_default_na=False)
        df = df[df["set"] == name]
        out = pd.DataFrame({"id": df["uid"], "set": name, "gloss_raw": df["gloss"],
                            "ref": df["english_norm"].map(normalize_text), "english": df["english"],
                            "n_signs": df["n_signs"], "draw": df["draw"]})
    else:
        raise SystemExit(f"unknown data set {name}")
    for col in ("gloss_raw", "ref", "english"):
        if col in out:  # the first ASLG row starts with an invisible byte-order mark (seen in Colab, 2026-11-19)
            out[col] = out[col].astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    if out.empty:
        raise SystemExit(f"data set {name} is empty: check {processed_dir}")
    return out


def data_files(processed_dir, data_cfg):
    processed_dir = Path(processed_dir)
    files = [processed_dir / f for f in ASLG_FILES.values()] + \
            [processed_dir / EVERYDAY_FILE.format(version=data_cfg["everyday_version"])]
    extra = [processed_dir / POOL_FILE.format(version=data_cfg["everyday_version"])]
    if data_cfg.get("step7_version"):
        extra += [processed_dir / DECODED_FILE.format(version=data_cfg["step7_version"]),
                  processed_dir / f"everyday_pool_noisy_{data_cfg['step7_version']}.csv"]
    return files + [f for f in extra if f.exists()]


def build_train(processed_dir, data_cfg, seed):
    """ASLG train (+ optional everyday pool). Returns (train_df, everyday_dev_df or None, info).

    data_cfg["extra_train"] (optional):
      source: everyday_pool
      holdout_dev: 300       # pool items kept OUT of training, only for logging everyday dev BLEU
      copies: 5              # each pool pair appears this many times (upsampling)
      shuffled_copies: 0     # how many of those copies get a random sign order
      noise_file: ...        # Step 7 v1: ALL copies use recognizer-noisy glosses (no clean everyday copy)
      noisy_copies: 0        # Step 7 v2: ADD this many noisy copies on top of the clean ones (clean + noisy,
      noisy_shuffled_copies: 0   #  as in Martucci et al. 2021); how many of the noisy copies are also shuffled
    The holdout split and the shuffles use fixed seeds (0), so every training seed sees the same data.
    """
    import random as _r
    train = load_set(processed_dir, "aslg_train", data_cfg)
    ex = data_cfg.get("extra_train")
    if not ex:
        return train, None, {"aslg_pairs": len(train), "extra_pairs": 0}
    pool = load_set(processed_dir, ex["source"], data_cfg)
    pool = pool.sample(frac=1, random_state=0).reset_index(drop=True)
    dev = pool.iloc[:ex["holdout_dev"]].copy()
    dev["set"] = "everyday_dev"
    use = pool.iloc[ex["holdout_dev"]:]
    rng = _r.Random(0)
    noisy = None
    if ex.get("noise_file"):
        # Step 7: each copy's glosses as the recognizer would output them (top-1 of a real clip of a
        # VALIDATION signer per sign; sign_nlp.step7_prepare). Copy c uses noisy version c.
        nf = pd.read_csv(processed_dir / ex["noise_file"], keep_default_na=False)
        noisy = {(i, int(c)): g for i, c, g in zip(nf["id"], nf["copy"], nf["gloss_noisy"])}
    extra_noisy = int(ex.get("noisy_copies", 0))
    parts = []
    for c in range(ex["copies"]):
        part = use.copy()
        if noisy is not None and not extra_noisy:
            part["gloss_raw"] = [noisy[(i, c)] for i in part["id"]]
        part["id"] = [f"{i}_c{c}" for i in part["id"]]
        if c >= ex["copies"] - ex.get("shuffled_copies", 0):
            part["gloss_raw"] = [shuffle_gloss(g, rng) for g in part["gloss_raw"]]
        parts.append(part)
    for c in range(extra_noisy):                     # v2: noisy copies added to the clean ones
        part = use.copy()
        part["gloss_raw"] = [noisy[(i, c)] for i in part["id"]]
        part["id"] = [f"{i}_n{c}" for i in part["id"]]
        if c >= extra_noisy - ex.get("noisy_shuffled_copies", 0):
            part["gloss_raw"] = [shuffle_gloss(g, rng) for g in part["gloss_raw"]]
        parts.append(part)
    extra = pd.concat(parts, ignore_index=True)
    out = pd.concat([train, extra], ignore_index=True)
    info = {"aslg_pairs": len(train), "pool_pairs_used": len(use), "pool_dev_heldout": len(dev),
            "copies": ex["copies"], "shuffled_copies": ex.get("shuffled_copies", 0), "extra_pairs": len(extra),
            "noisy_glosses": "all copies" if (noisy and not extra_noisy) else (f"{extra_noisy} extra noisy copies" if extra_noisy else False),
            "extra_share": round(len(extra) / len(out), 3)}
    return out, dev, info


def seeded_subset(df, n, seed):
    """Seeded random subset, never the first N rows (§10, §22)."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


# Known gloss-rule traps found while labelling Step 3 (2026-11-19). Used only to report
# results on the subset WITHOUT these patterns as a robustness check; the primary result
# is always the full everyday test set (decided before any model was trained).
TRAP_PATTERNS = {
    "up": r"\bup\b",
    "going_to": r"\bgoing to\b",
    "like_or_look": r"\b(like|likes|look|looks|looked)\b",
    "her_his_hers": r"\b(her|his|hers)\b",
    "sentence_starts_with_it": r"^(it|it's|it’s)\b",
    "can_as_noun": r"\b(the|a) can\b",
}


def trap_flags(english):
    e = str(english).lower()
    return [k for k, pat in TRAP_PATTERNS.items() if re.search(pat, e)]
