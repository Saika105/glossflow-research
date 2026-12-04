"""One shared metric function for every system (Training Guide §14).

Version: v1. Hypotheses and references are both normalized with text_utils.normalize_text
(lowercase, spaces around punctuation, like ASLG-PC12) before scoring.
BLEU-n is the usual cumulative BLEU (geometric mean of 1..n-gram precisions), sacrebleu, 13a tokenizer.
"""
import logging
import random

from text_utils import normalize_text

# Our references and outputs are both normalized the same way ("it is hot ."), so sacrebleu's
# "tokenized period" warning does not apply. It was printed on every score call and flooded the
# Kaggle log (thousands of lines from the bootstrap), hiding the progress lines (2026-11-19).
logging.getLogger("sacrebleu").setLevel(logging.ERROR)

__version__ = "v3"

_METEOR_OK = None


def _meteor_available():
    global _METEOR_OK
    if _METEOR_OK is None:
        try:
            import nltk
            from nltk.translate.meteor_score import meteor_score
            try:
                nltk.data.find("corpora/wordnet")
            except LookupError:
                nltk.download("wordnet", quiet=True)
                nltk.download("omw-1.4", quiet=True)
            meteor_score([["a", "dog", "runs"]], ["the", "cat", "sleeps"])  # different words -> needs WordNet
            _METEOR_OK = True
        except Exception as e:  # loud, not silent (§12)
            print(f"WARNING: METEOR unavailable ({type(e).__name__}: {e}); it will be reported as null")
            _METEOR_OK = False
    return _METEOR_OK


def corpus_bleu_chrf(hyps, refs):
    from sacrebleu.metrics import BLEU, CHRF
    out = {}
    for n in (1, 2, 3, 4):
        out[f"bleu{n}"] = round(BLEU(max_ngram_order=n).corpus_score(hyps, [refs]).score, 2)
    out["chrf"] = round(CHRF().corpus_score(hyps, [refs]).score, 2)
    return out


def compute_metrics(records):
    """records: list of dicts with 'hyp' and 'ref'. Returns corpus-level scores (0-100)."""
    hyps = [normalize_text(r["hyp"]) for r in records]
    refs = [normalize_text(r["ref"]) for r in records]
    m = {"n": len(records)}
    if not records:
        return m
    m.update(corpus_bleu_chrf(hyps, refs))
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    m["rougeL"] = round(100 * sum(sc.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)) / len(refs), 2)
    if _meteor_available():
        from nltk.translate.meteor_score import meteor_score
        m["meteor"] = round(100 * sum(meteor_score([r.split()], h.split()) for h, r in zip(hyps, refs)) / len(refs), 2)
    else:
        m["meteor"] = None
    m["exact_match"] = round(100 * sum(h == r for h, r in zip(hyps, refs)) / len(refs), 2)
    m["empty_outputs"] = sum(1 for h in hyps if not h)
    return m


def bootstrap_ci(records, n_boot=1000, seed=0, alpha=0.05):
    """95% bootstrap intervals for BLEU-4 and chrF, resampling items (§14)."""
    from sacrebleu.metrics import BLEU, CHRF
    hyps = [normalize_text(r["hyp"]) for r in records]
    refs = [normalize_text(r["ref"]) for r in records]
    rng = random.Random(seed)
    bleu, chrf = BLEU(), CHRF()
    vals = {"bleu4": [], "chrf": []}
    n = len(records)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        h = [hyps[i] for i in idx]
        r = [refs[i] for i in idx]
        vals["bleu4"].append(bleu.corpus_score(h, [r]).score)
        vals["chrf"].append(chrf.corpus_score(h, [r]).score)
    out = {}
    for k, v in vals.items():
        v.sort()
        out[k] = [round(v[int(alpha / 2 * n_boot)], 2), round(v[int((1 - alpha / 2) * n_boot) - 1], 2)]
    out["n_boot"] = n_boot
    return out


def paired_bootstrap(records_a, records_b, n_boot=1000, seed=0):
    """Paired bootstrap (Koehn 2004): resample the SAME items for both systems.

    Returns the observed BLEU-4 / chrF difference (B minus A) and the share of resamples where B is
    NOT better than A (a one-sided p-value: small = B's gain is unlikely to be luck).
    """
    from sacrebleu.metrics import BLEU, CHRF
    a = {r["id"]: r for r in records_a}
    b = {r["id"]: r for r in records_b}
    ids = [i for i in a if i in b]
    ha = [normalize_text(a[i]["hyp"]) for i in ids]
    hb = [normalize_text(b[i]["hyp"]) for i in ids]
    rf = [normalize_text(a[i]["ref"]) for i in ids]
    bleu, chrf = BLEU(), CHRF()
    obs = {"bleu4": bleu.corpus_score(hb, [rf]).score - bleu.corpus_score(ha, [rf]).score,
           "chrf": chrf.corpus_score(hb, [rf]).score - chrf.corpus_score(ha, [rf]).score}
    rng = random.Random(seed)
    not_better = {"bleu4": 0, "chrf": 0}
    n = len(ids)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        A = [ha[i] for i in idx]; B = [hb[i] for i in idx]; R = [rf[i] for i in idx]
        if bleu.corpus_score(B, [R]).score - bleu.corpus_score(A, [R]).score <= 0:
            not_better["bleu4"] += 1
        if chrf.corpus_score(B, [R]).score - chrf.corpus_score(A, [R]).score <= 0:
            not_better["chrf"] += 1
    return {"n_items": n, "diff_bleu4": round(obs["bleu4"], 2), "diff_chrf": round(obs["chrf"], 2),
            "p_bleu4": round(not_better["bleu4"] / n_boot, 4), "p_chrf": round(not_better["chrf"] / n_boot, 4),
            "n_boot": n_boot}
