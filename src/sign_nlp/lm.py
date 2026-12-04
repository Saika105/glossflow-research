"""n-gram language model over gloss sequences, with interpolated Kneser-Ney smoothing.

Version: v1. Written from scratch for the course (CSE4465: n-gram LMs, smoothing, perplexity).
- Closed vocabulary: the 250 sign glosses + </s>. Sentence start is padded with <s>.
- Highest order uses raw counts; lower orders use continuation counts ("in how many different
  contexts does this word appear"), which is the Kneser-Ney idea (Chen & Goodman 1999).
- Absolute discount D: a fixed number (e.g. 0.75), or "ney" = estimated separately for each order from
  our own counts, D = n1 / (n1 + 2*n2) (Ney, Essen & Kneser 1994), where n1 / n2 = number of n-gram types
  seen exactly once / twice at that order (continuation counts for the lower orders).
  The lowest order is interpolated with a uniform distribution, so no sign ever gets probability 0.
"""
import math
from collections import Counter, defaultdict

__version__ = "v2"
BOS, EOS = "<s>", "</s>"


class KneserNeyLM:
    def __init__(self, order=3, discount=0.75, vocab=None):
        self.n, self.D = order, discount
        self.vocab = set(vocab or [])

    # ------------------------------------------------------------- training
    def fit(self, sentences):
        """sentences: list of token lists (e.g. ['MOM', 'DRINK', 'MILK'])."""
        n = self.n
        raw = Counter()                                    # highest-order n-gram counts
        for s in sentences:
            toks = [BOS] * (n - 1) + list(s) + [EOS]
            self.vocab.update(s)
            for i in range(n - 1, len(toks)):
                raw[tuple(toks[i - n + 1:i + 1])] += 1
        self.vocab.add(EOS)
        self.counts = {n: raw}
        for k in range(n - 1, 0, -1):                       # continuation counts for lower orders
            cont = Counter()
            for g in self.counts[k + 1]:
                cont[g[1:]] += 1
            self.counts[k] = cont
        self.ctx_total, self.ctx_types = {}, {}
        for k, cnt in self.counts.items():
            tot, typ = defaultdict(int), defaultdict(int)
            for g, c in cnt.items():
                tot[g[:-1]] += c
                typ[g[:-1]] += 1
            self.ctx_total[k], self.ctx_types[k] = tot, typ
        self.Dk = {}
        for k, cnt in self.counts.items():
            if self.D == "ney":
                n1 = sum(1 for c in cnt.values() if c == 1)
                n2 = sum(1 for c in cnt.values() if c == 2)
                self.Dk[k] = n1 / (n1 + 2 * n2) if (n1 + 2 * n2) else 0.75   # formula undefined -> default
                self.ney_fallback = getattr(self, "ney_fallback", []) + ([k] if not (n1 + 2 * n2) else [])
            else:
                self.Dk[k] = float(self.D)
        self.V = len(self.vocab)
        self.n_train_sentences = len(sentences)
        self._cache = {}
        return self

    # ------------------------------------------------------------- probabilities
    def _p(self, word, ctx, k):
        """P_k(word | last k-1 tokens of ctx), recursive interpolation."""
        if k == 0:
            return 1.0 / self.V
        h = tuple(ctx[len(ctx) - (k - 1):]) if k > 1 else ()
        tot = self.ctx_total[k].get(h, 0)
        lower = self._p(word, ctx, k - 1)
        if tot == 0:
            return lower
        c = self.counts[k].get(h + (word,), 0)
        D = self.Dk[k]
        lam = D * self.ctx_types[k][h] / tot
        return max(c - D, 0) / tot + lam * lower

    def logprob(self, word, history):
        """log P(word | history); history = previous tokens of the sentence (without <s>)."""
        ctx = [BOS] * (self.n - 1) + list(history)
        return math.log(self._p(word, ctx, self.n))

    def cached_logprob(self, word, state):
        """logprob with a memory: state = tuple of the last (order-1) tokens (shorter at sentence start)."""
        key = (word, state)
        c = self._cache.get(key)
        if c is None:
            c = self._cache[key] = self.logprob(word, list(state))
        return c

    def sentence_logprob(self, toks):
        lp = sum(self.logprob(w, toks[:i]) for i, w in enumerate(toks))
        return lp + self.logprob(EOS, toks)

    def perplexity(self, sentences):
        lp, n = 0.0, 0
        for s in sentences:
            lp += self.sentence_logprob(list(s))
            n += len(s) + 1                                # +1 for </s>
        return math.exp(-lp / max(n, 1))


def decode_lattice(cands, rec_logps, lm, lam, k):
    """Pick one sign per position. score = sum(recognizer log p) + lam * (LM log p incl. </s>).

    cands[i]: candidate glosses at position i (best first); rec_logps[i]: their recognizer log-probs.
    Only the top-k candidates per position are allowed. Exact Viterbi search: the LM only looks at the last
    (order-1) signs, so for each such "state" only the best path so far needs to be kept.
    lam = 0 gives back the recognizer's top-1 at every position.
    """
    if not lam:
        return [c[0] for c in cands]
    m = lm.n - 1
    states = {(): (0.0, [])}
    for i in range(len(cands)):
        new = {}
        for st, (sc, path) in states.items():
            for w, rl in zip(cands[i][:k], rec_logps[i][:k]):
                s2 = sc + rl + lam * lm.cached_logprob(w, st)
                ns = (st + (w,))[-m:] if m else ()
                if ns not in new or s2 > new[ns][0]:
                    new[ns] = (s2, path + [w])
        states = new
    best = max(states.items(), key=lambda kv: kv[1][0] + lam * lm.cached_logprob(EOS, kv[0]))
    return best[1][1]
