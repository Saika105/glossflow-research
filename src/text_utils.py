"""Shared text functions for the sign-nlp project (reused in Steps 3, 4, 5, 7).

Version: v3
  v1 -> v2: meaning-carrying function words now reject the sentence
  v2 -> v3: modal verbs without a sign (should, must, ...) also reject; "glass" no longer maps to GLASS-WINDOW
"""
import re

__version__ = "v3"

# ---------------------------------------------------------------------------
# 1. Reference-text normalization (same format as ASLG-PC12 English side)
#    lowercase, spaces around punctuation, single spaces
# ---------------------------------------------------------------------------
_PUNCT = re.compile(r'([.,!?;:"()])')


def normalize_text(s: str) -> str:
    s = str(s).lower().replace("’", "'")
    s = _PUNCT.sub(r" \1 ", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# 2. Sign vocabulary: Kaggle label -> English lemma forms and gloss name
# ---------------------------------------------------------------------------
# Labels that are joined words or have common synonyms. Labels not listed
# here simply map to themselves.
SIGN_FORMS = {
    "callonphone": ["call", "phone"],
    "frenchfries": ["frenchfries", "fry"],
    "glasswindow": ["window"],  # v3: the sign means window glass, not a drinking glass or eyeglasses
    "haveto": ["haveto"],
    "hesheit": ["he", "she", "it", "him", "her"],
    "icecream": ["icecream"],
    "minemy": ["my", "mine"],
    "thankyou": ["thankyou", "thanks", "thank"],
    "weus": ["we", "us"],
    "shhh": ["shhh", "shh", "hush"],
    "owie": ["owie", "ouch"],
    "kitty": ["kitty", "kitten"],
    "TV": ["tv", "television"],
    "mom": ["mom", "mommy", "mother", "mum"],
    "dad": ["dad", "daddy", "father"],
    "grandma": ["grandma", "grandmother", "granny"],
    "grandpa": ["grandpa", "grandfather"],
    "refrigerator": ["refrigerator", "fridge"],
}

# Readable gloss names for joined labels (ASL convention uses hyphens)
GLOSS_NAME = {
    "callonphone": "CALL-ON-PHONE",
    "frenchfries": "FRENCH-FRIES",
    "glasswindow": "GLASS-WINDOW",
    "haveto": "HAVE-TO",
    "hesheit": "HE-SHE-IT",
    "icecream": "ICE-CREAM",
    "minemy": "MY",
    "thankyou": "THANK-YOU",
    "weus": "WE",
}

# Multi-word phrases merged into one token before parsing
PHRASE_MERGES = [
    (re.compile(r"\b(have|has|had) to\b", re.I), "haveto"),
    (re.compile(r"\bice cream\b", re.I), "icecream"),
    (re.compile(r"\bfrench fries\b", re.I), "frenchfries"),
    (re.compile(r"\bthank you\b", re.I), "thankyou"),
]


def build_sign_maps(labels):
    """Return (form -> label) and (label -> gloss name) for the given labels."""
    form2label, label2gloss = {}, {}
    for lab in labels:
        forms = SIGN_FORMS.get(lab, [lab.lower()])
        for f in forms:
            form2label.setdefault(f.lower(), lab)
        label2gloss[lab] = GLOSS_NAME.get(lab, lab.upper())
    return form2label, label2gloss


def merge_phrases(s: str) -> str:
    for pat, rep in PHRASE_MERGES:
        s = pat.sub(rep, s)
    return s


# ---------------------------------------------------------------------------
# 3. Rule-based glossing (after Moryossef et al. 2021, adapted to a fixed
#    sign vocabulary): keep words that have a sign, drop function words,
#    reject the sentence if a content word has no sign.
# ---------------------------------------------------------------------------
DROP_POS = {"DET", "ADP", "AUX", "CCONJ", "SCONJ", "PART", "PUNCT", "SPACE"}
AUX_ALWAYS_DROP = {"be", "do", "have"}
WEATHER_VERBS = {"rain", "snow"}
# Small words that change the meaning. If they have no sign, dropping them would make a
# wrong gloss ("went without saying why" -> GO SAY WHY), so the sentence is rejected instead.
# Found in the first real run, 2026-11-19.
MEANING_WORDS = {"without", "except", "unless", "until", "than", "against", "or", "nor",
                 "how", "when", "what", "which", "whose", "whom", "whether", "although", "though",
                 "never", "nothing", "nobody", "none", "neither",
                 # v3: modal verbs without a sign ("shouldn't have stayed" -> NOT STAY changed the meaning)
                 "should", "must", "could", "would", "might", "may", "shall", "ought"}


def gloss_sentence(doc, form2label, label2gloss, pronoun_mode="strict"):
    """Turn a spaCy Doc into a gloss.

    Returns (gloss_tokens, reason). gloss_tokens is None when the sentence
    cannot be signed with the vocabulary; reason says why.
    pronoun_mode: "strict" rejects pronouns without a sign (I, you, they...);
                  "lenient" drops them.
    """
    out = []
    for tok in doc:
        low, lem, pos = tok.text.lower(), tok.lemma_.lower(), tok.pos_
        if pos in ("PUNCT", "SPACE"):
            continue
        if lem == "be" or (pos == "AUX" and lem in AUX_ALWAYS_DROP):
            continue  # "be" is never signed; do/have only when helping verbs
        # dummy subjects are not signed: "IT is raining", "THERE is a dog"
        if tok.dep_ == "expl" or (low == "it" and tok.head.lemma_.lower() in WEATHER_VERBS):
            continue
        lab = form2label.get(lem) or form2label.get(low)
        if lab is not None:
            out.append(label2gloss[lab])
            continue
        if lem in MEANING_WORDS or low in MEANING_WORDS:
            return None, f"meaning_word_without_sign:{low}"
        if pos in DROP_POS:
            continue
        if pos == "PRON":
            if pronoun_mode == "lenient":
                continue
            return None, f"pronoun_without_sign:{low}"
        if pos == "PROPN":
            return None, "proper_noun"
        return None, f"word_without_sign:{lem}"
    if not out:
        return None, "empty_gloss"
    return out, "ok"
