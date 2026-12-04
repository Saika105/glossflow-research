---
license: cc-by-nc-4.0
language: [en]
tags: [sign-language, asl, gloss-to-text, bart, n-gram, student-project]
---
# ASL sign-to-English: model files for a student web app

Files for a course project (CSE4465 Natural Language Processing, University of Liberal Arts Bangladesh).
The web app recognises **single ASL signs** (250 signs) from MediaPipe hand/body points, fixes likely
recognition mistakes with an **n-gram language model**, and writes an English sentence with **BART**.

**This is a research prototype, not an ASL translator.** It knows only 250 signs, signs must be made one at a
time with short pauses, and ASL grammar (facial expressions, use of space, classifiers) is not modelled.

## Files
- `bart/` — BART-base fine-tuned on ASLG-PC12 plus everyday sentences with rule-made glosses (Step 5 of the project).
- `lm_bigram_v1.json` — 2-gram Kneser-Ney language model over the 250 sign glosses (discount estimated per order
  from the training counts, Ney, Essen & Kneser 1994), as a table of log-probabilities.
- `recognizer/` — sign recognizer (1D-CNN + Transformer over MediaPipe landmarks), ONNX.
- `labels_v1.json`, `app_config_v1.json` — label list and decoding settings.

## Measured quality (project test sets; details in the project report)
- Recognizer, 3 signers never seen in training (16-signer model): 64.3% top-1, 83.3% top-5 over 250 signs.
  The published app model is retrained on all 21 signers, so it has no held-out test score of its own.
- Everyday sentences (270), real recognizer mistakes: BLEU-4 20.8 → 30.1 and chrF 41.0 → 49.3 with the n-gram LM.
  With perfectly recognised signs: BLEU-4 57.2, chrF 73.6. These sentences come from the same source and glossing
  rules as part of the training data, so real-world quality will be lower.

## Data and licences
- Google – Isolated Sign Language Recognition / PopSign ASL v1.0 (CC BY 4.0): sign clips (MediaPipe landmarks).
- ASLG-PC12 (Othman & Jemni; CC BY-NC 4.0): English–gloss pairs. Because of this, these files are for
  **non-commercial use only**.
- Tatoeba (CC BY 2.0 FR): everyday English sentences.
- facebook/bart-base (Apache-2.0).

## Limitations and risks
- Accuracy varies a lot between people (52–77% per test signer) and will be lower on webcams than on the phone
  recordings used for training.
- The language model prefers frequent signs and sometimes replaces a correct rare sign with a common one.
- Glosses were made by rules, not by Deaf signers; about 24% of rule glosses were wrong in a hand check.
- Do not use for any communication where mistakes matter (medical, legal, emergency).
