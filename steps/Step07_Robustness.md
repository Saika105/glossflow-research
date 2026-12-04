# Step 7 — Robustness to sign-recognizer mistakes (v1)

**Status:** ✅ done. v1 (2026-11-20, 6/6 runs) and v2 (2026-11-21, 9/9 runs). Final choice for the web app: BART all clean (Step 5) + recognizer top-10 + 2-gram LM (Ney discount).
**Notebook:** `Step07_Robustness_v1.ipynb` · **Config:** `configs/step7_v1.yaml` · **New code:** `src/sign_nlp/lm.py`, `step7_prepare.py`, `lm_rescore.py`, `report_step07.py` (all v1), `data.py` v4. Reused: `train_seq2seq.py` v3, `metrics.py`, Step 6 `sign_rec` model code.
**Runs on:** Kaggle T4. Inputs: dataset `sign-nlp-data` + outputs of the Step 5 and Step 6 notebooks.

## Version history (read this first)
| Version | What | Status |
|---|---|---|
| **v1** | Real recognizer mistakes → (a) n-gram LM rescoring, (b) noise-trained BART (all 5 everyday copies noisy), (c) both | ✅ LM rescoring clearly works (+8.8 BLEU-4, +7.9 chrF, every seed p < 0.001). Noise training is a trade-off: +3.2 BLEU-4 on recognizer input but no chrF gain, and −5.0 BLEU-4 / −6.9 chrF on correct input |
| **v2 (agreed 2026-11-20, notebook `Step07_Robustness_v2.ipynb`)** | (1) KN discount estimated per order from our counts (Ney et al. 1994) and compared with 0.75 on dev; (2) noise-trained BART with clean + noisy everyday copies, as in Martucci et al. 2021 | Why: v1 used a default discount, and v1's all-noisy recipe lost accuracy on clean input, which Martucci et al. avoid by pairing clean and noisy data. **How:** new model = Step 5's 5 clean everyday copies + 5 noisy copies (1:1). Compared on DEV with all-clean (Step 5) and all-noisy (v1), both re-scored on the same v2 inputs. Web-app system = best dev chrF on LM-rescored input. ✅ **Result:** the measured discount changes almost nothing; clean + noisy halves the clean-input loss but still gives no chrF gain once the LM is used; dev picks the all-clean Step 5 model, and test agrees |

### v2 design details (decided 2026-11-20)
| Decision | Why |
|---|---|
| Discounts compared on dev: 0.75 vs per-order D = n1/(n1+2·n2) from our training glosses (raw counts at the top order, continuation counts below) | Literature check: 0.75 is only a default; Ney et al. 1994 estimate it from the data. If an order has no n-grams seen once or twice, the formula is undefined and 0.75 is used; this is logged |
| Clean : noisy = 1 : 1 (5 + 5 copies), noisy copies shuffled like the clean ones (4 of 5) | From Martucci et al. 2021 (one clean + one noisy instance). Checked on our data by comparing with 1:0 (Step 5) and 0:1 (v1) on dev; no further ratios tried (time) |
| Selection on dev by chrF on LM-rescored input; BLEU-4 breaks ties | LM-rescored input is what the web app uses; in v1 BLEU-4 and chrF disagreed, and chrF counts characters, so it rewards getting the content words right, not only the exact word sequence |
| Step 5 and v1 models are re-scored, not retrained (no ASLG test for them: already known) | Same v2 inputs for all three systems; saves about 1 hour |
| Dev inputs: the 300 held-out pool sentences × 3 draws, validation signers, decoded with the chosen LM | Neither BART nor the LM saw these sentences; no test signer involved |
| Known confound (found 2026-11-20, after the smoke test) | The clean + noisy model has 10 everyday copies (26.7% of training) vs 5 (15.4%) for the Step 5 model, so a gain could partly come from MORE everyday data, not from the noise. Clean control (10 clean copies, no noise) to be decided after the v2 results; not needed if clean + noisy does not win on dev |

## Question
Step 6's recognizer gets the right sign first only 64% of the time (83% in its top 5). Step 5's BART was trained on correct glosses. How much do recognizer mistakes hurt the English sentences, and which NLP fix helps more? This is the first limitation the base paper (Chen & Wang 2026) names: robustness to recognition errors.

## How the mistakes are made realistic
For every sign of a gloss sentence, a **real clip of that sign** is picked at random and the Step 6 release recognizer's output for that clip (top-10 signs + log-probabilities) is used. The sentence becomes a "lattice": 10 candidate signs per position.
- **Everyday test** (270 sentences × 3 random draws = 810): clips of the 3 **test signers** (never used for anything else).
- **Everyday dev** (the same 300 held-out pool sentences as Step 5 × 3 draws): clips of the 2 **validation signers**. Used to tune the LM.
- **Noisy training glosses** (2,774 pool sentences × 5 copies): recognizer top-1 on **validation-signer** clips.
Nothing that is tuned or trained ever sees the test signers.

## Systems (2 BART models × 3 inputs)
| | Input: correct signs (oracle) | Input: recognizer top-1 | Input: top-k + n-gram LM |
|---|---|---|---|
| **BART (Step 5, rules + shuffle)**, re-scored, 3 seeds | upper bound | **baseline** | fix (a) |
| **BART + recognizer noise**, trained, 3 seeds | | fix (b) | fix (a) + (b) |

## Decisions (made before running)
| Decision | Why |
|---|---|
| Kneser-Ney n-gram LM written from scratch (interpolated, discount 0.75, closed 250-sign vocabulary) | Course topic (n-gram LMs, smoothing, perplexity); checked: probabilities sum to 1 for every history |
| LM trained on the 2,774 everyday training-pool glosses only (the same sentences BART saw) | No test or dev sentence in the LM |
| Decoding: exact Viterbi; score = recognizer log-prob + λ × LM log-prob (incl. end of sentence) | Checked against brute force on 600 random lattices (identical) |
| λ, k (candidates per sign) and order (2 or 3) chosen on **dev** by lowest sign error rate; test decoded once | Training Guide §22: no tuning on test |
| Noise-trained BART = Step 5 "rules + shuffle" recipe, only the everyday glosses carry recognizer noise | Clean ablation: only the noise differs |
| BART checkpoint chosen on ASLG dev (as in Steps 4–5) | Same selection rule everywhere |
| 3 random draws per test sentence | The result should not depend on which clip happened to be picked |
| Paired bootstrap (same sentences and draws) vs the baseline, per seed | Training Guide §14 |
| Reproduction check: recognizer test top-1 recomputed and compared with Step 6 | Makes sure the right model is loaded |

## Known limitations
- Sign order in the test is the rule-made (English) order; real signers' order may differ (Step 5 shuffled test covers that for clean glosses only).
- The recognizer works on pre-segmented single signs; in the web app the sign boundaries come from pauses, which adds its own errors (measured in Step 8).
- The LM is small (2,774 sentences), so it knows everyday word patterns only roughly.

## Results
### Sign level (Kaggle, Cell 6, 2026-11-20) — final, deterministic
**Reproduction check passed:** release recognizer (rec_s1) recomputed test top-1 65.69 = Step 6. Validation signers: 65.16 / 82.82 (top-1 / top-5).

| Measure (everyday test, 270 sentences × 3 draws, unseen test signers) | Recognizer top-1 | + n-gram LM |
|---|---|---|
| **Sign error rate** | **35.65%** | **25.10%** (−10.6 points, about 30% fewer errors) |
| Sentences with every sign right | 23.46% | 36.05% |
| Signs fixed / broken by the LM (3 draws) | | 361 fixed / 37 broken |
| Per draw (SER top-1 → LM) | 35.94 → 24.90 · 36.04 → 25.98 · 34.96 → 24.41 | |

Correct sign within the recognizer's top-1 / 3 / 5 / 10: 64.4 / 78.9 / 81.8 / 85.8%. This is the ceiling for rescoring: 14% of signs are not even in the top 10, so no LM can fix them.

**LM chosen on dev (validation signers):** 2-gram, k = 10, λ = 1.0; dev SER 37.35 → 27.43. λ = 1.0 lies inside the tested range (0.1–2.0). k = 10 is the largest tested value, but the top-10 ceiling (85.8%) is only 4 points above top-5, so larger k could add little.

**Perplexity (Kneser-Ney, D = 0.75, trained on 2,774 pool glosses; uniform = 251):**
| Model | train | dev | test |
|---|---|---|---|
| 1-gram | 54.99 | 57.64 | 62.78 |
| 2-gram | 20.88 | 32.63 | 32.29 |
| 3-gram | 10.88 | 30.64 | 30.96 |
The trigram has the lowest dev/test perplexity, but the bigram gave the lower sign error rate on dev. Lower perplexity does not automatically mean better decoding: the trigram fits the small training set much more tightly (train 10.9 vs dev 30.6).

**Values picked by Claude, not measured (to state in the report):** discount D = 0.75 (the usual Kneser-Ney default, Chen & Goodman 1999; not tuned here), the λ grid and k grid, 3 draws, 5 noisy copies. λ, k and order were measured on dev.

### Literature check of the chosen values (Perplexity search, each source re-checked by Claude, 2026-11-20)
| Value | Source support | Consequence |
|---|---|---|
| KN discount D = 0.75 | Only a common default. The standard estimate is D = n1/(n1+2·n2) (Ney, Essen & Kneser 1994, *Computer Speech & Language* 8(1), DOI 10.1006/csla.1994.1001), shown to be an upper bound that works well in practice (Zhang & Chiang, ACL 2014). Modified KN (Chen & Goodman 1999) uses separate discounts per order | **v2 of `lm_rescore`:** compute D per order from our training glosses; compare with 0.75 on dev; keep the better. Rerun only the evaluations if the chosen setting changes |
| λ, k (candidates) | No sign-language paper reports values | Tuning on dev (done) is the right method; report the grid |
| Noise-trained BART | Supported: Xue et al. 2020 (AutoSimTrans, DOI 10.18653/v1/2020.autosimtrans-1.3); Padfield & Cherry 2021 (IWSLT, DOI 10.18653/v1/2021.iwslt-1.28); Martucci et al. 2021 (Interspeech, DOI 10.21437/Interspeech.2021-265): clean + noised copy of the training set; more noised data helps until a plateau; no loss on clean test data | **Our v1 differs:** all 5 everyday copies are noisy (clean data only from ASLG). Check the "correct signs" column of the run: if the noise model drops there, v2 = clean + noisy copies as in Martucci et al. |
| 3 random draws | No paper sets a number for evaluation; Martucci et al. average three noising runs (training side) | Our own evidence: the 3 draws agree within about 1 point SER |
| LM rescoring for sign language | No 2015+ sign-language source found for this exact rule | Present it as standard ASR practice; no novelty claim |

### v2 sign level (Kaggle, Cell 6, 2026-11-20) — final
Discounts estimated from our 2,774 training glosses, D = n1/(n1+2·n2): 2-gram model 0.40 (order 1) / 0.65 (order 2); 3-gram model 0.40 / 0.69 / 0.78.

| LM discount | Best setting on dev | Dev SER | Test SER (top-1 35.65) | Test sentences fully right (top-1 23.46) |
|---|---|---|---|---|
| 0.75 (default) | 2-gram, k = 10, λ = 1.0 | 27.43 | 25.10 | 36.05 |
| **Ney, per order (chosen)** | 2-gram, k = 10, λ = 1.0 | **27.34** | **24.90** | 36.30 |

Perplexity hardly changes (2-gram test 32.29 → 32.20; 3-gram 30.96 → 30.81). **Reading:** the discount measured from our data is chosen by the dev rule, but the difference is about 3 of roughly 3,000 dev signs. The LM result does not depend on the default value, which is the evidence the report needs.

### v2 translation results (Kaggle, 2026-11-21) — BLEU-4 / chrF, mean ± std over 3 seeds
**Test** (270 sentences × 3 draws, unseen test signers; inputs decoded with the v2 LM):
| System | Correct signs (oracle) | Recognizer top-1 | Top-k + n-gram LM |
|---|---|---|---|
| BART all clean (Step 5) | **57.17 ± 1.55 / 73.62 ± 0.61** | 20.83 ± 0.46 / 41.01 ± 0.12 | 30.11 ± 0.73 / **49.34 ± 0.49** |
| BART all noisy (v1) | 52.21 ± 0.21 / 66.70 ± 0.29 | 24.00 ± 0.66 / 40.84 ± 0.49 | 30.97 ± 0.56 / 47.53 ± 0.58 |
| BART clean + noisy (v2, ASLG 88.97 ± 0.47) | 54.59 ± 1.85 / 69.74 ± 1.62 | 23.46 ± 0.79 / 41.02 ± 0.82 | **31.09 ± 0.61** / 48.15 ± 0.75 |

**Dev** (300 held-out pool sentences × 3 draws, validation signers):
| System | Correct signs | Recognizer top-1 | Top-k + n-gram LM |
|---|---|---|---|
| BART all clean (Step 5) | 54.23 / 71.32 | 19.18 / 41.22 | 28.72 / **48.27** |
| BART all noisy (v1) | 45.31 / 61.24 | 29.00 / 46.49 | 29.98 / 46.54 |
| BART clean + noisy (v2) | 47.95 / 64.55 | 29.24 / 47.45 | 30.57 / 47.74 |

**Paired tests on test (seeds 0 / 1 / 2; one-sided p for "better than the base"; p near 1 means significantly WORSE):**
- LM rescoring, all-clean BART: +8.64 / +9.80 / +9.39 BLEU-4, +7.87 / +8.62 / +8.49 chrF, all p < 0.001.
- Clean + noisy vs all clean, both with the LM: +2.40 / +0.21 / +0.33 BLEU-4 (only seed 0 significant), chrF +0.24 / −2.05 / −1.75 (p 0.37 / 0.999 / 0.993: worse in 2 seeds).
- Clean + noisy vs all clean, correct signs: +0.92 / −4.62 / −4.03 BLEU-4, chrF −1.42 / −5.13 / −5.07.
- All noisy (v1) vs all clean, correct signs: −3.24 / −5.00 / −6.64 BLEU-4, chrF −5.98 / −7.17 / −7.61.

**Findings (v2)**
1. **Choice for the web app (rule fixed before the run: best dev chrF on LM input): BART all clean (Step 5)**, dev chrF 48.27 vs 47.74 (clean + noisy) vs 46.54 (all noisy). Test agrees: 49.34 vs 48.15 vs 47.53.
2. **The n-gram LM is the contribution that holds:** about +9 BLEU-4 and +8 chrF on real recognizer output, every seed, p < 0.001, with no retraining.
3. **Noise training (fix b), even done the literature way (clean + noisy 1:1), adds nothing reliable once the LM is used:** about +1 BLEU-4 on average (significant in 1 of 3 seeds), and chrF is lower in 2 of 3 seeds. It only helps when the raw recognizer top-1 is fed in without the LM (+2.1 to +3.5 BLEU-4, chrF no change).
4. **Clean + noisy halves the clean-input loss of v1** (oracle chrF −3.9 vs −6.9) but does not remove it.
5. **Dev was biased in favour of the noise models (found in these results).** On recognizer top-1, the noise models gain about +10 BLEU-4 / +6 chrF on dev, but only +2.6 BLEU-4 / 0 chrF on test. Reason: the noisy training glosses were made from **validation-signer** clips, and the dev lattices use the **same validation signers**. The noise models partly learned those two signers' typical mistakes. The test signers are new, so the gain shrinks there. The selection was not affected (dev still chose the all-clean model, and test agrees), but this is a design lesson for the report: noise for training and data for model selection should come from different signers.
6. **The extra-data confound is not an issue:** clean + noisy (more everyday data) did not win on dev, so the clean control model is not needed.
7. **LM errors (Table 4):** it fixes near-identical signs (KITTY→CAT) and nonsense (WHO CHIN CARROT → "who said it?"), but sometimes replaces a correct, rarer sign with a frequent one (OWL CUTE → BOY CUTE; TABLE EMPTY → HE-SHE-IT HOT). 370 signs fixed vs 40 broken over 3 draws.

### Translation (Kaggle, full run) — BLEU-4 / chrF, mean ± std over 3 seeds, everyday test (270 sentences × 3 draws)
| System | ASLG | Correct signs (oracle) | Recognizer top-1 | Top-k + n-gram LM |
|---|---|---|---|---|
| BART (Step 5: rules + shuffle) | 89.24 ± 0.14 | **57.17 ± 1.55** / **73.62 ± 0.61** | 20.83 ± 0.46 / 41.01 ± 0.12 | 29.58 ± 0.88 / **48.93 ± 0.58** |
| BART + recognizer noise (v1: all copies noisy) | 89.03 ± 0.09 | 52.21 ± 0.21 / 66.70 ± 0.29 | 24.00 ± 0.66 / 40.84 ± 0.49 | **30.38 ± 0.51** / 47.05 ± 0.59 |

**Paired bootstrap vs BART (Step 5) on recognizer top-1 (Δ BLEU-4 / Δ chrF, seeds 0 / 1 / 2):**
- + LM rescoring: +7.96 / +9.24 / +9.04 BLEU-4 and +7.37 / +8.21 / +8.17 chrF, all p < 0.001.
- Noise-trained BART: +4.06 / +3.33 / +2.13 BLEU-4 (p ≤ 0.021), but chrF +0.51 / −0.36 / −0.66 (p 0.25–0.80: no difference).
- Noise-trained BART + LM: +10.30 / +9.63 / +8.75 BLEU-4 and +6.81 / +5.56 / +5.74 chrF, all p < 0.001.

**Findings**
1. **Recognizer mistakes are the bottleneck.** Real recognizer output drops BART from 57.2 to 20.8 BLEU-4 (−36). At the sign level, 35.7% of signs are wrong and only 23% of sentences are fully right.
2. **The n-gram LM is the clear win.** It recovers 8.8 of those 36 BLEU-4 points (24% of the loss) and 7.9 chrF, in every seed, p < 0.001, with no retraining. Sign error 35.7 → 25.1%.
3. **Noise training (v1) is a trade-off, not a win.** It gains BLEU-4 on recognizer input but not chrF, so it mostly matches the reference word sequences better without getting more content right. It loses 5.0 BLEU-4 and 6.9 chrF on correct input. This matches the literature warning: Martucci et al. 2021 train on clean + noisy data, and our v1 had no clean everyday copy.
4. **Both together** give the highest BLEU-4 (30.4), but a lower chrF than the LM alone (47.1 vs 48.9). The two metrics disagree, so there is no clear overall winner between "LM" and "noise + LM".
5. **ASLG is unaffected** (89.0–89.2).
6. **Examples (Table 4):** the LM fixes near-identical sign pairs from Step 6 (KITTY→CAT), and nonsense words (WHO CHIN CARROT → WHO SAY HE-SHE-IT, "who said it ?"). It also breaks some correct short sentences (CHAIR EMPTY → WHERE EMPTY; BOAT CLEAN → THERE CLEAN): frequent words in the LM overrule a correct but rarer sign. That is the 37 broken signs.
7. **Fig. 1 (LM tuning on dev):** every λ from 0.1 to 2.0 beats the recognizer alone. More candidates (k = 10) help most. The minimum at λ = 1.0 is inside the range, so the range was wide enough.

**For the web app (Step 8):** v1 suggested recognizer top-10 + 2-gram LM + BART (Step 5). **v2 confirmed this on dev** (see v2 results above).


## Problems met and changes made
| # | Problem | Change | Why |
|---|---|---|---|
| 1 | Local test: trying every combination of candidates was far too slow (54 settings × 900 dev lattices) | Exact Viterbi decoding + cached LM look-ups | Same answers as brute force, much faster |
| 2 | First data code computed a "noise rate" after shuffling, where positions no longer line up | Removed; the noise rate is measured before shuffling in `step7_prepare` | A wrong number is worse than none |
| 3 | The paired test pairs items by ID, but the top-1 and LM versions of a sentence have different IDs | The report strips the `_top1` / `_lm` ending before pairing | Same sentence and draw must be compared |
| 4 | v1 result: noise-trained BART lost 5 BLEU-4 / 7 chrF on correct input; literature (Martucci et al. 2021) pairs clean and noisy data | v2: clean + noisy model; compared on dev | Fair test of fix (b) |
| 5 | v1 used the default KN discount 0.75 without evidence | v2: discount estimated from our counts and compared on dev | Values must come from our data, not habit |
| 6 | v2 code: the training script's log line assumed every run has an ASLG test | Log line lists whatever test sets the run has | Re-scored models skip the ASLG test in v2 |
| 7 | v2 results: dev favoured the noise models (+10 BLEU-4 on dev vs +2.6 on test) because noisy training glosses and dev lattices both came from the 2 validation signers | No rerun: the choice was the all-clean model anyway, confirmed on test. Reported as a design lesson (use different signers for training noise and for selection) | Honest reporting; selection result unaffected |

## Versions
Local test: torch 2.15.0 (CPU), transformers 5.23.0, sacrebleu 2.6.0. Kaggle versions are recorded in each result file.
