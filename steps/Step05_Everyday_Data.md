# Step 5 — Closing the domain gap with everyday training data (v1)

**Status:** ✅ done (v1, Kaggle T4, 2026-11-19/20, 9 h 34 min, all 10 runs finished, 0 missing).
**Notebook:** `Step05_Everyday_Data_v1.ipynb` · **Config:** `configs/step5_v1.yaml` · **Code:** `src/sign_nlp/` (data v3, train_seq2seq v3, eval_llm v3, metrics v3, common v3, new `report_step05` v1)
**Runs on:** Kaggle T4 (needs the `sign-nlp-data` dataset with the pool file added, plus the Step 4 notebook output as input).

## Version history (read this first)
| Version | What | Status |
|---|---|---|
| **v1 (final ✅)** | ASLG-only BART (from Step 4, re-scored) vs BART + everyday data (rules) vs BART + everyday data (rules + shuffled sign order), 3 seeds each, plus the LLM | One small problem (a skipped code box, see Problems #1), fixed without changing the method. All 10 runs finished; no v2 needed |

**How Step 5 differs from the original plan:** the plan was "rule-made glosses vs LLM-made glosses". The LLM-made version was dropped (needs a paid API or a big model, see Step 1). Instead we test something the base paper does not: whether **training on shuffled sign order** makes the model robust to signers who don't use English word order. A new test set (the 270 everyday sentences with shuffled signs) measures this.

**Built on lessons from Steps 3–4:** fp16 on T4 (Step 4 v1 bug), Kaggle-first detection, warnings off, same checkpoint rule as Step 4 (so the comparison is fair), and the Step 3 finding that the rule glosses are 24% wrong is stated as a limitation up front.


## Question
Step 4 showed a large domain gap: BART-base loses about 72 BLEU-4 points from formal ASLG (89.0) to everyday sentences (17.4), and the 8-shot LLM is best on everyday (28.2). Does adding everyday-style training pairs close the gap?

## Systems
| System | Training data | Runs |
|---|---|---|
| `bart_base_step4` | Step 4 BART baseline (ASLG only), **re-evaluated** with the Step 5 code; no training | seeds 0–2 |
| `bart_mix_rules` | ASLG train (76,085) + 2,774 pool pairs × 5 copies = 13,870 extra (about 15% of training) | seeds 0–2 |
| `bart_mix_shuffle` | Same sentences and amount, but 4 of the 5 copies have a random sign order | seeds 0–2 |
| `llm_fewshot` | Reference (same as Step 4), also scored on the shuffled test | 1 run |

Test sets: ASLG test (3,001), everyday test (270), everyday test without trap patterns (227), **everyday test shuffled** (same 270, signs in a seeded random order).

## Decisions (made before training)
| Decision | Why |
|---|---|
| Only the training data differs; model, hyper-parameters, epochs (6) and checkpoint rule (best **ASLG** dev BLEU) are identical to Step 4 | Clean ablation: any change comes from the data |
| The baseline is re-evaluated, not retrained, from the Step 4 checkpoints; the report checks that its numbers equal Step 4's | Same evaluation code for every system; a reproducibility check (§7) |
| 300 pool pairs held out as an **everyday dev** set: logged every epoch, never used for selection | Shows the everyday learning curve without changing the selection rule |
| Upsampling ×5 (fixed in advance, not tuned) | 2,774 pairs vs 76,085 ASLG would be only 3.5% of training; ×5 gives about 15% |
| Shuffle variant: same sentences and same amount, only sign order differs | Isolates the effect of word order (Moryossef et al. 2021 random permutation) |
| New shuffled test set | Our everyday glosses follow English order, but real ASL often doesn't; this measures robustness to order. Real signers may order signs differently from our rules |
| Paired bootstrap (1,000 resamples, same items, same seed pair) for each system vs the baseline; reported as Δ and one-sided p | Training Guide §14: improvements must be measured, not eyeballed |
| The rule-based "LLM writes the glosses" generator from the original plan is **not** done | Needs an API or a large model; logged in Step 1 (problem 5) |

## Honest limitations (known before running)
- The pool glosses are **not hand-checked**: the Step 3 audit found about 24% of rule glosses wrong (95% CI 20–28%), so the extra training data is noisy.
- The pool and the everyday test come from the same source and the same rules (Tatoeba + Step 3 glosser), so a gain partly reflects learning **our rules' style**. Audited items are fully removed from the pool (no test sentence or test gloss in training; checked in Cell 6).
- One upsampling factor and one shuffle setting only (time budget).

## Results
### Full run (Kaggle T4, 2026-11-19/20, 9 h 34 min)
Sources: `results/step05/summary_v1.json`, `results/tables/step05_table1_v1.md`, `step05_table2_paired_v1.md`, figures `step05_fig1_everyday_v1.png`, `step05_fig2_dev_curves_v1.png`. All 10 runs found, none missing.

**Reproduction check passed:** the Step 4 BART models re-scored with the Step 5 code give exactly the Step 4 numbers (ASLG 88.69 / 89.12 / 89.19; everyday 18.17 / 17.09 / 16.92 for seeds 0 / 1 / 2). So any difference below comes from the training data, not from the evaluation code.

**Table 1: BLEU-4 / chrF (mean ± std over 3 seeds; LLM 1 run)**
| System | ASLG BLEU-4 | Everyday BLEU-4 | Everyday chrF | Everyday (no traps) BLEU-4 | Everyday **shuffled** BLEU-4 | Shuffled chrF |
|---|---|---|---|---|---|---|
| BART (ASLG only) | 89.00 ± 0.27 | 17.39 ± 0.68 | 50.46 ± 0.45 | 17.16 ± 0.88 | 1.73 ± 0.31 | 35.39 ± 0.52 |
| BART + everyday (rules) | 89.11 ± 0.12 | **68.84 ± 0.66** | **81.85 ± 0.49** | 68.87 ± 0.63 | 6.43 ± 0.49 | 42.63 ± 0.15 |
| BART + everyday (rules + shuffle) | **89.24 ± 0.14** | 57.17 ± 1.55 | 73.62 ± 0.61 | 56.55 ± 1.59 | **53.37 ± 0.64** | **71.25 ± 0.17** |
| Qwen2.5-1.5B (8-shot) | 58.27 | 28.19 | 54.64 | 29.02 | 6.33 | 37.11 |

**Table 2 (paired bootstrap vs BART ASLG-only, same items, 1,000 resamples), Δ BLEU-4 per seed 0 / 1 / 2:**
| System | Everyday | Everyday shuffled | ASLG |
|---|---|---|---|
| + everyday (rules) | +51.27 / +51.05 / +52.03 (all p < 0.001) | +3.92 / +4.69 / +5.48 (p ≤ 0.002) | +0.28 (p 0.048) / +0.08 (p 0.29) / −0.03 (p 0.57) |
| + everyday (rules + shuffle) | +37.36 / +40.28 / +41.69 (all p < 0.001) | +50.59 / +51.89 / +52.44 (all p < 0.001) | +0.70 (p < 0.001) / +0.04 (p 0.42) / −0.02 (p 0.55) |

**Findings**
1. **The domain gap closes almost entirely in BLEU terms.** 2,774 everyday pairs (15% of training) raise everyday BLEU-4 from 17.4 to 68.8 (+51, chrF +31) in every seed, p < 0.001. Both new systems beat the LLM (28.2), which was the bar from Step 4. The no-trap subset gives the same numbers, so trap items do not drive this.
2. **No forgetting of formal ASLG.** ASLG BLEU-4 stays at 89.0–89.2. Only 2 of 6 paired tests are below 0.05, and the largest change is +0.70: not a meaningful difference.
3. **Sign order is the hidden weakness.** With shuffled signs, every model trained only on English-order glosses collapses: ASLG-only BART 17.4 → 1.7, rules model 68.8 → 6.4, LLM 28.2 → 6.3. The models read glosses as "English with words missing", not as signs.
4. **Shuffle training fixes it, at a price.** Rules + shuffle keeps 53.4 on shuffled signs (+51 vs baseline, +47 vs the rules model) but costs 11.7 BLEU-4 on English-order glosses (57.2 vs 68.8). A trade-off, not a free win: when signs are shuffled, some sentences really are ambiguous ("DOG CAT CHASE": who chases whom?).
5. **Dev curves (Fig. 2):** (a) ASLG dev rises to about 88.5–89.1 for both systems, the same as Step 4: no overfitting. (b) Everyday dev is already near its final level after epoch 1 (rules about 65–67, shuffle about 53–56) and then stays flat: the everyday style is learned very fast, and more epochs do not help it.

**Honest reading (for the report)**
- The 68.8 is **not** "68.8 on real ASL". The extra training sentences and the test sentences come from the same source (Tatoeba), use the same 250-sign vocabulary and were glossed by the same rules. Part of the gain is the model learning **our glosser's style**. It is an in-domain upper bound, not real-world accuracy.
- The test glosses are rule-made too (checked correct by one person). Real signers may order signs differently, which is exactly what the shuffled test approximates: on it, only the shuffle-trained model works.
- What the result does show, cleanly: (1) the size of the gap is a data problem, not a model problem; (2) a small amount of in-domain data fixes it without hurting the original domain; (3) robustness to sign order must be trained in explicitly.

**Decision for later steps:** Step 7 (recognizer noise) and the Step 8 demo use **BART + everyday (rules + shuffle)** as the main model. Reason: real signing order and recognizer output will not always follow English order, and that model is the only one that survives a different order (53.4 vs ≤ 6.4). The rules model is kept as the "English order" reference.

## Problems met and changes made
| # | Problem | Change | Why |
|---|---|---|---|
| 1 | Kaggle smoke test: `No module named sign_nlp.eval_llm`. Cell 3 is 9 separate `%%writefile` boxes under one heading; the box that writes `eval_llm.py` was not run, so the LLM smoke test could not find it (the BART smoke tests passed) | Run that box, then Cell 7 again. "Save & Run All" runs every box, so the commit run is not affected. From Step 6 on, one code box writes all modules | A notebook "cell" must be one box, so it cannot be half-run. Same version (v1): no method change |
| 2 | After the run, the 5 result files had to be found and downloaded one by one from separate folders in the Output tab | From Step 6 on, the last cell packs all result files (tables, figures, JSON; no models) into one `stepXX_results_vN.zip` in the top output folder: one-click download | A background Kaggle run cannot send files to a laptop by itself; one zip is the closest thing |

**Kaggle data check and smoke (2026-11-19):** pool 2,774 training pairs + 300 everyday dev (extra share 15.4%); 269 of 270 shuffled test items differ from the original order; 0 pool glosses in the test set; all 3 Step 4 checkpoints found; data SHA256 identical to Step 4. Speed 0.118 s/step → about 0.55 h per mixed run. 20-item smoke hint (not a result): Step 4 BART everyday BLEU-4 15.6 → 2.7 on shuffled signs. After problem 1 was fixed: **3 / 3 smoke tests passed** (LLM prompt rendered correctly; LLM everyday 17.9 → 6.7 on shuffled signs, 20 items). Full run started as a Kaggle commit.

## Versions
Local test: torch 2.15.0 (CPU), transformers 5.23.0, sacrebleu 2.6.0. Kaggle versions are recorded in each result file.
