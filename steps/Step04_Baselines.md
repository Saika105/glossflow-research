# Step 4 — Baselines (v2)

**Status:** ✅ done (v2, Kaggle, 2026-11-19). All 7 runs finished. Results below.
**Notebook:** `Step04_Baselines_v2.ipynb` · **Config:** `configs/step4_v2.yaml` · **Code:** `src/sign_nlp/` (v2)
**Runs on:** Kaggle T4 GPU (moved from Colab when its free GPU ran out). Saves to: `results/step04/`, `checkpoints/step04/`, `runs/step04/` (TensorBoard), `logs/step04/`, `results/tables/`, `results/figures/`.

## Version history (read this first)
**Goal of this step:** measure how good the existing methods are before we change anything. Three systems: a Transformer trained from scratch, BART-base fine-tuned (the base paper's best family), and a small LLM given 8 examples.

| Version | Where | What went wrong | What we changed and why it worked |
|---|---|---|---|
| **v1** | Colab, T4 GPU | The smoke test said BART needs **1.26 s per training step**, so all runs would take **about 30 hours**. The cause: torch says the T4 "supports" bf16 (a 16-bit number format), but the T4 has no bf16 hardware and only **emulates** it, very slowly. Also: the time estimate included evaluation time (too high); the first gloss started with an invisible character (`﻿`); the model version (commit) was not recorded | **v2:** precision chosen by GPU generation (bf16 only on compute capability ≥ 8.0, otherwise fp16). Result: **0.121 s/step, 10× faster**, total about 3.4 h. Timer now measures only training steps. Invisible character removed. Commit looked up on Hugging Face and saved in every result |
| **v2 on Colab** | Colab | Colab's free GPU quota ran out ("zero compute units"), so the run could not start | Moved to **Kaggle** (free T4, 30 h/week, runs in the background) |
| **v2 on Kaggle (final ✅)** | Kaggle, T4 | (a) Kaggle also contains the `google.colab` package, so the notebook thought it was on Colab and tried to mount Drive. (b) No `configs/` folder on Kaggle. (c) sacrebleu printed one warning per score, thousands of lines, and Kaggle's log view froze | (a) Check for Kaggle first. (b) Notebook creates the folder. (c) Warning switched off (it does not affect scores). These were fixes to run v2 on a new platform; the method did not change, so the version stayed **v2**. All 7 runs finished in about 5.5 h |

**Rule for version numbers in this project:** a new version (v1 → v2) when the method, settings or outputs change; same version when only the platform plumbing is fixed. Old version outputs are deleted or renamed so they never mix.

**What v2 found (details in Results):** huge domain gap (BART 89.0 BLEU-4 on ASLG → 17.4 on everyday); pretraining helps; the LLM is the best everyday system (28.2), so it is the bar Step 5 must beat; no classic overfitting.

## What this step does
Three systems turn glosses into English. Each is tested on ASLG-PC12 test (3,001 pairs) and the everyday test set (270 pairs):

| System | What | Runs |
|---|---|---|
| `transformer_scratch` | BART architecture, small (d_model 256, 3+3 layers), **random weights**: the base paper's from-scratch baseline | seeds 0, 1, 2 |
| `bart_base` | `facebook/bart-base` fine-tuned (denoising pretraining; the base paper found this family works best) | seeds 0, 1, 2 |
| `llm_fewshot` | `Qwen/Qwen2.5-1.5B-Instruct`, 8 ASLG examples in the prompt, greedy, no training | 1 run |

## Decisions (made before any training)
| Decision | Why |
|---|---|
| Reported checkpoint = **best dev BLEU** on a seeded 500-pair ASLG dev subset; early stopping after 2 epochs without improvement | Training Guide §22. The everyday test set is **never** used for selection, so it stays a clean test |
| Strip ASLG prefixes `X-`, `DESC-` | Everyday glosses have no prefixes; Yin & Read (2020) also remove them |
| Lowercase gloss input for seq2seq; uppercase for the LLM | Pretrained BPE vocabularies split uppercase words into many pieces; for the LLM, capitals mark the input as a gloss. Logged as a difference between systems |
| fp16 on T4/P100, bf16 only on Ampere+, decided by compute capability (≥ 8.0), **not** by `torch.cuda.is_bf16_supported()` | Training Guide §29.1. torch reports bf16 as supported on the T4 because it can emulate it, slowly (found in the v1 smoke test) |
| 3 seeds for trained systems; mean ± std; bootstrap 95% CI (1,000 resamples) per run | Training Guide §14; judge by numbers |
| Metrics: BLEU-1–4 (sacrebleu, cumulative), chrF, ROUGE-L, METEOR; one shared `compute_metrics()` | Same metric code for every system |
| **Primary everyday result = all 270 items.** Robustness check: the subset without trap patterns (up, going to, like/look, her/his/hers, sentence starting with "it", "the can") | Decided before training, so the subset can't be chosen to make a result look better. Handles the self-consistency issue from Step 3 without more labelling |
| Model `revision: main`; the resolved commit is looked up on the Hub and logged in every result file; the report checks that all runs of a system used the same commit | Could not reach the Hugging Face API from the build machine to pin hashes in advance |
| Package versions pinned: transformers 5.23.0, accelerate 1.16.0, sacrebleu 2.6.0 | Same versions as the local test |
| Licences: BART-base Apache-2.0, Qwen2.5-1.5B-Instruct Apache-2.0, ASLG-PC12 CC BY-NC 4.0 | Recorded for the report |

## Results
### v1 data check and smoke test (Colab T4, 2026-11-19)
| Measure | Value |
|---|---|
| ASLG train pairs | 76,085 |
| Gloss prefixes in ASLG train | DESC 129,008; X 64,399; LRB 7; RRB 7 (LRB/RRB = brackets, left as they are) |
| Everyday items with a trap pattern | 43 of 270 (like/look 17, sentence starts with "it" 17, up 6, her/his/hers 5, going to 1) |
| ASLG-PC12 Hugging Face revision (at run time) | `cb7cd272db8fcd4004ee04ddf50e194c15ea24d6` |
| Data SHA256 | aslg_train `427e48ae…`, aslg_dev `0215ca77…`, aslg_test `8d9fa453…`, everyday_test_v3 `bba8446c…` |
| GPU | Tesla T4, 15.6 GB, capability 7.5 |
| Smoke tests | 3 / 3 passed |
| v1 speed (with the bf16 problem) | BART-base 1.256 s/step; Transformer-scratch 0.379 s/step |
| v1 time estimate | ~30 h for all 6 trained runs: too long, and inflated by problems 5–6 |

**Observations (20-item smoke samples, not results):** after only 20 steps BART-base copies the gloss into the output ("he-she-it not hot there"), which is the copying behaviour the base paper describes. The LLM scored BLEU-4 46.4 on ASLG vs 18.4 on everyday items, so a domain gap is already visible, but 20 items are far too few to conclude anything. Several ASLG few-shot glosses look odd ("Y HAVE BECOME…" for "they have become…", "RE BE…" for "there are…"): these are artefacts of the ASLG rule glosses (e.g. X-Y), not of our code.

### v2 data check and smoke test (Kaggle, Tesla T4, 2026-11-19)
| Measure | Value |
|---|---|
| Platform | Kaggle (Colab's free GPU limit was reached) |
| Precision | fp16 (bf16_native = False, although torch reports bf16 as supported) |
| BOM fix | first ASLG gloss now "membership parliament see minute" (clean) |
| Data SHA256 | identical to the Colab run, so the same data |
| Model commits | facebook/bart-base `aadd2ab0ae0c8268c7c9693540e9904811f36177`; Qwen/Qwen2.5-1.5B-Instruct `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Speed (training steps only) | BART-base **0.121 s/step** (v1: 1.256, about 10× faster); Transformer-scratch **0.049 s/step** (v1: 0.379) |
| Steps per epoch | 2,378 (76,085 pairs ÷ batch 32) |
| Upper time estimate | BART-base 0.48 h/seed (6 epochs max), Transformer-scratch 0.65 h/seed (20 epochs max) → **about 3.4 h for all 6 trained runs**, less with early stopping; LLM inference about 0.08–0.15 s/item |
| Smoke tests | 3 / 3 passed |
| Note | `grad_norm: inf` at the first logged BART step is the fp16 loss scaler skipping an overflowing step at the start (normal with fp16); the loss is finite |

### Full runs (Kaggle T4, 2026-11-19, about 5.5 h, all 7 runs finished)
Sources: `results/step04/summary_v2.json`, `results/tables/step04_table1_baselines_v2.md`, `step04_table2_by_length_v2.md`, `step04_per_run_v2.csv`, figures `step04_fig1–3_*_v2.png`. Model commits identical across runs of each system (checked).

**Table 1: BLEU-4 / chrF (mean ± std over 3 seeds; LLM 1 run)**
| System | ASLG test (3,001) BLEU-4 | ASLG chrF | Everyday (270) BLEU-4 | Everyday chrF | BLEU-4 drop |
|---|---|---|---|---|---|
| Transformer (scratch) | 80.16 ± 1.38 | 92.01 ± 0.58 | 12.57 ± 0.28 | 45.67 ± 0.81 | 67.59 ± 1.12 |
| BART-base (fine-tuned) | **89.00 ± 0.27** | **95.63 ± 0.07** | 17.39 ± 0.68 | 50.46 ± 0.45 | 71.61 ± 0.95 |
| Qwen2.5-1.5B (8-shot) | 58.27 | 81.67 | **28.19** | **54.64** | 30.08 |

Bootstrap 95% CI, everyday BLEU-4 (seed 0): scratch [9.20, 15.42], BART [14.91, 21.53], LLM [24.19, 32.10]. ROUGE-L / METEOR follow the same ranking (everyday: LLM 64.58 / 53.18, BART 61.26 / 41.90, scratch 55.70 / 38.11).

**Robustness check (everyday without the 43 trap-pattern items, 227 left):** BART 17.16 ± 0.88, scratch 12.35 ± 0.32, LLM 29.02. Within about 0.8 BLEU-4 of the full set, so the trap items do not drive the results; the primary result (all 270) stands.

**Table 2: everyday BLEU-4 by number of signs**
| Signs (items) | Scratch | BART | LLM |
|---|---|---|---|
| 2 (62) | 2.94 | 3.01 | 4.05 |
| 3 (61) | 8.16 | 11.42 | 21.67 |
| 4 (60) | 10.94 | 19.85 | 28.08 |
| 5 (45) | 18.54 | 20.91 | 28.96 |
| 6 (42) | 17.08 | 23.54 | 30.68 |

**Findings**
1. **Large domain gap.** Both trained models lose about 68–72 BLEU-4 points (about 45–46 chrF) from formal ASLG to everyday sentences, consistently over 3 seeds (std ≤ 1.4). This quantifies Problem 2 of the proposal.
2. **Pretraining helps on both test sets.** BART-base beats the scratch Transformer by +8.84 BLEU-4 on ASLG and +4.82 on everyday, the same direction as the base paper (+9.47 BLEU with mBART). Not directly comparable: different split and models.
3. **The few-shot LLM is the strongest everyday baseline** (28.19 vs 17.39 BLEU-4; the seed-0 CIs do not overlap) but the weakest on ASLG (58.27). It was never trained on ASLG's odd gloss style, but knows everyday English. Step 5's fix must be judged against this baseline too, not only against BART.
4. **Short glosses are hardest.** All systems score BLEU-4 ≤ 4 on 2-sign items. This is partly real (from 2 signs the model must invent most of the sentence: "DOG HUNGRY" → "the dog is hungry .") and partly a BLEU-4 effect (very short sentences have few 4-grams). chrF shows the same trend more mildly (BART 36.1 → 57.4), so it is not only a metric artefact.
5. **No classic overfitting.** Fig. 3a: dev BLEU rises and then levels off; it never drops. BART is at about 87 after epoch 1 and about 89 by epochs 2–6 (it used all 6 epochs, gains < 0.5 after epoch 2); the scratch model climbs from about 57 to about 80 and levels off from epoch 10; early stopping ended it at about 14–16 of 20 epochs. Fig. 3b: training loss levels off at about 1.5 (label-smoothing floor). The problem is **domain** overfitting (finding 1), not memorising the training set.

### Training-guide check
Seeds 3 per trained system ✔ · best-on-dev checkpoint ✔ · test sets never used for selection ✔ · per-item predictions and bootstrap CIs saved ✔ · figures from saved results with data CSVs ✔ · model commits recorded and consistent ✔

## Problems met and changes made
| # | Problem | Change | Why |
|---|---|---|---|
| 1 | Local test: `smoke` and `retention` settings were not passed to runs (KeyError) | Config merge now includes them | Bug found before delivery |
| 2 | Local test: METEOR's availability check passed without WordNet (it compared identical sentences) and later crashed | Check now uses different words; if WordNet is missing, METEOR is reported as `null` with a loud warning instead of crashing | Training Guide §12: no silent fallbacks, no lost runs |
| 3 | Local test: a smoke test reused leftover partial files from an earlier crashed smoke run | Smoke tests delete their old outputs first | Smoke tests must start fresh |
| 4 | transformers 5 removed `logging_dir` and `warmup_ratio` | TensorBoard folder set through `TENSORBOARD_LOGGING_DIR`; warmup given in steps | Library version change |
| 5 | **v1 Colab smoke:** T4 trained in emulated bf16 (`bf16: True` in the log) → 1.26 s/step, ~30 h estimate | Precision chosen by compute capability (bf16 only ≥ 8.0) → T4 uses fp16; LLM loads in fp16 on T4 | Training Guide §29.1 |
| 6 | v1 Colab smoke: the time estimate included evaluation, checkpoint saving and the first slow steps | A timer measures only training steps 5 → 20 | Honest estimate (§29.10) |
| 7 | v1 Colab smoke: first ASLG gloss starts with an invisible byte-order mark (`\ufeff`) | Stripped from gloss, reference and English text when loading | Data hygiene; would add a junk token |
| 8 | v1 Colab smoke: `resolved_commit=None` (transformers 5 no longer stores the commit on the config) | Commit looked up with `HfApi().model_info(id, revision).sha` | Training Guide §20: every result must name its exact model version |
| 9 | Overfitting must be visible, and the guide's standard figure set includes training curves | Added Fig. 3: (a) dev BLEU per epoch, (b) training loss, one line per seed | Training Guide §15; overfitting check requested by Saika |
| 10 | Kaggle, Cell 1: `drive.mount` failed — Kaggle images also contain the `google.colab` package, so the notebook thought it was on Colab | Platform detection now checks Kaggle first (`KAGGLE_KERNEL_RUN_TYPE` or `/kaggle/working`), then Colab (`COLAB_RELEASE_TAG` or `/var/colab/hostname`) | Switching to Kaggle after Colab's free GPU limit was reached |
| 11 | Kaggle, Cell 4: `configs/` folder did not exist (on Colab, Step 2 had created it in Drive) | Cell 4 creates the folder first | Fresh Kaggle working folder |
| 12 | Kaggle full run: sacrebleu printed a "tokenized period" warning on every score call; the bootstrap (1,000 resamples per test set) flooded the log, and the Kaggle log view stopped updating at about 2,090 s, so progress could not be seen | sacrebleu logger set to ERROR in `metrics.py` (applies to later runs; the running version was left alone) | The warning does not apply: hypotheses and references are normalized identically, so scores are unaffected |
| — | Version change: everything renamed v1 → v2 (notebook, config, outputs). The v1 smoke outputs were already deleted automatically | | |

## Versions (local test)
torch 2.15.0 (CPU), transformers 5.23.0, accelerate 1.16.0, sacrebleu 2.6.0, nltk 3.10.4. Colab versions are recorded by Cell 2 and in each result file.
