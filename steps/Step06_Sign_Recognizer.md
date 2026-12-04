# Step 6 — Sign recognizer (v1)

**Status:** ✅ v1 done (Kaggle T4, 2026-11-20, about 1.5 h; 3/3 seeds, 0 missing). Release model: seed 1.
**Notebook:** `Step06_Sign_Recognizer_v1.ipynb` · **Config:** `configs/step6_v1.yaml` · **Code:** `src/sign_rec/` (features, prep, model, train_rec, report_step06; all v1) + shared `src/sign_nlp/common.py` (v4), `viz_style.py`
**Runs on:** Kaggle T4. Input: the competition data *Google – Isolated Sign Language Recognition* (`asl-signs`) only.

## Version history (read this first)
| Version | What | Status |
|---|---|---|
| **v1** | 1D-CNN + Transformer on MediaPipe landmarks, signer-independent split, 3 seeds, ONNX export for the demo | ✅ Worked first time on Kaggle: **64.3% top-1, 83.3% top-5 on 3 unseen signers**. Weak spots found: near-identical sign pairs, one hard test signer, overfitting to the 16 training signers after about epoch 15 (see Results) |

**Lessons from earlier steps built in from the start:** all code files are written by **one** notebook box (Step 5, problem 1); the last cell makes **one results zip** (Step 5, problem 2); Kaggle is detected first; fp16 on T4 (Step 4 v1); harmless warnings hidden from the log (Step 4, problem 12).

## What this step does
1. **Reads all ~94k clips once** (`prep.py`): from each frame keeps 95 of MediaPipe's 543 points: both hands (21 + 21), 13 upper-body points, 40 lip points; only x and y. Clips longer than 96 frames are sampled down evenly. Saved as compact shards (resumable).
2. **Splits by signer:** 3 signers only for test, 2 for validation, 16 for training (seed 42).
3. **Trains** a small network (`model.py`, about 2.5M parameters): per-frame features → 6 depthwise temporal convolution blocks + 2 self-attention blocks → average over time → 250 classes. 3 seeds, best validation accuracy kept, early stopping.
4. **Tests** on the 3 unseen signers: top-1, top-5, macro-F1, 95% CI, accuracy per signer and per sign, confusion matrix.
5. **Exports to ONNX** and checks that ONNX gives the same answers as PyTorch, using the demo's own input path.
6. **Report:** tables, figures, picks the release model (best validation seed), and one zip with all results.

## Decisions (made before training)
| Decision | Why |
|---|---|
| Split by **signer**, not by clip | The demo users (Jeem, Mayesha) are new people. A random clip split would put the same person in train and test and overstate accuracy |
| Model family: depthwise 1D convolutions + self-attention over time | Best-performing family in the Kaggle competition. Small and fast enough to run on a laptop CPU in the demo |
| x, y only (no z); 95 points (hands, upper body, lips) | MediaPipe's z is noisy; 2D is closer to what a webcam gives. Lips help with signs made near the mouth (EAT, DRINK, MILK); legs and most face points carry no sign information |
| **All normalisation inside the model** (centre and scale per clip, hand shape relative to the hand's own centre, frame-to-frame motion) | The ONNX file takes raw MediaPipe output, so the demo cannot accidentally prepare data differently from training |
| Augmentation on the GPU: speed 0.8–1.25×, left-right flip (hands, arms and lips swapped) p = 0.5, rotation ±15°, scale 0.85–1.15, shear ±0.1 | People sign at different speeds, with either hand dominant, and sit at different angles to the camera |
| Selection = best **validation** top-1; test signers used once at the end | Training Guide §22 |
| Release model = seed with the best validation top-1 (not test) | Choosing by test accuracy would make the test result optimistic |
| Save top-10 predictions and the confusion matrix of the test signers | Step 7 needs realistic recognizer mistakes (which signs get confused with which) |
| ONNX check: (1) ONNX vs PyTorch on the same clips; (2) the demo's numpy input path (`features.to_model_input`) gives the same top-1 | Catches export bugs and train/demo mismatches before the demo |

## Known limitations (before running)
- The Kaggle clips were recorded by signers on phones, in a game app. A laptop webcam (different angle, distance, light) may lower accuracy in the demo. Measured in Step 8.
- Lip mirror pairs for the flip augmentation come from MediaPipe's face-mesh symmetry; checked to form a valid permutation, but not checked against images.
- Clips longer than 96 frames: training sees raw → 96 → 64 frames; the demo sees raw → 64. Both sample evenly, so the difference is small, but not identical.
- The quality of the signs our friends practise (from Lifeprint and Handspeak videos) may differ from the Kaggle signers' versions.

## Results
### Kaggle smoke test (T4, 2026-11-20) — passed
| Measure | Value |
|---|---|
| Data found at | `/kaggle/input/competitions/asl-signs` |
| Clips / signs / signers | 94,477 / 250 / 21 |
| Split (by signer) | train 72,281 (16 signers) · val 9,108 (signers 62590, 34503) · test 13,088 (signers 49445, 30680, 37779) |
| Clip length (3,000-clip sample) | mean 38 frames, median 23, 95th percentile 129, max 453; 15% longer than 64 frames (sampled down), 9% longer than 96 |
| Read errors | 0 |
| Model size | 2.46M parameters |
| Speed (fp16) | 0.070 s/step, 283 steps/epoch → at most 0.33 h of training per seed (60 epochs) |
| ONNX check | max logit difference 9e-7, same top-1 on 8/8 clips (classic exporter), 9.9 MB |

### Full run (Kaggle T4, 2026-11-20)
Sources: `results/step06/summary_v1.json`, `results/tables/step06_table{1,2,3}_*_v1.md`, figures `step06_fig1_training_v1.png`, `step06_fig2_per_sign_v1.png`. Data pass: 94,477 clips in 5.6 min, 0 read errors.

**Table 1: accuracy on the 3 unseen test signers (13,088 clips)**
| Run | Best epoch / epochs run | Val top-1 | Test top-1 (95% CI) | Test top-5 | Test macro-F1 |
|---|---|---|---|---|---|
| rec_s0 | 32 / 44 (early stop) | 64.77 | 63.68 [62.87, 64.47] | 83.39 | 62.91 |
| rec_s1 (**release**) | 50 / 60 | 65.17 | 65.69 [64.86, 66.47] | 82.89 | 65.02 |
| rec_s2 | 26 / 38 (early stop) | 64.28 | 63.63 [62.82, 64.41] | 83.72 | 62.86 |
| **mean ± std** | | 64.74 ± 0.45 | **64.33 ± 1.18** | **83.33 ± 0.42** | 63.60 ± 1.23 |

**Table 1b: macro precision and recall (computed 2026-11-22 from the saved test confusion matrices `results/step06/rec_s{0,1,2}_test_confusion_v1.npy`; every sign counts equally)**
| Run | Macro precision | Macro recall | Macro-F1 | Top-1 |
|---|---|---|---|---|
| rec_s0 | 65.36 | 63.36 | 62.91 | 63.68 |
| rec_s1 (**release**) | 66.56 | 65.34 | 65.02 | 65.69 |
| rec_s2 | 65.27 | 63.28 | 62.86 | 63.63 |
| **mean ± std** | **65.73 ± 0.72** | **63.99 ± 1.17** | **63.60 ± 1.23** | **64.33 ± 1.17** |

The macro-F1 values recomputed from the matrices equal Table 1 exactly, which confirms the calculation. Recall is close to top-1 because the test signs have similar clip counts (weighted recall = top-1 exactly). Precision is about 1.7 points above recall: a few signs are predicted too often ("magnet" signs, see Table 3), which lowers their precision and the other signs' recall.

**Per test signer (top-1, seeds 0 / 1 / 2):** signer 37779: 75.5 / 76.9 / 73.5 · signer 49445: 59.9 / 62.4 / 61.3 · signer 30680: 52.4 / 54.5 / 53.1. The person signing changes accuracy by more than 20 points.

**ONNX:** for all 3 seeds, same top-1 as PyTorch on 256/256 test clips through the demo's numpy input path; largest logit difference 1.1e-5; 9.9 MB.

**Findings**
1. **64% top-1, 83% top-5 on new signers.** The right sign is the first guess about 2 times in 3 and in the top 5 about 5 times in 6. Seeds agree within ±1.2.
2. **Many mistakes are near-identical signs**, not random errors (Table 3): cat→kitty (57% of cat clips), awake↔wake, listen→hear, sleepy→sleep, gift→give, goose→bird. Several are the same or almost the same sign in ASL. A language model that knows the sentence context can fix these: this is exactly Step 7.
3. **Signers differ a lot** (52–77%). The demo/web-app users are new signers, so their accuracy will also vary.
4. **Overfitting to the training signers:** training loss keeps falling, but validation NLL is lowest around epoch 13 (1.72) and rises to about 1.9, while validation top-1 creeps from 61 to 65. The model becomes over-confident; accuracy on new signers plateaus around epoch 25. More epochs alone would not help much.
5. **Early stopping vs the learning-rate schedule:** seeds 0 and 2 stopped (patience 12) before the low-learning-rate phase at the end of the cosine schedule; seed 1 ran all 60 epochs and was best (65.7). The gain is small (about 1.5 points, within the noise of seed effects), but early stopping and a fixed cosine schedule do not fit well together.
6. **Demo signs (release model, Table 2):** strong: please 89, store 89, hello 88, drink 88, water 81, where 81. Weak: glasswindow 13 (→ tooth), cat 34 (→ kitty), girl 36, go 37, book 39, pizza 40, sleep 43 (→ nap). 48 of the 250 signs are below 50%.

**Honest reading:** usable as a component, not as a reliable translator. With 64% per sign, a 3-sign sentence is fully right only about a quarter of the time if errors were independent (0.64³ ≈ 0.26). As far as I know, the top Kaggle solutions reached clearly higher accuracy, with much heavier training and model ensembles. Not verified here, so no exact number is quoted. The 83% top-5 is what Step 7 builds on: the right sign is usually among the candidates, and the language model chooses.


## Problems met and changes made
| # | Problem | Change | Why |
|---|---|---|---|
| 1 | Local test: Cell 1 crashed on a computer without an NVIDIA GPU (`nvidia-smi` not found) | GPU check wrapped so it reports "NONE" instead of crashing | Code must run on Mac and Windows (team rule) |
| 2 | Local test: the attention layer's q/k/v split gave a tracer warning during ONNX export | Split with `unbind(0)` | Clean export; outputs unchanged (ONNX vs PyTorch difference < 1e-5) |
| 3 | Older PyTorch versions do not know the `dynamo` option of the ONNX export | Third fallback without that option | The Kaggle image's PyTorch version can't be checked in advance |

## Versions
Local test: torch 2.15.0 (CPU), onnx 1.23.2, onnxruntime 1.29.0, pandas 3.0.5, pyarrow 26.0.1. Kaggle versions are recorded in each result file.
