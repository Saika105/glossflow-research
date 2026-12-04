# Step 8 — Public web app (v1)

**Status:** ✅ 8.1, 8.2 done (Kaggle, 2026-11-21). ✅ 8.3 app built; first run on Saika's laptop 2026-11-25: self-check 5/5, app v2 after two problems found in her log. 2026-12-04 practice run with v2: recogniser 17/18 signs, after LM 18/18, 6/8 sentences right. 8.4 handover sent to Jeem (handover v2: 6 sentences × 2 rounds, 2 outside-list signs, demo video). Deployed early to https://glossflow.vercel.app/ (2026-12-04). Next: Jeem's hand-back, then 8.5.
**Decided 2026-11-20/21:** public app (not only a laptop demo); Saika has a Hugging Face account; recognizer retrained on all 21 signers for the app.

## Version history (read this first)
| Part | Version | What | Status |
|---|---|---|---|
| 8.3 Web app | v1 | Static site (HTML + JavaScript, no server): camera or video file → MediaPipe Holistic → recogniser (ONNX Runtime Web) → 2-gram LM (Viterbi in JavaScript) → BART 8-bit (Transformers.js) → sentence + speech; test log download; self-check against 8.2 | ✅ Browser code identical to the Python code on every check; full chain works in headless Chrome (with a stand-in tracker). Real tracker + real BART: first run on Saika's laptop |
| 8.3 Web app | v2 | Manual mode changed to start/stop: Space starts a sign, Space ends it, Enter only translates. Camera-size setting (1280×720 / 640×480) and frames-per-second logging added. Hidden-section CSS fix (problem 15) | Made after Saika's first run (problems 15–16). Browser test: getting-ready and keyboard-reaching movement no longer become signs |
| 8.2 BART in the browser | v1 | Measure 4-beam vs greedy decoding (PyTorch), export BART to ONNX (full precision, 8-bit, 8-bit encoder + full decoder), run it with the real browser library (Transformers.js 4.3.2 in Node.js) and compare | ✅ Worked after 5 plumbing fixes (problems 7–11). Greedy costs little; the browser reproduces Python exactly; real 8-bit shows no significant loss on the app's input |
| 8.1 App models | v1 | One notebook: (a) export the 2-gram LM as a table + the Step 5 BART (dev-chosen seed), with checks against Step 7; (b) final recognizer on all 21 signers; upload to a Hugging Face repo (private first, public since 2026-11-21) | ✅ Worked (after one plumbing fix: problem 4). All checks 100% |

## Plan (updated 2026-11-21: no server, see 8.2 decisions)
| Step | What | Who |
|---|---|---|
| 8.1a | Export the language parts and check them against Step 7 | Saika runs `Step08_1_App_Models_v1.ipynb` ✅ |
| 8.1b | Final recognizer, all 21 signers (same notebook) | same ✅ |
| 8.2 | BART in the browser: decoding cost, ONNX export, 8-bit check | Saika runs `Step08_2_BART_Browser_v1.ipynb` ✅ |
| 8.3 | Build the app (everything in the browser) | Claude ✅; first run: Saika |
| 8.4 | Jeem and Mayesha test on their laptops with practised sentences; the app's test log keeps every frame's points | Jeem, Mayesha (handover files) |
| 8.5 | From their logs: measure the automatic-mode pause values, and check left/right flip, edge trimming and webcam shape on recognition accuracy | Claude |
| 8.6 | Go public on Vercel (free Hobby plan), GitHub repo `glossflow` | Saika |

## Decisions
| Decision | Why / evidence |
|---|---|
| App pipeline: recognizer top-10 → 2-gram LM (Ney discount, k = 10, λ = 1.0) → BART "all clean" (Step 5) | Chosen on dev in Step 7 v2 (best chrF on LM input); test agrees |
| BART seed 0 | Same dev rule across the 3 Step 5 seeds: dev chrF on LM input 48.42 (seed 0) vs 48.20 vs 48.18 |
| Recognizer for the app: Step 6 recipe on **all 21 signers**, seed 1, full 60-epoch schedule, **last** weights kept | No validation signers left to pick an epoch. Step 6 evidence: the seed that ran all 60 epochs ended at 64.62 val top-1, within 0.6 of its best (65.17). Seeds 0/2 stopped early before the low learning-rate phase |
| The research numbers stay those of the 16-signer model (Step 6) | The 21-signer model has no unseen signers to test on; its real test is the Jeem/Mayesha test (8.4) |
| LM shipped as a full table logP[previous sign][next sign] at full precision (about 2 MB) | Browser decoding needs no Python. Rounding to 6 decimals flipped near-ties in the local test, so no rounding |
| Checks before anything goes into the app: LM table decodes the Step 7 v2 dev/test lattices exactly like Step 7 (expected 100%, same sign error rates); BART translates Step 7 test glosses one at a time exactly as in Step 7 | The app must reproduce the measured system, not a slightly different one |
| Upload to a **private** Hugging Face model repo (`<user>/asl-sign-to-english-assets`), licence CC BY-NC 4.0, with a model card (limits, data credits) | ASLG-PC12 is non-commercial. **Changed 2026-11-21:** Saika made the repo `saika105/asl-sign-to-english-assets` public, because the browser app must download the models without a login (it holds only model files, no training data or personal data). The app page itself goes public only after 8.4/8.5 |
| Speech: the whole sentence is read aloud once, at the end (browser voice); replay button and mute | Word-by-word speech would be confusing, and the LM needs the whole sequence |

## 8.2 Decisions (2026-11-21)
| Decision | Why / evidence |
|---|---|
| No server: everything (MediaPipe, recognizer, LM, BART, speech) runs in the visitor's browser; static hosting (Vercel or a static Hugging Face Space) | Free Hugging Face Spaces with a Python server now need a paid plan (Hugging Face docs, checked 2026-11-21); Render's free tier has 512 MB RAM / 0.1 CPU, too small for BART (about 560 MB). Bonus: privacy (video never leaves the device) and nothing to attack or overload |
| BART runs with Transformers.js 4.3.2 | Checked locally: its tokenizer gives exactly the training tokens (60/60); its greedy output equals Python greedy on the same ONNX (60/60, full precision and 8-bit) |
| **Transformers.js decodes greedily even when asked for 4 beams** (its generate loop keeps only the first candidate) | Found in its source code (dist/transformers.node.mjs, generate loop). Step 7 used 4 beams, so the 8.2 notebook measures what greedy costs (paired bootstrap) before we build. If greedy is clearly worse, the app needs its own beam search |
| ONNX export with a separate package folder (optimum-onnx 0.1.0 needs transformers 4.57; problem 9); tokenizer files copied unchanged from the checkpoint | The exporter cannot run with transformers 5.23. Every result is checked against the 5.23-trained model (4-beam rerun must equal Step 7) |
| 8-bit version (dynamic int8 weights, onnxruntime) measured next to full precision | Smaller download for visitors; the change in translations is measured, not assumed |
| Third variant measured: 8-bit encoder + full-precision decoder (about 410 + 540 = 620 MB) | Kaggle smoke (60 sentences): real 8-bit (218 MB) lost 3–6 BLEU-4 / 3.5 chrF vs full precision (867 MB), not yet significant. The in-between variant needs no new files (per-file dtypes in Transformers.js). 16-bit left out: the browser's CPU engine (WASM) handles fp16 models poorly |
| Node.js from pip (nodejs-wheel-binaries); npm installed with --ignore-scripts | Kaggle has no Node by default; the skipped script only downloads optional GPU files |

## 8.3 Decisions (2026-11-21)
| Decision | Why / evidence |
|---|---|
| Plain HTML + JavaScript modules, no build tools, no framework | Nothing to install for teammates; same files run locally and on Vercel |
| Libraries from the jsDelivr CDN at pinned versions: MediaPipe Tasks Vision 1.2.3 (Holistic Landmarker), ONNX Runtime Web 1.31.0-dev.20260914 (the build Transformers.js 4.3.2 ships with), Transformers.js 4.3.2 (same as the 8.2 check) | Pinned so the app cannot change by itself |
| Tracker model: `holistic_landmarker.task` from the address Google's Holistic Landmarker guide links to (huggingface.co/litert-community/MediaPipe-HolisticLandmarker) | The npm package README points to a different file name (`hand_landmark.task`) in the holistic folder, which looks like a typo; the official guide was followed |
| Same 95 points in the same order as training (left hand, right hand, 13 pose, 40 lips), same input packing (`toModelInput` = `to_model_input`) | Checked: identical to Python on 10 test clips |
| Manual sign cutting is the default (Space after each sign, Enter after the sentence); automatic mode exists but its three timing values are **temporary, not measured** | Project rule: no values chosen by Claude. 8.5 measures them from the testers' logs (the manual marks show where signs really start/end) |
| Left/right flip, trimming no-hand frames at sign edges, and landscape-webcam vs portrait-phone shape are **settings, not decided** | The model scales x and y with one number, so frame shape could matter, and the Kaggle handedness convention is not documented. The test log keeps raw points + video size, so 8.5 can measure each choice offline |
| Recogniser and Transformers.js each use their own copy of the same ONNX Runtime version, loading the WebAssembly file from the same address | Handing one runtime to Transformers.js 4.3.2 failed (problem 12); same address = one download thanks to the browser cache |
| Self-check after loading: 5 glosses must give exactly the 8-bit outputs recorded in 8.2 (`bart_js_q8_v1.jsonl`) | Proves the visitor's browser runs the measured model; result shown in "Testing" and saved in the log |
| Strict Content-Security-Policy (only self, jsDelivr, Hugging Face), no cookies, no analytics, camera allowed only for the site itself; file names of uploaded videos are not logged | Privacy and safety for a public page |
| Display text = BART output with punctuation joined and sentences/"I" capitalised; the raw output is logged | BART writes like its training references ("thanks for the pizza ."); scores were computed on the raw form |

## 8.4 Test material (prepared 2026-11-22)
Videos are recorded with a phone (no webcam needed): waist to above the head, both hands in view, one sign then hands down briefly. iPhone: Settings → Camera → Formats → Most Compatible (otherwise Chrome on Windows may not play the file). Before each video the tester types the intended signs in "Sentence you are about to sign", so the log pairs intention and result.

**Why the test uses only the 250 known signs:** the recogniser can only answer with one of its 250 signs, so a sign outside the list can never be right. What is new in the test is the **person** (none of the testers is in the training data; the app model was trained on all 21 signers, so this is its only unseen-signer test), the **camera and room**, and the **sentences**.

Practice words: HELLO, THANK-YOU, YES, NO, PLEASE, MOM, DAD, DOG, CAT, MILK.

Practice sentences (all signs in the 250; none appears in the Step 7 dev or test sets, checked against all 570 reference glosses; two first ideas that did — WHERE MY SHOE, and DOG HUNGRY inside "mom dog hungry" — were replaced. Not checked: the BART training pool, which is not on Claude's machine):
| # | Signs | Meaning |
|---|---|---|
| 1 | HELLO MOM | Hello, Mom. |
| 2 | THANK-YOU DAD | Thank you, Dad. |
| 3 | PLEASE WAIT | Please wait. |
| 4 | PUPPY HUNGRY | The puppy is hungry. |
| 5 | MY BROTHER HAPPY | My brother is happy. |
| 6 | GIRL DRINK MILK | The girl drinks milk. |
| 7 | CAT SLEEP BED | The cat sleeps on the bed. |
| 8 | WHERE MY JACKET | Where is my jacket? |
| 9 | BOY LOOK BIRD | The boy looks at the bird. |
| 10 | RAIN OUTSIDE NOW | It's raining outside now. |
| 11 | MY DOG LIKE SNOW | My dog likes snow. |
| 12 | GRANDMA LIKE ICE-CREAM | Grandma likes ice cream. |
| 13 | WE GO STORE TOMORROW | We'll go to the store tomorrow. |
| 14 | YESTERDAY DAD MAKE PIZZA | Dad made pizza yesterday. |

The 250 signs have no I/ME/YOU sign, so the sentences use names, MY and WE.

**Extra test (signs outside the list):** 2–3 signs that are not in the 250 (e.g. COMPUTER, TEACHER, SCHOOL), marked `outside-list: <word>` in the intended-sentence box. The app has no "unknown sign" answer, so it will show one of its 250 signs; the log shows how confident it was. Evidence for the limitations section of the report.

## Known limitations (before running)
- The app's recognizer has no held-out accuracy (all signers used for training).
- Webcam MediaPipe in the browser (MediaPipe Tasks) may give slightly different points than the phone recordings in the Kaggle data. Measured in 8.4/8.5 from the testers' logs.
- The BART check threshold (at least 90% identical translations when translating one sentence at a time instead of in batches) was set by Claude. Small differences can come from batch padding; the actual share is reported.

## Results
### 8.1a export (Kaggle, Cell 6, 2026-11-21) — EXPORT CHECKS PASSED
| Check | Result |
|---|---|
| LM table decodes the Step 7 v2 lattices like Step 7 | **100%** identical (1,710 lattices); vocabulary 250 = 250; dev SER 27.335 = 27.335; test SER 24.90 = 24.90 |
| LM in the app | 2-gram, Kneser-Ney with discount estimated from our counts, k = 10, λ = 1.0 |
| BART seed (dev chrF on LM input) | seed 0: 48.42 (seed 1: 48.20, seed 2: 48.18) |
| BART one sentence at a time vs Step 7 | **100%** identical on 50 test sentences; 0.118 s per sentence on a T4 GPU (CPU time to be measured in 8.2) |
| Versions | torch 2.11.0+cu130, transformers 5.23.0, onnxruntime 1.32.0 |

Harmless warning seen: transformers printed "Both max_new_tokens (=96) and max_length (=20) seem to have been set" once per sentence (the model's saved generation settings contain max_length 20). max_new_tokens = 96 takes precedence, which is the Step 7 setting; translations are identical. The app will pass only max_new_tokens.

### 8.1b final recognizer smoke (Kaggle) — passed
3,000 clips from all 21 signers, FINAL mode; 0.0717 s/step, 370 steps/epoch → at most 0.44 h for 60 epochs. ONNX = PyTorch (max logit difference 1e-6, same top-1 8/8).

### 8.1b final recognizer (Kaggle, full run, 2026-11-21)
94,477 clips, all 21 signers, 60 epochs (27.5 min), last weights kept. Training loss 4.90 → 1.23 (epoch 30) → 0.999 (epoch 60), almost the same curve as the Step 6 seed-1 model on 16 signers (5.03 → 1.21 → 0.993), so training behaved normally. ONNX = PyTorch on 256 clips (max logit difference 6e-6, same top-1 256/256), 9.9 MB. No held-out accuracy (by design). App files: `exports/step08/app_assets_v1/` (LM table 2 MB, labels, app config, model card, `recognizer/sign_rec_all_v1.onnx`); BART is in the Hugging Face repo only.

### 8.2 BART in the browser (Kaggle, full run, 2026-11-21) — all 1,890 Step 7 test sentences, BART seed 0
| Decoder | Download | ms / sentence (CPU) | Correct signs BLEU-4 / chrF | Recognizer top-1 | **Top-k + LM (app input)** |
|---|---|---|---|---|---|
| Step 7 (PyTorch, 4 beams) | — | — | 55.53 / 73.01 | 20.67 / 40.90 | 29.31 / 48.77 |
| PyTorch 4 beams (rerun) | — | — | 55.41 / 72.95 | 20.67 / 40.90 | 29.27 / 48.75 |
| PyTorch greedy | — | — | 54.03 / 71.71 | 20.21 / 40.72 | 28.86 / 48.55 |
| Browser, greedy, full precision | 867 MB | 157 | 54.03 / 71.71 | 20.21 / 40.72 | 28.86 / 48.55 |
| **Browser, greedy, 8-bit** | **218 MB** | **63** | 55.48 / 72.45 | 20.22 / 40.32 | 29.10 / 48.34 |
| Browser, greedy, 8-bit encoder + full decoder | 622 MB | 152 | 55.41 / 71.96 | 21.28 / 40.75 | 29.77 / 48.62 |

**Checks:** browser tokenizer = Python tokenizer for 1,890/1,890 sentences; browser full precision = PyTorch greedy for 1,890/1,890 (same tokens); 4-beam rerun = Step 7 text for 99.74% (5 sentences differ, scores within 0.12; cause: Step 7 translated in batches of 64, this run in batches of 32, so padding differs slightly).

**Paired tests (one-sided p for "better"; p near 1 = significantly worse):**
- Greedy vs 4 beams: correct signs −1.38 BLEU-4 (p 0.960) / −1.23 chrF (p 0.990), a small but real loss on perfect input; recognizer input −0.46 / −0.18 and LM input −0.42 / −0.20, not significant.
- 8-bit vs browser full precision, LM input: +0.24 BLEU-4 (p 0.36) / −0.20 chrF (p 0.72): no significant difference. vs Step 7 beam: −0.17 / −0.41 (p 0.65 / 0.84): not significant.
- 8-bit encoder + full decoder vs full precision, LM input: +0.91 BLEU-4 (p 0.012) / +0.07 chrF (p 0.44).

**Findings**
1. The browser library reproduces Python exactly; the only system change is greedy instead of 4-beam decoding.
2. Greedy costs about 1.3 points on perfectly recognised signs and nothing significant on the app's real input (recognizer + LM).
3. **Real 8-bit (218 MB, 2.5× faster) has no significant quality loss on the app's input.** The smoke test (60 sentences) suggested −6 BLEU-4; on 1,890 sentences that was noise. Lesson: small samples mislead, even in one direction.
4. On the app's input, all three browser versions lie within 1 BLEU-4 and 0.3 chrF of each other.

### 8.3 App checks (local, 2026-11-21)
**Browser code vs Python code** (`tests/make_cases.py` + `tests/check_js.mjs`, real recogniser and real LM table):
| Check | Result |
|---|---|
| Model input packing, 10 clips (1–257 frames, missing hands/face) | 10/10 identical (incl. NaN positions, length) |
| Recogniser in ONNX Runtime Web (WebAssembly) vs Python onnxruntime | top-1 10/10, top-10 order 10/10, max logit difference 3.3e-6 |
| Mirror point order | identical |
| LM Viterbi decoding, 300 lattices × 4 settings (λ, k) | 1,200/1,200 identical |

**Headless Chrome** (`tests/browser_test.py`; local copy of the site with the real security headers; real recogniser, LM, Transformers.js; a tiny random test BART; a stand-in tracker, because the test machine cannot download the MediaPipe model):
| Check | Result |
|---|---|
| Models load, 250 signs listed | ✅ (2.4 s locally) |
| Camera (Chrome's fake camera), automatic cutting: 2 signs → pause → sentence | ✅ |
| Manual cutting with Space / Backspace (undo) / Enter | ✅ |
| Video file (webm), sentence ends when the file ends | ✅ |
| Test log download: sentences, top-10 per sign, LM result, BART input/output, timings, every frame's points (192 values per frame) | ✅ |
| Console errors / security-policy blocks | none |
| Self-check | 0/5 — **expected**: the local BART is a tiny random model. The real check is on Saika's laptop (should be 5/5) |

Not testable here: the real MediaPipe tracker and the real 8-bit BART (no internet access to Hugging Face/jsDelivr in the test machine). Saika's first run covers both.

### 8.3 First run on Saika's laptop (app v1, 2026-11-25, Windows, Chrome 158)
Log: `glossflow_testlog_v1_2026-11-25T14-00-40.json`.
| Check | Result |
|---|---|
| Models load from Hugging Face and jsDelivr, tracker on the GPU | ✅ |
| Self-check (5 glosses vs 8.2 8-bit outputs) | **5/5 identical**, 463 ms per sentence: the public app runs the measured BART |
| Sentence 2, intended `hello mom` | top-1 HELLO (0.82), MOM (0.97) → LM kept → BART "hello and mom ." Signs 2/2 right; BART added "and" (a BART mistake, kept as it is; no hand-written fix) |
| Sentence 1, intended `hello mom` | top-1 SUN MOM BAD → LM PLEASE MOM BAD → "mom , please be bad ." Caused by the v1 manual mode (problem 16), not a fair test of the recogniser |
| Tracking speed | **about 8 frames per second** (median 113 ms between frames) at 1280×720 on the GPU. The training clips are phone videos at a higher frame rate, so a sign has fewer frames here than in training. Effect on accuracy is not measured yet: v2 logs the frame rate per sign and offers a 640×480 camera setting, so 8.5 can compare |

### 8.3 Saika's practice run (app v2, 2026-12-04, Windows, Chrome, GPU tracker)
Log: `glossflow_testlog_v2_2026-12-04T14-18-46.json`. Self-check 5/5. Same 4 practice sentences at two camera sizes (8 sentences, 18 signs).
| Camera size | Tracking speed (median) | Recogniser top-1 right | After LM right | Sentences with the intended meaning |
|---|---|---|---|---|
| 1280×720 | 9.1 frames/s | 9/9 | 9/9 | 3/4 |
| 640×480 | 8.8 frames/s | 8/9 (WAIT → WET, 0.30 vs 0.15) | **9/9** (LM fixed WET → WAIT) | 3/4 |
| **Total** | | **17/18** | **18/18** | **6/8** |

- Both wrong sentences are `hello mom` → "hello and mom ." (BART adds "and"; signs were right). "thank you , father ." for THANK-YOU DAD counted as right meaning.
- **Camera size does not change the speed on this laptop** (9.1 vs 8.8 frames/s), so 640×480 brings no benefit here; the limit is elsewhere (tracker cost per frame), not the image size.
- WAIT is the weakest sign (top-1 probability 0.15 and 0.30; confused with WET).
- **Limits of this result:** one hearing signer (Saika), 4 practised sentences repeated twice, all signs from the practice list. It shows the app works end to end on a real laptop; it is **not** a general accuracy number. The 8.4 tests (Jeem, Mayesha, more sentences) give that.

### 8.6 Deployment (done early, 2026-12-04)
| Item | Value |
|---|---|
| Public link | https://glossflow.vercel.app/ (Vercel Hobby, free; framework preset "Other", no build step) |
| Code | GitHub repo `glossflow` (public), uploaded from `GlossFlow_Repo_v2.zip`: app v2 + README + MIT licence (code only; models stay non-commercial) + `.gitignore` (blocks tokens, model files, data, test logs) |
| Check from Claude's side | Page served, title and footer show v2 |
| Still to check by Saika | Models load on the live site, self-check 5/5, one camera sentence (the live site has the strict security headers from `vercel.json`) |
| Note | First load is slow again: Chrome keeps a separate cache per website, so the Vercel site downloads the ~250 MB of models once more; later visits use the cache |

Why early: the original plan put 8.6 after the tests; Saika chose to deploy now (2026-12-04). Updates go live by uploading changed files to the GitHub repo; Vercel redeploys by itself. Automatic sign cutting stays non-default until 8.5 measures its values.

## Problems met and changes made
| # | Problem | Change | Why |
|---|---|---|---|
| 1 | Local test: LM table rounded to 6 decimals gave a different decoding for 8% of (near-random, fake) lattices | Table stored at full precision | Rounding flips near-ties; the app must decode exactly like Step 7 |
| 2 | Local test: the fake data's Step 7 vocabulary had only 220 signs, so the LM differs slightly from the app LM (250 signs) | The check now reports both vocabulary sizes; on the real data both must be 250 | Makes a mismatch's cause visible instead of hiding it |
| 3 | The recognizer training script needed a mode without validation signers | `train_rec.py` v2: FINAL mode (no validation, no early stopping, last weights kept, ONNX check on training clips) | Needed for the all-signer model |
| 7 | The 8.1 upload was skipped: the `HF_TOKEN` secret had never been added in Kaggle (Secrets window empty, 2026-11-21) | 8.2 notebook Cell 8 now also uploads the 8.1 files (from the attached 8.1 output) if they are not in the repo yet | The app needs the 8.1 files on Hugging Face |
| 8 | The Step 8.1 Kaggle notebook was deleted by mistake (2026-11-21), so its output (incl. the final recognizer's PyTorch checkpoint) is gone from Kaggle | Nothing the app needs is lost: the 8.1 zip has the LM table, labels, app config, model card and the recognizer ONNX; BART is the Step 5 seed-0 checkpoint. The zip is uploaded as a small Kaggle dataset; 8.2 Cell 8 uploads it + BART from Step 5. Lost: only `best.pt` of the final recognizer (re-trainable in about 30 min if ever needed) | Keep the app reproducible from what still exists |
| 9 | Kaggle Cell 2: creating a separate Python environment failed (`ensurepip` missing in Kaggle's Python) | The exporter's packages (transformers 4.57.6, huggingface_hub 0.36.2, tokenizers 0.22.2, optimum 2.1.0, optimum-onnx 0.1.0) go into their own folder (`exportlib`, pip --target --no-deps), used only by the export step via PYTHONPATH | Same versions as the working local test; the main environment stays on transformers 5.23 |
| 10 | Kaggle: the ONNX export crashed: Kaggle's image has `diffusers` installed, optimum imports it, and it needs a newer huggingface_hub than the exporter's folder has | The export script tells optimum that diffusers is not available (we do not use it); export now runs in-process. The browser step now stops with a clear message if the export is missing | Reproduced locally with diffusers 0.43.0 installed, then fixed and retested |
| 11 | Kaggle smoke: the "8-bit" merged decoder stayed 539.6 MB (= full precision); only the encoder shrank (328 → 82 MB). The merged decoder holds its two variants inside an If node, and dynamic quantization skips subgraphs by default | `quantize_dynamic(..., extra_options={"EnableSubgraph": True})`; local check: 35 quantized operations instead of 0 | The smoke-test "8-bit" scores measured an 8-bit encoder + full decoder, not the real 8-bit model; to be re-measured |
| 5 | Local test: the tokenizer settings saved by transformers 5.23 name a class (`TokenizersBackend`) that transformers 4.57 does not know; renaming it to `BartTokenizer` made 4.57 add a space before the first word (different first token) | Tokenizer files are copied unchanged; the browser library falls back to the plain tokenizer.json, which gives exactly the training tokens (checked 60/60, and checked again on the real model in 8.2) | A different first token would change translations |
| 6 | Local test: the npm shortcut inside the pip Node package was broken; Node was given relative paths from a different folder | npm started through its entry file with the package's own Node; absolute paths | Plumbing only |
| 12 | Local browser test: model loading failed with "Unsupported device: wasm" | Transformers.js keeps its own ONNX Runtime; the recogniser imports a separate copy of the same version; both point to the same WebAssembly folder | When given an outside runtime, Transformers.js 4.3.2 registers no devices (its source code) |
| 13 | Local browser test: the log's event type was overwritten by the video's file type | Event type is written last; video file type saved as `mime`, file name not saved | Bug found by the test |
| 14 | Opening `index.html` by double-click cannot work (browsers block JavaScript modules from files) | `local_server.py` + `start_mac.command` / `start_windows.bat`: a small local server with the same security headers; camera works on localhost | Saika and the testers need to run it before it is public |
| 15 | Saika's first run (2026-11-25): the main app area (video, buttons, settings) showed before the models were loaded, and the "Start the camera" text would stay over the video | `css/style.css` v1.1: one rule `[hidden] { display: none !important; }` | The page's own `display: grid` rule overrode the browser's hidden rule. The headless test did not catch it because it only checked the hidden attribute, not what is visible |
| 16 | Saika's first run: the first "sign" was 60 s long (391 frames: everything since the camera started) and Enter turned the movement after MOM (hands reaching for the keyboard, 12 s) into an extra sign, BAD | v2 manual mode: Space starts a sign, Space ends it; only frames between the two presses are used; Enter never creates a sign from leftover frames | v1 used all frames since the previous press. A signer needs a hand for the keyboard, so movement before and after each sign was always in the clip. Found in the test log, not on screen |
| 4 | Kaggle: Cell 1 ran for a very long time. Its file searches (`**` patterns, and `find_path` in `common.py`) walked through all 94k clip files of the attached competition data, several times | Searches now skip the `train_landmark_files` folder (`common.input_walk`); same fix in Cell 1. Notebook name stays v1 (only plumbing changed, no method change) | Steps 5 and 7 never attached the competition data, so it did not show up before |

## Versions
App v1: MediaPipe Tasks Vision 1.2.3, ONNX Runtime Web 1.31.0-dev.20260914-8d85527a0, Transformers.js 4.3.2; tested in Google Chrome (headless) with Playwright 1.63.
Local test: torch 2.15.0 (CPU), transformers 5.23.0, onnxruntime 1.29.0. Kaggle versions are recorded in the result files.
