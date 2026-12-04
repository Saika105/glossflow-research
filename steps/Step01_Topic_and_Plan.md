# Step 1 — Topic, base paper, datasets and plan

What was decided in Step 1, and every problem, change and reason. (Each later step has its own file in this folder.)

---

## How the plan changed: versions of the idea (read this first)
The project did not start as "ASL gloss → English". It changed four times. Each change was forced by a measured fact, not by taste.

| Plan version | What we wanted to do | Why it did not work / why we changed | What came next |
|---|---|---|---|
| **Plan v1** | Bangla sign language, full sentences ("ami bhat khabo" → a Bangla sentence) | No public Bangla dataset links sign videos to sentences. The Bangla gloss data from the paper (Bangla-SGP) was never released, and asking the authors would take too long | Plan v2 |
| **Plan v2** | Bangla word-level signs (BdSLW60) and beat the paper's 75.1% accuracy | Other papers had already reached 84.48% and 95.5%, so "beating 75.1%" was no longer a contribution. It was also a vision gap, not an NLP gap, and this is an NLP course | Plan v3 |
| **Plan v3** | English/ASL, full video → sentence (How2Sign) | Published systems score close to 0 BLEU here without huge data and GPUs. Not doable in one semester on an 8 GB GPU | Plan v4 |
| **Plan v4 (final)** | Recognize **single signs** from MediaPipe keypoints (250 signs), then turn the sign sequence (gloss) into an English sentence. Our NLP contributions fix two limitations named in the base paper (Chen & Wang 2026): the domain gap (Step 5) and robustness to recognizer mistakes (Step 7) | All data is downloadable today; the NLP part is where the course topics are; it fits the hardware | — |

**Smaller changes inside Plan v4**
- **Where code runs:** PC with RTX 5060 → Colab + Drive (no 40 GB download onto a PC) → **Kaggle** for GPU runs, after Colab's free GPU limit ran out in Step 4. The notebooks detect the platform themselves.
- **Synthetic data in Step 5:** first plan = compare "rules make the glosses" vs "an LLM makes the glosses". Dropped, because the LLM version needs a paid API or a big local model. Step 5 instead compares rules vs rules + shuffled sign order (see Step 5).
- **Course coverage:** after the teacher's requirement, an n-gram language model (Step 7), an LLM baseline (Step 4), text-to-speech (Step 8) and an ethics section (Step 9) were added, so every CSE4465 topic appears in the project.

## The pipeline at a glance
| Step | What | Status |
|---|---|---|
| 1 | Topic, base paper, plan | ✅ |
| 2 | Download and split the data | ✅ |
| 3 | Build an everyday test set (270 sentences) | ✅ (v3) |
| 4 | Baselines: scratch Transformer, BART, LLM | ✅ (v2) |
| 5 | Contribution 1: everyday training data vs the domain gap | ✅ (v1): everyday BLEU-4 17.4 → 68.8; shuffle training keeps 53.4 on shuffled signs |
| 6 | Sign recognizer (Kaggle `asl-signs`) | ✅ (v1): 64.3% top-1, 83.3% top-5 on unseen signers |
| 7 | Contribution 2: robustness to recognizer mistakes | ✅ (v2): n-gram LM about +9 BLEU-4 / +8 chrF on real recognizer errors; noise-trained BART no reliable gain; app = Step 5 BART + top-10 + 2-gram LM |
| 8 | **Public web app (GlossFlow)**, all in the browser: 8.1 app models; 8.2 BART in the browser; 8.3 build the app; 8.4 Jeem/Mayesha test; 8.5 measure pauses and point settings; 8.6 publish (Vercel + GitHub) | running: 8.1–8.3 ✅ (app v1 built and checked); next: Saika's first run, then 8.4 |
| 9 | Report and slides | later |

Each step has its own file in this folder. Every file starts with its **version history**: what each version did, why it failed, and what the next version changed.

## Step 0 — Topic and scope (decided 2026-11-16)

**Final topic:** ASL (English) sign language pipeline. Isolated signs are recognized from MediaPipe keypoints, then the recognized glosses are translated into an English sentence. The main contribution is on the NLP (gloss → English) side.

**Base paper:** Chen & Wang (2026), "Improving Sign Language-Gloss Translations With Pretrained Models", *IEEE Access* vol. 14, DOI 10.1109/ACCESS.2026.3665295. (Check the journal's quartile on SJR before stating it in the report.)

**Limitations of the base paper that we target:**
1. *Robustness:* pretrained models lose more quality than a small scratch model when glosses come from a real recognizer. The authors say future work should focus on robustness-oriented fine-tuning. → our Contribution 2.
2. *Domain alignment:* the authors show in-domain data helps. But the ASL benchmark (ASLG-PC12) is rule-generated from formal written English, not everyday signing. → our Contribution 1.

**Datasets (all downloadable without asking anyone):**
- ASLG-PC12 (Hugging Face `aslg_pc12`, 87,710 gloss–English pairs, CC BY-NC 4.0)
- Google ASL Signs / PopSign (Kaggle `asl-signs`, 250 signs, MediaPipe landmarks, about 40 GB zipped)
- Tatoeba English sentences (CC BY), used as the source of everyday sentences

**Where things run:** Colab + Google Drive for data prep and NLP training (Steps 2–5, 7). Kaggle Notebook for the sign recognizer (Step 6), because the `asl-signs` data is already on Kaggle. Notebooks run on either platform as a backup. Laptops only run the demo (Step 8). The PC is a last-resort backup.

### Problems and changes so far
| # | Problem | Change | Why |
|---|---|---|---|
| 1 | Bangla sentence-level sign data not public | Dropped Bangla sentence-level work | No video→sentence dataset is available |
| 2 | BdSLW60's 75.1% was already beaten (84.48%, 95.5%) | Dropped "beat BdSLW60" as the contribution | The gap was already closed by others |
| 3 | Bangla-SGP gloss data not released; no time to request it | Switched to English/ASL | Everything needed is downloadable today |
| 4 | Full ASL video→sentence (How2Sign) scores near 0 BLEU without huge data | Using isolated signs + gloss→text instead | Feasible on 8 GB in one semester |
| 5 | LLM-written gloss data needs an API or a big local model | Contribution 1 now compares two rule-based generators; the LLM version is optional | Saves cost and time, and stays reproducible |
| 6 | Teacher requires the project to show the CSE4465 concepts | Added: n-gram language-model rescoring (Step 7), a small local LLM baseline (Step 4), text-to-speech in the demo (Step 8), and an ethics section (Step 9). Each step's notebook explains which course topic it uses | Every course topic now maps to a concrete part of the project |
| 7 | Moving a 40 GB dataset between PC and laptop is slow and error-prone | Switched to Colab (NLP steps) + Kaggle Notebook (sign recognizer); the PC is now only a backup | No large downloads; the dataset is already on Kaggle; teammates can run notebooks in a browser on Mac or Windows |
| 8 | Saika wants the system deployed for **the general public**, not only shown on friends' laptops (2026-11-20) | Step 8 becomes a free public web app (planned: Hugging Face Space). The webcam and MediaPipe run in the user's browser, so no video leaves their computer; the recognizer (ONNX) also runs in the browser; the sentence model (BART + everyday, rules + shuffle) runs on the server CPU; text-to-speech in the browser. Before publishing: (1) Jeem/Mayesha webcam test with measured accuracy; (2) a clear notice on the page: 250 signs only, student research prototype, not an ASL translator; (3) licence credits: PopSign/asl-signs data is CC BY 4.0 (credit required; the Kaggle copy's extra terms are still to be checked), ASLG-PC12 is CC BY-NC (so the app must stay free, non-commercial) | A public sign-language tool that overclaims could mislead Deaf users; browser-side processing protects users' privacy. **Updated 2026-11-21 (Step 8.2):** no server at all: BART also runs in the browser (8-bit, Transformers.js), hosted as a static site on Vercel, because free Hugging Face Spaces with a server now need a paid plan and Render's free tier is too small for BART |
---

## Course-topic mapping (CSE4465, Fall 2026)

| Course topic (week) | Where it appears in the project |
|---|---|
| Regular expressions, tokenization (W1–6) | Gloss cleanup with regex (ASLG prefixes, `fs-` fingerspelling tags); BPE subword tokenizer of BART |
| Text preprocessing and parsing (W6, CO2) | Gloss generation rules: spaCy lemmatization, POS tagging, dependency parsing |
| Probability, language models | Bigram/trigram language model with smoothing to rescore the recognizer's top-k signs (noisy channel) |
| Information retrieval (W2) / DSSM | Optional: embedding-based retrieval baseline (nearest training sentence) |
| ML overview, classification (W3–5) | Sign recognizer = 250-class classifier; accuracy, macro-F1, confusion matrix |
| Sequence learning, deep learning (W5, W8) | Keypoint sequence model; Transformer seq2seq with attention |
| Large language models (W9) | BART pretrained LM fine-tuning; small local instruct LLM as a few-shot baseline |
| Vision-language models (W10) | Full video → keypoints → text pipeline (cross-modal) |
| Speech processing (W11) | Text-to-speech of the output sentence in the demo |
| Ethics (W12) | Report section: consent and data sources, Deaf community involvement, gloss ≠ sign language, bias, license limits, over-trust risk |
| Evaluation | BLEU-1–4, chrF, ROUGE-L, METEOR

---

## Training Guide: how it applies to this project (decided 2026-11-19)

The supervisor's Training Guide (29 rules) is written for multi-day runs on a dedicated GPU machine. This project runs on Colab/Kaggle notebooks with short sessions, so each rule is **applied as written**, **adapted** to notebooks, or **skipped** with a reason.

### Applied as written
| § | Rule | Where in this project |
|---|---|---|
| 1 | Modular code, one shared result format | Shared code in `src/` (`text_utils.py` now; data, train, eval and viz modules from Step 4). Every system (baselines, ours, LLM) writes the same `{"metrics", "records", "meta"}` file |
| 3 | Resumability | Done-markers for data steps; training auto-resumes from the last checkpoint; evaluation appends one line per item to `*.partial.jsonl` and skips finished items; atomic writes (`.tmp` → rename) |
| 5 | All settings in YAML; save the resolved config | `configs/config.yaml` (+ per-experiment files from Step 4); each run saves `config.resolved.yaml` with versions and data hashes |
| 6 | Paths from `.env`; secrets separate | `.env` written per platform; `HF_TOKEN` only in Colab/Kaggle Secrets, never in code |
| 7 | Seeds, pinned versions, results ledger | Seed 42 from config; versions recorded per step; `results/LEDGER.md` maps each result file to the notebook that made it |
| 10 | Smoke test before full runs | Every training notebook first runs ~20 seeded items into a scratch folder, then the full run |
| 14 | Per-item predictions; metrics from one shared function; uncertainty | Every translation saved per item; one `compute_metrics()` for all systems; **3 seeds (mean ± std) and bootstrap 95% intervals** on headline numbers |
| 15, 18 | Figures from saved results, one style module, colour-blind palette, numbers saved as CSV, PDF + PNG, no titles | `src/viz/style.py` (Okabe-Ito colours, one colour per system); `results/figures/` + `results/figures/data/*.csv` |
| 20 | Hugging Face: pin model revisions, save self-contained models | Model ID + commit hash in YAML; saved models include tokenizer, config, metrics and a model card |
| 22 | Validate on the task metric; keep the best checkpoint | Validation BLEU/chrF on a seeded dev subset at each checkpoint; best copied to `best_checkpoint/`; **reported checkpoint = best on validation** (decided now, before training) |
| 23 | Verify dataset facts on the real files and date them | e.g. "Tatoeba: 2,041,097 English sentences, checked 2026-11-18" in code comments and step logs |
| 24 | Analysis from saved predictions, no GPU | Bootstrap, tables and figures run on CPU from result files |
| 29 | Low-end GPU / OOM playbook | Colab T4 and Kaggle T4/P100 are **not** bf16 cards → use fp16 with a gradient scaler; peak-memory check on the longest input before full training; record the GPU and its limits in each run |

### Adapted to notebooks
| § | Rule | Adaptation |
|---|---|---|
| 2, 4 | Cron restart, web dashboard | Colab/Kaggle can't run cron or host a dashboard. Instead: resumable notebooks (rerun = continue), progress lines with rate and ETA, TensorBoard inside the notebook |
| 8, 13 | Log files, TensorBoard | One log per experiment in `logs/`; TensorBoard event files in `runs/<run>/` on Drive, viewed inline |
| 11 | File layout | Same folder names, inside `MyDrive/sign-nlp-project/` |
| 21 | Makefile entry point | Notebooks are the entry points (one per step); each is resumable and safe to rerun |
| 26 | Handoff bundles | Moving a run between Colab and Kaggle: copy the run folder (config + checkpoint) and rerun the same notebook |
| 27 | Export and demo | Recognizer exported to ONNX for the laptop demo (Mac + Windows CPU) |

### Skipped (with reason)
| § | Rule | Why skipped |
|---|---|---|
| 16, 17 | Image grids, animations | Vision-dataset rules. Optional later: one keypoint animation for the presentation |
| 19 | Cron/process garbage collection | No cron jobs or background processes on Colab. Covered instead by "files you can delete" after each step and a checkpoint retention setting (keep last 2 + best) |
| 20.6, 25 | Shared model store, release packaging | One small course project; a final zip with SHA256 checksums for submission is enough |
| 28 | Hardware stress diagnostics | No own machine running long jobs |

**Gaps found in Steps 2–3 when checked against the guide:**
- Step 2 did not pin the ASLG-PC12 dataset revision or save data hashes. Fix: Step 4 records the Hugging Face dataset commit and the SHA256 of the split files in its metadata.
- Step 3 lacked a metadata block, atomic writes and a ledger. Fixed before its first run (see the Step 3 log, problem 6).
