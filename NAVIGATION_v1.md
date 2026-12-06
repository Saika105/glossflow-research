# GlossFlow research repo: navigation (v1)

Which notebook made which results, figures and tables, step by step, in the order the work was done.
All paths are relative to this repository and clickable on GitHub. **★ = final version** (use this one); older
versions are kept for the history and marked **old, do not use for the report**.

**Start here:** [`GlossFlow_Report_v14.md`](GlossFlow_Report_v14.md) is the full report and slide guide.
The app's code is in the separate repo **`glossflow`**; the live app is https://glossflow.vercel.app/.

| Folder | What is in it |
|---|---|
| [`notebooks/`](notebooks/) | Every notebook, every version, as run on Colab/Kaggle |
| [`steps/`](steps/) | One log per step: decisions, problems, version history (read the step's log first) |
| [`results/tables/`](results/tables/) | Result tables (`stepXX_tableN_vN.md`) |
| [`results/figures/`](results/figures/) | Figures (`.png`; `.pdf` copies; `.csv` = the numbers behind a figure) |
| [`results/stepXX/`](results/) | Raw results per step: summaries, per-run results, per-item predictions |
| [`logs/`](logs/) | Training logs |
| [`configs/`](configs/) | Settings (YAML) of each run |
| [`data/`](data/) | Our own data (everyday test set and pools) |
| [`exports/`](exports/) | What the app downloads (model weights themselves are on Hugging Face) |
| [`src/`](src/) | Python modules, latest version (each notebook writes the exact version it used) |

---

## Step 1: Topic and plan
| | |
|---|---|
| Log | [`steps/Step01_Topic_and_Plan.md`](steps/Step01_Topic_and_Plan.md) |
| Also | [`Proposal_Presentation.md`](Proposal_Presentation.md) |
| Notebook | none |

## Step 2: Setup and data (Colab)
| | |
|---|---|
| Log | [`steps/Step02_Setup_and_Data.md`](steps/Step02_Setup_and_Data.md) |
| Notebook | ★ [`notebooks/Step02_Setup_and_Data.ipynb`](notebooks/Step02_Setup_and_Data.ipynb) |
| What it makes | Clean ASLG-PC12 split by gloss (76,085 / 2,006 / 3,001) and the Tatoeba file. The data itself is not in the repo: the notebook downloads it again |
| Shared code | [`src/text_utils.py`](src/text_utils.py) |

## Step 3: Everyday test set (Colab)
| | |
|---|---|
| Log | [`steps/Step03_Everyday_Test_Set.md`](steps/Step03_Everyday_Test_Set.md) |
| Notebooks | ★ [`notebooks/Step03_Everyday_Test_Set_v3.ipynb`](notebooks/Step03_Everyday_Test_Set_v3.ipynb) · old: [`v1`](notebooks/Step03_Everyday_Test_Set_v1.ipynb), [`v2`](notebooks/Step03_Everyday_Test_Set_v2.ipynb) (gloss rules changed meanings) |
| Data made | [`data/everyday_test_v3.csv`](data/everyday_test_v3.csv) (270 hand-checked test pairs) · [`data/everyday_pool_no_test_v3.csv`](data/everyday_pool_no_test_v3.csv) (training pool, test items removed) |
| Labelling proof | [`results/step03/audit_page_saika_v3.html`](results/step03/audit_page_saika_v3.html) (the click-to-label page) · [`results/step03/audit_answers_saika_v3.json`](results/step03/audit_answers_saika_v3.json) (Saika's 440 answers) |
| Key numbers | 69.0% OK / 24.0% gloss wrong / 7.0% bad sentence; kappa 0.687 (in the log) |
| In the report | Sections 5, 6.2; Slide 7 |

## Step 4: Baselines (Kaggle)
| | |
|---|---|
| Log | [`steps/Step04_Baselines.md`](steps/Step04_Baselines.md) |
| Notebooks | ★ [`notebooks/Step04_Baselines_v2.ipynb`](notebooks/Step04_Baselines_v2.ipynb) · old: [`v1`](notebooks/Step04_Baselines_v1.ipynb) (Colab, 30-hour bf16 problem) |
| Settings | [`configs/step4_v2.yaml`](configs/step4_v2.yaml) |
| Code | [`src/sign_nlp/train_seq2seq.py`](src/sign_nlp/train_seq2seq.py), [`eval_llm.py`](src/sign_nlp/eval_llm.py), [`metrics.py`](src/sign_nlp/metrics.py), [`report.py`](src/sign_nlp/report.py) |
| Tables | [`step04_table1_baselines_v2.md`](results/tables/step04_table1_baselines_v2.md) (main) · [`step04_table2_by_length_v2.md`](results/tables/step04_table2_by_length_v2.md) |
| Figures | [`step04_fig1_domain_gap_v2.png`](results/figures/step04_fig1_domain_gap_v2.png) (domain gap) · [`step04_fig2_by_length_v2.png`](results/figures/step04_fig2_by_length_v2.png) · [`step04_fig3_training_curves_v2.png`](results/figures/step04_fig3_training_curves_v2.png) (training curves) |
| Raw results | [`results/step04/summary_v2.json`](results/step04/summary_v2.json) · [`results/step04/step04_per_run_v2.csv`](results/step04/step04_per_run_v2.csv) |
| In the report | Sections 8.1, 8.5; Slides 4, 11, 14 |

## Step 5: Everyday training data (Kaggle)
| | |
|---|---|
| Log | [`steps/Step05_Everyday_Data.md`](steps/Step05_Everyday_Data.md) |
| Notebook | ★ [`notebooks/Step05_Everyday_Data_v1.ipynb`](notebooks/Step05_Everyday_Data_v1.ipynb) |
| Settings | [`configs/step5_v1.yaml`](configs/step5_v1.yaml) |
| Code | [`src/sign_nlp/data.py`](src/sign_nlp/data.py), [`report_step05.py`](src/sign_nlp/report_step05.py) |
| Tables | [`step05_table1_v1.md`](results/tables/step05_table1_v1.md) (main) · [`step05_table2_paired_v1.md`](results/tables/step05_table2_paired_v1.md) (significance) |
| Figures | [`step05_fig1_everyday_v1.png`](results/figures/step05_fig1_everyday_v1.png) (English order vs shuffled) · [`step05_fig2_dev_curves_v1.png`](results/figures/step05_fig2_dev_curves_v1.png) (dev curves) |
| Raw results | [`results/step05/summary_v1.json`](results/step05/summary_v1.json) |
| Model used later | the **shuffle** model (bart_mix_shuffle), seed 0: used in Step 7 and in the app |
| In the report | Sections 8.2, 8.5; Slides 8, 11, 14 |

## Step 6: Sign recogniser (Kaggle)
| | |
|---|---|
| Log | [`steps/Step06_Sign_Recognizer.md`](steps/Step06_Sign_Recognizer.md) |
| Notebook | ★ [`notebooks/Step06_Sign_Recognizer_v1.ipynb`](notebooks/Step06_Sign_Recognizer_v1.ipynb) |
| Settings | [`configs/step6_v1.yaml`](configs/step6_v1.yaml) |
| Code | [`src/sign_rec/`](src/sign_rec/): `prep.py`, `features.py`, `model.py`, `train_rec.py`, `report_step06.py` |
| Tables | [`step06_table1_accuracy_v1.md`](results/tables/step06_table1_accuracy_v1.md) · [`step06_table2_demo_signs_v1.md`](results/tables/step06_table2_demo_signs_v1.md) · [`step06_table3_confusions_v1.md`](results/tables/step06_table3_confusions_v1.md) |
| Figures | [`step06_fig1_training_v1.png`](results/figures/step06_fig1_training_v1.png) (training/validation curves; numbers: [`.csv`](results/figures/step06_fig1_training_v1.csv)) · [`step06_fig2_per_sign_v1.png`](results/figures/step06_fig2_per_sign_v1.png) (accuracy per sign; [`.csv`](results/figures/step06_fig2_per_sign_v1.csv)) |
| Raw results | [`results/step06/`](results/step06/): `summary_v1.json`, `rec_s0/s1/s2_v1.json` (per seed), `*_test_confusion_v1.npy` (confusion matrices, used for macro precision/recall), `*_test_top10_v1.csv.gz` (top-10 predictions per clip), `prep_summary_v1.json` |
| Logs | [`logs/step06/`](logs/step06/) |
| Precision / recall / F1 | [`step06_table4_prf_v1.md`](results/tables/step06_table4_prf_v1.md) (macro + weighted) · [`step06_table5_prf_signs_v1.md`](results/tables/step06_table5_prf_signs_v1.md) (best/worst signs) · [`step06_prf_per_sign_v1.csv`](results/figures/step06_prf_per_sign_v1.csv) (all 250 signs) · [`step06_fig3_confusion_v1.png`](results/figures/step06_fig3_confusion_v1.png) (confusion matrix) · [`step06_fig4_prf_v1.png`](results/figures/step06_fig4_prf_v1.png) (precision vs recall) · made by [`src/sign_rec/report_confusion.py`](src/sign_rec/report_confusion.py) |
| Release model | rec_s1 (best on validation) |
| In the report | Sections 8.3, 8.5; Slides 9, 12, 14 |

## Step 7: Robustness to recognition mistakes (Kaggle)
| | |
|---|---|
| Log | [`steps/Step07_Robustness.md`](steps/Step07_Robustness.md) |
| Notebooks | ★ [`notebooks/Step07_Robustness_v2.ipynb`](notebooks/Step07_Robustness_v2.ipynb) · old: [`v1`](notebooks/Step07_Robustness_v1.ipynb) (discount 0.75, all-noisy training) |
| Settings | ★ [`configs/step7_v2.yaml`](configs/step7_v2.yaml) · old: [`step7_v1.yaml`](configs/step7_v1.yaml) |
| Code | [`src/sign_nlp/lm.py`](src/sign_nlp/lm.py) (Kneser-Ney LM + Viterbi), [`lm_rescore.py`](src/sign_nlp/lm_rescore.py), [`step7_prepare.py`](src/sign_nlp/step7_prepare.py), [`report_step07.py`](src/sign_nlp/report_step07.py) |
| Tables (★ v2) | [`step07_table1_signs_v2.md`](results/tables/step07_table1_signs_v2.md) (sign errors) · [`step07_table1b_perplexity_v2.md`](results/tables/step07_table1b_perplexity_v2.md) · [`step07_table2_translation_test_v2.md`](results/tables/step07_table2_translation_test_v2.md) (main) · [`step07_table2_translation_dev_v2.md`](results/tables/step07_table2_translation_dev_v2.md) · [`step07_table3_paired_v2.md`](results/tables/step07_table3_paired_v2.md) (significance) · [`step07_table4_examples_v2.md`](results/tables/step07_table4_examples_v2.md) (examples) |
| Figures (★ v2) | [`step07_fig1_lm_tuning_v2.png`](results/figures/step07_fig1_lm_tuning_v2.png) (LM settings on dev) · [`step07_fig2_translation_v2.png`](results/figures/step07_fig2_translation_v2.png) (main result; [`.csv`](results/figures/step07_fig2_translation_v2.csv)) |
| Raw results (★ v2) | [`results/step07/`](results/step07/): `summary_v2.json`, `lm_rescore_v2.json`, `lm_grid_v2.csv`, `prepare_summary_v2.json`, `bart_shuffle_s*_v2.json`, `bart_noise_v1_s*_v2.json`, `bart_mix_s*_v2.json` |
| Data made | [`data/processed/step07_decoded_v2.csv`](data/processed/step07_decoded_v2.csv) (recogniser output) · [`data/processed/everyday_pool_noisy_v2.csv`](data/processed/everyday_pool_noisy_v2.csv) (noisy training glosses) |
| Old, do not use for the report | everything ending in `_v1` in Step 7: `step07_table*_v1.md`, `step07_fig*_v1.png`, `results/step07/*_v1.*`, `data/processed/*_v1.csv`, `logs/step07/*_v1.log` |
| In the report | Sections 6.6, 8.4; Slides 9, 12, 13 |

## Step 8: Web app (Kaggle + browser)
| | |
|---|---|
| Log | [`steps/Step08_Web_App.md`](steps/Step08_Web_App.md) |
| 8.1 Notebook | ★ [`notebooks/Step08_1_App_Models_v1.ipynb`](notebooks/Step08_1_App_Models_v1.ipynb): final recogniser on all 21 signers, LM table, exports |
| 8.1 Settings | [`configs/step8_export_v1.yaml`](configs/step8_export_v1.yaml) · [`configs/step8_rec_v1.yaml`](configs/step8_rec_v1.yaml) |
| 8.1 Results | [`results/step08/export_summary_v1.json`](results/step08/export_summary_v1.json) (LM table = Step 7, 100%) · [`results/step08/rec_all_s1_v1.json`](results/step08/rec_all_s1_v1.json) (final recogniser) · logs: [`logs/step08/`](logs/step08/) |
| 8.1 Exports | [`exports/step08/app_assets_v1/`](exports/step08/app_assets_v1/): `lm_bigram_v1.json`, `labels_v1.json`, `app_config_v1.json`, `recognizer/` (weights on Hugging Face) |
| 8.2 Notebook | ★ [`notebooks/Step08_2_BART_Browser_v1.ipynb`](notebooks/Step08_2_BART_Browser_v1.ipynb): greedy vs beam, ONNX export, 8-bit check |
| 8.2 Settings | [`configs/step8_bart_web_v1.yaml`](configs/step8_bart_web_v1.yaml) |
| 8.2 Table | [`step08_table1_bart_web_v1.md`](results/tables/step08_table1_bart_web_v1.md) |
| 8.2 Raw results | [`results/step08/bart_web_summary_v1.json`](results/step08/bart_web_summary_v1.json) · `bart_pt_*_v1.jsonl` (PyTorch outputs) · `bart_js_*_v1.jsonl` (browser outputs: fp32, q8, q8enc_fp32dec) · `bart_js_tokenizer_check_v1.json` |
| Smoke tests | files with `smoke` in the name: quick test runs, not results |
| 8.3–8.6 App | code in the **`glossflow`** repo; tests and first runs described in the Step 8 log |
| In the report | Sections 6.7, 8.6, 8.7; Slide 15 |

---

## Report and other files
| File | What |
|---|---|
| [`GlossFlow_Report_v14.md`](GlossFlow_Report_v14.md) | Full report + slide guide (section 13 = figure guide) |
| [`GlossFlow_Practice_Sentences_v1.md`](GlossFlow_Practice_Sentences_v1.md) | 80 practice sentences for the app |
| [`Proposal_Presentation.md`](Proposal_Presentation.md) | Proposal |
| [`handover/`](handover/) | Jeem's test handover |
| [`results/LEDGER.md`](results/LEDGER.md), [`results/LEDGER_step07_v2.md`](results/LEDGER_step07_v2.md) | Run ledgers (what ran when) |

## Version history of this file
| Version | Change |
|---|---|
| v1 (2026-12-05) | First version: step-by-step map of notebooks → logs → settings → tables → figures → raw results |
