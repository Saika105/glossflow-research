# GlossFlow research: notebooks, code and results

All experiments behind **GlossFlow** (ASL signs → gloss → English), the CSE4465 Natural Language Processing
project at ULAB (Fall 2026, course teacher Raihan Kibria).

- **Live app:** https://glossflow.vercel.app/ (app code: the `glossflow` repository)
- **Models:** https://huggingface.co/saika105/asl-sign-to-english-assets
- **Full report:** [`GlossFlow_Report_v14.md`](GlossFlow_Report_v14.md) (start here)

**Navigation:** [`NAVIGATION_v1.md`](NAVIGATION_v1.md): which notebook made which tables, figures and results.

## What is where
| Folder / file | What |
|---|---|
| `GlossFlow_Report_v14.md` | The whole project as a report, with a guide to every figure and table |
| `Proposal_Presentation.md` | The proposal |
| `steps/` | One log per step: what was done, decisions, results, problems, version history |
| `notebooks/` | The Kaggle/Colab notebooks of every step, **all versions** (v1, v2, …) as they were run |
| `src/` | Python modules (`sign_nlp`, `sign_rec`), latest version of each. Each notebook writes the exact version it used |
| `configs/` | YAML settings of every run |
| `results/tables/` | All result tables (`stepXX_table*_vN.md`) |
| `results/figures/` | All figures (`.png`) and the numbers behind them (`.csv`) |
| `results/stepXX/` | Summary files of each step (JSON/CSV) |
| `data/` | Our own everyday test set (270 hand-checked pairs) and the rule-made training pool |
| `handover/` | Handover files for teammates' tests |

## Steps
| Step | Notebook | Result |
|---|---|---|
| 2 Setup and data | `Step02_Setup_and_Data.ipynb` | ASLG-PC12 cleaned and split by gloss (76,085 / 2,006 / 3,001) |
| 3 Everyday test set | `Step03_Everyday_Test_Set_v3.ipynb` (v1, v2 kept) | 270 hand-checked everyday pairs |
| 4 Baselines | `Step04_Baselines_v2.ipynb` (v1 kept) | Domain gap: BART 89.0 → 17.4 BLEU-4 |
| 5 Everyday data | `Step05_Everyday_Data_v1.ipynb` | Everyday BLEU-4 17.4 → 68.8; shuffle training for sign order |
| 6 Sign recogniser | `Step06_Sign_Recognizer_v1.ipynb` | 64.3% top-1, 83.3% top-5 on unseen signers |
| 7 Robustness | `Step07_Robustness_v2.ipynb` (v1 kept) | n-gram LM: sign errors 35.7% → 24.9%, +9 BLEU-4 |
| 8.1 App models | `Step08_1_App_Models_v1.ipynb` | Final recogniser, LM table, exports |
| 8.2 BART in the browser | `Step08_2_BART_Browser_v1.ipynb` | 8-bit browser BART, same quality |

## Not in this repository (on purpose)
- **Datasets:** ASLG-PC12 is downloaded by the Step 2 notebook from Hugging Face; the Google ASL Signs data must be
  downloaded from Kaggle under its competition rules.
- **Model weights:** on Hugging Face (link above).
- **Secrets:** the Hugging Face token lives only in Kaggle Secrets.
- **Testers' logs:** they contain people's hand/body points.

## Licences
Code: MIT. Our everyday data is derived from Tatoeba (CC BY 2.0 FR). Models trained with ASLG-PC12
(CC BY-NC 4.0) are for non-commercial use only. Sign data: Google – Isolated Sign Language Recognition /
PopSign ASL v1.0 (CC BY 4.0).
