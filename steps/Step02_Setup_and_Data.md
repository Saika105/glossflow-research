# Step 2 — Setup and data download

**Status:** ✅ done (run on Colab, 2026-11-18). All 9 smoke tests passed.
**Notebook:** `Step02_Setup_and_Data.ipynb`
**Runs on:** Colab (saves to Google Drive in `MyDrive/sign-nlp-project/`). Also runs on Kaggle or a local computer, detected automatically.

## Version history (read this first)
Step 2 needed **only one version**. It ran on Colab the first time and all 9 smoke tests passed, so nothing had to be redone.

The important decision here was **how to split the data**. A naive random split would put the same sentence in both training and test (ASLG-PC12 repeats sentences), and the model would look better than it is. So we removed exact duplicates (6,618) and split **by gloss**: a gloss is never in two splits.

## What this step does
1. Detects the platform and sets the project folder.
2. Creates the folders, a `.env` file (paths for this machine) and `configs/config.yaml` (settings: seed, split sizes, download sources).
3. Downloads ASLG-PC12 from Hugging Face (`achrafothman/aslg_pc12`, with `aslg_pc12` as a fallback) and the Tatoeba English sentence export.
4. Cleans ASLG-PC12 (line breaks, extra spaces, empty rows), removes exact duplicate pairs, and measures it.
5. Splits ASLG-PC12 into train / dev / test.
6. Runs smoke tests and saves a summary.

## Decisions
| Decision | Why |
|---|---|
| Make our own train/dev/test split (seed 42; 3,000 test glosses, 2,000 dev glosses, the rest train) | The Hugging Face copy has only one split. I could not verify the exact split files used by Yin & Read / the base paper. |
| Split **by gloss**, so the same gloss never appears in two splits | ASLG-PC12 contains repeated sentences. Without this, test sentences could also be in training, which would make scores look better than they are. |
| Remove exact duplicate gloss–text pairs before splitting | Same reason (leakage), and it makes the counts honest. |
| Keep gloss prefixes (`DESC-`, `X-`, …) for now; only count them | Removing them is a preprocessing choice for Step 4, where it can be tested with numbers. |

**Consequence to state in the report:** because our split differs from published papers, our ASLG-PC12 scores are **not directly comparable** to their numbers. We compare our own models with each other on the same split.

## Results
Source: `results/step02/summary.json`

| Measure | Value |
|---|---|
| ASLG-PC12 rows downloaded | 87,710 |
| Empty rows removed | 0 |
| Exact duplicate pairs removed | 6,618 (7.5%) |
| Rows after cleaning | 81,092 |
| Train / dev / test rows | 76,085 / 2,006 / 3,001 |
| Gloss length (words): mean / max | 12.31 / 54 |
| English length (words): mean / max | 13.73 / 59 |
| Rows with prefixed gloss tokens (`X-`, `DESC-`, …) | 74,811 (92.3%) |
| Mean word overlap, gloss vs English | 0.56 |
| Tatoeba English sentences | 2,041,097 |
| Tatoeba sentences with 3–8 words | 1,446,457 |
| Tatoeba mean length (words) | 7.72 |
| Smoke tests | 9 / 9 passed |

**What the numbers tell us**
- Dev and test have slightly more rows than 2,000 / 3,000 because the split is by gloss, and a few glosses have more than one English sentence. This is expected.
- The test examples are European Parliament language ("commission", "treaty", British spelling "honour"). This confirms the domain gap we target: ASLG-PC12 is formal, while our use case is everyday talk.
- Average ASLG sentence: about 14 words. Average Tatoeba sentence: about 8 words. Everyday sentences are much shorter, which is a second sign of the domain difference.
- 92% of rows contain prefixed gloss tokens, so how we handle the prefixes matters. It will be tested in Step 4.
- ASLG English text is **lowercased, with spaces around punctuation** ("simple , clear"), but Tatoeba is normal text ("Simple, clear."). Both must be normalized the same way before training and scoring, otherwise BLEU would be unfair. This is handled in Step 3.

## Problems met and changes made
| # | Problem | Change | Why |
|---|---|---|---|
| — | none yet | | |

## Versions
| Package | Version |
|---|---|
| datasets | 4.8.5 |
| pandas | 2.2.3 |
| pyyaml | 6.0.3 |
| Python | 3.13.18 |
