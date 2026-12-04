# Step 3 — Everyday test set (v3)

**Status:** ✅ done (v3, Colab, 2026-11-19). Final everyday test set: **270 pairs**. All 8 smoke tests passed. (v1 and v2 retired after gloss-rule errors were found in their outputs.)
**Notebook:** `Step03_Everyday_Test_Set_v3.ipynb` (v1, v2 retired)
**Runs on:** Colab (CPU is enough). Saves to `MyDrive/sign-nlp-project/`.
**New shared module:** `src/text_utils.py` (v3), written by the notebook. Reused in Steps 4, 5 and 7.

## Version history (read this first)
**Goal of this step:** a test set of everyday sentences with correct glosses, because ASLG-PC12 is formal parliament language and tells us nothing about everyday signing. The glosses are made by rules (spaCy). Each version was stopped as soon as we found glosses that change the meaning, because a wrong gloss in a test set punishes a model for a correct translation.

| Version | What it did | What went wrong (measured or seen in outputs) | What the next version changed |
|---|---|---|---|
| **v0 (never delivered)** | First rule set, tested on example sentences before giving it to Saika | "It is raining" → HE-SHE-IT RAIN (a dummy "it" became a pronoun sign). "There is a dog" was rejected because spaCy calls "is" a main verb | Dummy "it"/"there" dropped; every form of "be" dropped |
| **v1** | Full Colab run: 2,041,097 Tatoeba sentences → 3,825 usable pairs | Small words that carry meaning were silently dropped: "She went **without** saying why" → HE-SHE-IT GO SAY WHY (meaning flipped). "**How** many apples?" → MANY APPLE (question lost) | v2: a "meaning words" list. If such a word has no sign, the sentence is **rejected** instead of glossed wrongly |
| **v2** | Same run with the new rule → 3,610 pairs | Modal verbs were still dropped: "We **shouldn't** have stayed up all night" → WE NOT STAY UP ALL NIGHT. Wrong word sense: "glass**es** on the table" → GLASS-WINDOW (the sign means window glass) | v3: modal verbs (should, must, could, would, might, may…) added to the reject list; "glass" no longer maps to GLASS-WINDOW |
| **v3 (final ✅)** | 3,474 pairs → 400 hand-checked by Saika (+40 hidden repeats) → **270 correct pairs** = the everyday test set | Not a bug, a result: the rules are still wrong **24%** of the time, mostly word-sense problems no rule can catch ("puzzled" → PUZZLE the toy) | Wrong items removed by the hand check. The 3,074 unchecked pairs go to Step 5 (known to be noisy) |

**Why v1 and v2 were caught before labelling:** after every run, sample glosses were read and compared with their sentences. Errors were found in the outputs, so no labelling work was wasted. All v1/v2 files were renamed or retired, so no old file can be mixed with v3.

**Labelling decisions:** the plan first had teammates label too. Changed to Saika alone, with 40 hidden repeated items to measure self-consistency (85% same answer, kappa 0.687 = "substantial"). The page also got fixes: Undo went back only one item; the item IDs showed which items were repeats; repeats came too close (fixed to ≥ 100 items apart).

## What this step does
1. Loads the 250 sign labels (`sign_to_prediction_index_map.json` from the Kaggle `asl-signs` data page).
2. Pre-filters the 2,041,097 Tatoeba sentences: 3–8 words, plain letters only (no digits or quotes), duplicates removed, and every word must either have a sign or be a small function word.
3. Parses the remaining sentences with spaCy (lemmas, part-of-speech tags, dependency labels) and turns each into a gloss with the rules below.
4. Keeps sentences with 2–6 signs and removes glosses shared by several English sentences.
5. Picks an audit sample of 400 sentences, balanced by number of signs, and makes a click-to-label page. 40 of the items appear a second time (hidden, at least 100 items later) to measure self-consistency.
6. After labelling: measures self-consistency (percent same answer + Cohen's kappa, first vs repeat), and keeps only items marked OK (repeated items must be OK both times). That is the final test set.
7. Saves the rest of the pool (audited items removed) for Step 5.

## Gloss rules (in `text_utils.gloss_sentence`)
| Rule | Example |
|---|---|
| Use the lemma (base form) | "went" → GO, "dogs" → DOG |
| Keep a word if it has a sign (including synonyms: mother → MOM, fridge → REFRIGERATOR) | |
| Merge phrases first: have to, ice cream, french fries, thank you | "He has to go home" → HE-SHE-IT HAVE-TO GO HOME |
| Drop every form of "be", and do/have when they are helping verbs | "The dog is hungry" → DOG HUNGRY |
| Drop articles, other prepositions, conjunctions, "to" | "Thank you for the gift" → THANK-YOU FOR GIFT |
| Drop dummy subjects ("it" in weather sentences, "there is") | "It is raining now" → RAIN NOW |
| Keep "not / n't" as NOT | "Mom didn't see the cat" → MOM NOT SEE CAT |
| (v2) Reject the sentence if a meaning-carrying small word has no sign: without, except, unless, until, than, against, or, nor, how, when, what, which, whose, whom, whether, although, though, never, nothing, nobody, none, neither; (v3) modal verbs without a sign: should, must, could, would, might, may, shall, ought | "How many apples?" → rejected (v1 gave MANY APPLE); "If it rains, stay home" → IF RAIN STAY HOME (IF has a sign) |
| Reject a sentence if a content word has no sign, or it has a name | "I want to drink water" → rejected (no WANT sign) |
| Pronouns without a sign (I, you, they): **strict** = reject the sentence; **lenient** = drop the pronoun | "Can you see the moon?" → strict: rejected; lenient: CAN SEE MOON |
| Word order: English order (no shuffling; shuffling is a Step 5 experiment) | |

**Strict vs lenient** is chosen by numbers (`pronoun_mode: auto`): strict if its pool has at least 1,500 sentences, otherwise lenient. Strict gives cleaner references; lenient gives more data but the reference may need a pronoun the gloss does not show.

## Decisions
| Decision | Why |
|---|---|
| Glosses use only the 250 sign labels | In the real pipeline the translator only ever receives recognizer outputs, which are these 250 labels. |
| References normalized like ASLG-PC12 (lowercase, spaces around punctuation) with `normalize_text` | So BLEU measures translation quality, not formatting differences. The original sentence is kept too. |
| Audit sample of 400 → keep only items marked OK | Hand-checked test set; expected roughly 300 items. |
| Remove **all** audited items (also rejected ones) from the pool for Step 5 | No test sentence or test gloss can leak into training. |
| One labeller (Saika) + 40 hidden repeat items | Saika decided she does all labelling herself (2026-11-19). With one person there is no inter-annotator agreement, so self-consistency on repeats is the reliability number instead. Report limitation: one labeller, not Deaf signers. |

## Results

### v1 Part A run (Colab, 2026-11-19) — kept for the record, outputs retired
| Measure | Value |
|---|---|
| Sign labels / English forms | 250 / 275 (all aliases found) |
| Tatoeba sentences | 2,041,097 |
| After length (3–8 words), character and duplicate filter | 1,429,064 |
| Distinct words checked / allowed | 51,044 / 1,175 |
| After pre-filter | 29,851 |
| Lenient candidates | 28,858 |
| Pool strict / lenient (2–6 signs, unique gloss) | 3,825 / 9,191 → strict used |
| Signs per sentence (strict pool) | 2: 553, 3: 1,463, 4: 1,173, 5: 467, 6: 169 |
| Distinct signs used | 241 of 250 |
| Strict reject reasons | pronoun without sign 20,240; word without sign 408; proper noun 17; empty 1 |

### v2 Part A run (Colab, 2026-11-19) — outputs retired
| Measure | Value |
|---|---|
| After pre-filter | 29,851 (same as v1) |
| Lenient candidates | 25,598 |
| Pool strict / lenient | 3,610 / 8,432 → strict used |
| Signs per sentence (strict pool) | 2: 499, 3: 1,392, 4: 1,117, 5: 446, 6: 156 |
| Distinct signs used | 241 of 250 |
| Strict reject reasons | pronoun without sign 18,105; meaning word without sign 2,596; word without sign 398; proper noun 16; empty 1 |

### v3 — final (Colab, 2026-11-19)
Source: `results/step03/summary_v3.json`

| Measure | Value |
|---|---|
| Sign labels / English forms | 250 / 274 |
| After pre-filter | 29,635 |
| Pool strict / lenient | 3,474 / 7,796 → strict used |
| Strict reject reasons | pronoun without sign 17,311; meaning word without sign 3,973; word without sign 390; proper noun 11 |
| Distinct signs used in pool | 241 of 250 |
| Audit sample | 400 sentences (+ 40 hidden repeats) |
| Labels | OK 276 (69.0%), gloss wrong 96 (24.0%), bad sentence 28 (7.0%) |
| Self-consistency on 40 repeats | 85.0% same answer; Cohen's kappa (OK vs not) = 0.687 |
| **Final test set** | **270 pairs** (OK, and OK both times when repeated) |
| Signs per sentence in test set | 2: 62, 3: 61, 4: 60, 5: 45, 6: 42 |
| Pool left for Step 5 (all audited items removed) | 3,074 |
| Smoke tests | 8 / 8 passed |

**What the numbers mean**
- **The rule-based glosser is wrong about a quarter of the time.** 24.0% of audited glosses were marked wrong (95% CI 19.8–28.2%), and 31.0% were not OK in total (95% CI 26.5–35.5%). Main causes seen while labelling: empty "it", possessive her/his → HE-SHE-IT, words with a different meaning from the sign (can, up, like, going to, puzzled), idioms, and missing meaning words (off, by). This is a result for the report, and it matters for Step 5: the 3,074 unchecked pool pairs used as synthetic training data will contain roughly the same share of wrong glosses (an estimate from the sample, not measured on the pool).
- **Self-consistency kappa 0.687** = "substantial" agreement on the common Landis & Koch scale (0.61–0.80): reliable, not perfect. About 15% of repeated decisions changed, so the test set has some label noise. Example that slipped through: "He made that up." → HE-SHE-IT MAKE THAT UP ("made up" = invented; UP is the direction sign).
- The test set is well balanced across 2–6 signs (42–62 per length), so results can be broken down by sentence length.

**Report limitation:** one non-signer labeller; self-consistency kappa 0.687; glosses follow English word order, not real ASL grammar.

## Problems met and changes made
| # | Problem | Change | Why |
|---|---|---|---|
| 1 | Found while testing before delivery: "It is raining" became HE-SHE-IT RAIN | Dummy subjects (dependency label `expl`, or "it" with rain/snow) are dropped | ASL does not sign a dummy "it" or "there" |
| 2 | Found while testing: "There is a dog" was rejected because spaCy tags this "is" as a main verb | Every form of "be" is dropped, not only helping verbs | ASL has no sign for "be" |
| 3 | Found while testing: Undo on the labelling page only cleared the current item | Undo now goes back to the last answered item | Easier to fix a wrong click |
| 4 | Plan changed: no teammates label; Saika labels alone | Default labellers = ["saika"]; added 40 hidden repeat items and a self-consistency measure; teammate handover removed | Keeps a measured reliability number without a second person |
| 5 | Found while testing: the page showed item IDs, so repeats ("R-…") were visible, and some repeats came only 4 items later | IDs hidden on the page; repeats placed at least 100 items after the original (120+ with 400 items) | A visible or nearby repeat would not test consistency |
| 6 | Checked against the supervisor's Training Guide: no metadata block, no atomic writes, no results ledger | Added `run_meta()` (versions, config, seed, SHA256 of inputs and outputs) to the summary; all JSON written atomically (`.tmp` → rename); `results/LEDGER.md` started | Training Guide §3, §5, §7, §14: every number must be traceable to its file and inputs |
| 7 | First real run (v1): "She went without saying why" → HE-SHE-IT GO SAY WHY (meaning flipped); "How many apples?" → MANY APPLE (question lost) | New rule: meaning-carrying small words without a sign reject the sentence. `text_utils` v1 → v2; notebook and every output file renamed to v2 | A wrong gloss in the test set would punish correct translations. Found before labelling, so no labelling work was lost |
| 8 | v2 run: "We shouldn't have stayed up all night" → WE NOT STAY UP ALL NIGHT ("should" dropped, meaning changed); "Were there any glasses on the table?" → ANY GLASS-WINDOW … (wrong sense: the sign means window glass) | Modal verbs without a sign added to the reject list; "glass" removed from GLASS-WINDOW's forms (only "window" now). `text_utils` v2 → v3; notebook and outputs renamed v3 | Same reason as problem 7. Word-sense errors that rules can't catch (e.g. "puzzled" → PUZZLE, the toy) are left to the hand check (label G) |

## Versions
| Package | Version (Colab, v3 run) |
|---|---|
| Python | 3.13.18 |
| spaCy | 3.8.18 |
| en_core_web_sm | 3.8.0 |
| pandas | 2.2.3 |
| text_utils | v3 |

