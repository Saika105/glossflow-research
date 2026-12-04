# GlossFlow: From Signs to Sentences
### Robust, everyday gloss-to-English translation for an American Sign Language (ASL) recognition pipeline

CSE4465 Natural Language Processing, Section 2, Fall 2026, University of Liberal Arts Bangladesh (ULAB)
Course teacher: Raihan Kibria
Team: Saika Mehnaz Khan, Jeem, Mayesha *(add full names and IDs)*

**Live app:** https://glossflow.vercel.app/ · **Code:** GitHub `glossflow` (public) · **Notebooks and results:** GitHub `glossflow-research` (see section 14)

---

> **How to read this file (for the team).**
> This is the full project written as a report, in the order of the teacher's presentation template.
> Every number comes from our own measured result files; the file it comes from is named next to it.
> Boxes marked **🎞 Slide** say what to put on the slide for that section, and which figure to use.
> Section 13 lists every figure and table in one place, with its file path and where to use it.
> The figures from the notebooks are shown inside the report (Figures 1–6, Appendix A); they load from `results/figures/`.

---

## Summary
We built a system that turns American Sign Language signs, made one at a time in front of a camera, into an
English sentence that is shown and spoken. Our contribution is on the **NLP side**: turning sign labels
("glosses") into correct everyday English, and staying correct when the sign recogniser makes mistakes.

| What we did | Measured result |
|---|---|
| Measured the gap between the standard formal dataset and everyday language | BART-base: BLEU-4 89.0 on formal ASLG-PC12, but only **17.4** on everyday sentences |
| Closed the gap with a small amount of everyday training data (2,774 pairs) | Everyday BLEU-4 **17.4 → 68.8**, no loss on ASLG-PC12 (89.0 → 89.1) |
| Found and fixed a hidden weakness: sign order | Models collapse when signs are not in English order (68.8 → 6.4); training with shuffled order keeps **53.4** |
| Trained a sign recogniser on 250 signs | **64.3%** top-1, **83.3%** top-5 on 3 signers never seen in training |
| Fixed recogniser mistakes with an n-gram language model (our main NLP fix for the base paper's open problem) | Sign errors **35.7% → 24.9%**; sentence quality **+9 BLEU-4, +8 chrF**, every run significant (p < 0.001) |
| Built a public web app that runs completely in the browser | https://glossflow.vercel.app/ ; first practice run: 17/18 signs right, 18/18 after the language model |

> **🎞 Slide (title / summary):** project name, one-line goal, the live link, and team names. Optionally a
> screenshot of the app.

---

## 1. Introduction
Deaf people who use sign language often cannot communicate easily with hearing people who do not know it.
Our system works as a chain of three steps:

1. **Camera and tracking:** MediaPipe Holistic finds the hands, body and lips in each video frame.
2. **Sign recogniser:** a neural network decides which of 250 signs was made. The result is written as a
   **gloss**, an upper-case label for the sign, e.g. `DOG`, `DRINK`, `WATER`.
3. **NLP:** a language model picks the most likely sequence of signs, and a fine-tuned BART model turns the
   glosses into a correct English sentence, which is then read aloud.

**What is a gloss?** A written label for each sign, in the order it is signed. Sign languages have their own
grammar: they often drop small words (*the, is, to*) and use base forms (*drink*, not *drinks*). So a gloss
sequence is not yet a correct English sentence.

| Glosses (what is signed) | English sentence (what we produce) |
|---|---|
| `DOG DRINK WATER` | The dog is drinking water. |
| `THANK-YOU FOR PIZZA` | Thanks for the pizza. |

*(Every sign in these examples is one of the 250 signs our recogniser knows.)*

Turning glosses into English is a **machine translation** problem, a sequence-to-sequence natural language
generation task, so it belongs in an NLP course. Steps 1–2 are computer vision and only give us the input.

> **🎞 Slide:** the three-step chain as a picture (Figure A, the system diagram, section 13), plus the gloss
> example table.

---

## 2. Why is this important?
- More than **70 million deaf people** live worldwide, and **more than 80%** of them live in developing
  countries like Bangladesh. There are more than **300 sign languages**. *(United Nations)*
- The WHO estimates about **430 million people** have some degree of hearing loss. *(WHO, cited by the World
  Federation of the Deaf)*
- Human interpreters are few and expensive, and not present in shops, clinics or offices.
- **95% of deaf children are born to hearing parents** *(Moores 2000, cited in the PopSign paper)*: many
  families struggle to communicate at home.
- A cheap tool that runs on a normal laptop can help in short everyday situations where no interpreter is there.

> **🎞 Slide:** 3–4 of these numbers, big. No figure needed.

---

## 3. Status of current techniques
- **Two designs exist.** *End-to-end:* video straight to a sentence. *Cascaded:* video → glosses → sentence.
  In a well-known study the cascaded design scored much higher (18.13 vs 9.58 BLEU; Camgoz et al., CVPR 2018,
  as reported by Zhang & Duh 2021). We use the cascaded design.
- **Full video → sentence is still very hard:** even with 984 hours of training video, the best How2Sign score
  was 12.39 BLEU (YouTube-ASL, NeurIPS 2023).
- **Gloss → sentence with pretrained models:** our base paper (Chen & Wang 2026, IEEE Access) showed that a
  pretrained model (mBART) improves gloss-to-text by +9.47 BLEU on ASLG-PC12 over a Transformer trained from
  scratch.

**Open problems we targeted (the gap):**
1. **Robustness to recognition mistakes.** The base paper found its pretrained model lost more quality than a
   simple model when the glosses came from a real recogniser (−1.01 vs −0.36 BLEU), and wrote that *"future
   work should focus on robustness-oriented fine-tuning strategies"*.
2. **Domain mismatch.** ASLG-PC12, the standard benchmark, was made by rules from formal European Parliament
   text, not from everyday conversation.

> **🎞 Slide:** the two designs (one line each) and the two open problems. Optional figure:
> `step04_fig1_domain_gap_v2.png` as proof that problem 2 is real (we measured it, section 8.1).

---

## 4. Experimented technique overview
| Technique | What it does | Where we used it |
|---|---|---|
| Transformer trained from scratch | Standard translation model, random start | Baseline (Step 4) |
| **BART-base fine-tuning** | Pretrained encoder-decoder: its encoder reads the glosses (like BERT), its decoder writes English | Main translator (Steps 4, 5, 7, app) |
| Small LLM, few-shot (Qwen2.5-1.5B-Instruct, 8 examples) | No training; the LLM is shown examples in the prompt | Baseline (Steps 4, 5) |
| Rule-based data augmentation (spaCy lemmas, POS tags, dependency parsing) | Turns everyday English sentences into glosses to make extra training data | Everyday data (Steps 3, 5) |
| Sign-order shuffling | Trains on glosses in random order, so the model doesn't rely on English word order | Step 5 |
| Noise training | Trains BART on glosses containing real recogniser mistakes | Step 7 (tested; did not help reliably) |
| **Kneser-Ney n-gram language model + Viterbi decoding** | Picks the most likely sign sequence from the recogniser's top-10 candidates | Main robustness fix (Step 7, app) |
| 1D-CNN + Transformer on MediaPipe keypoints | Recognises one sign from hand/body/lip points | Sign recogniser (Step 6) |

**Why BART and not BERT?** BERT-type models are encoder-only: they understand text but cannot write new
sentences. Translation must generate a sentence, so it needs an encoder-decoder. BART is a BERT-like encoder
plus a decoder, and small enough (base size) to train on a free GPU and even run in a web browser.

> **🎞 Slide:** this table, shortened to 4–5 rows (BART, Qwen baseline, rule augmentation + shuffling,
> n-gram LM, recogniser).

---

## 5. Dataset description
| Dataset | What it is | Size | Used for | Licence |
|---|---|---|---|---|
| **ASLG-PC12** (Othman & Jemni 2012) | Parallel corpus: ASL gloss ↔ English, made by rules from European Parliament text | 87,710 pairs → 81,092 after removing 6,618 exact duplicates; split by gloss into 76,085 train / 2,006 dev / 3,001 test | Training and testing the translator | CC BY-NC 4.0 |
| **Google ASL Signs / PopSign ASL v1.0** (Kaggle *Isolated Sign Language Recognition*) | 250 everyday signs, recorded on phone selfie cameras by Deaf signers; MediaPipe keypoints already extracted | 94,477 clips, 21 signers | Training the sign recogniser | CC BY 4.0 |
| **Tatoeba** | Open collection of simple English sentences written by volunteers | 2,041,097 sentences | Source of everyday sentences | CC BY 2.0 FR |
| **Everyday test set (we built it)** | Tatoeba sentences that use only the 250 sign words, glossed by our rules, **checked by hand by Saika** | 400 checked → **270 correct pairs** (2–6 signs each) | Testing everyday translation | — |
| **Everyday training pool (we built it)** | The remaining rule-glossed sentences, not hand-checked | 2,774 train + 300 dev pairs | Extra training data (Step 5) | — |

**How the everyday test set was made (Step 3):** 29,635 Tatoeba sentences passed a first filter; strict rules
(reject sentences with words that have no sign) kept 3,474. A 400-sentence sample was labelled by Saika on a
click-to-label page: **69.0% correct, 24.0% gloss wrong, 7.0% bad sentence.** 40 hidden repeated items measured
her consistency: 85% same answer, Cohen's kappa 0.687 ("substantial"). Only items marked correct (both times
when repeated) became the 270-pair test set. All 400 checked items were removed from the training pool, so no
test sentence can leak into training.

**Fair splits:**
- ASLG-PC12 was split **by gloss**, so the same gloss never appears in two splits (the corpus repeats
  sentences). Because of this, our ASLG scores are not directly comparable to published papers.
- The recogniser was split **by signer**: 16 signers for training, 2 for validation, 3 only for testing.

> **🎞 Slide:** the dataset table (shortened), with one example pair from each:
> ASLG `WRITE STATEMENT AND DESC-ORAL QUESTION TABLE SEE MINUTE` → "written statements and oral questions
> tabling see minutes" vs everyday `THANK-YOU FOR PIZZA` → "thanks for the pizza". The contrast shows the
> domain gap.

---

## 6. Method

We built the project in eight steps, and each step was shaped by what the previous one showed us. This section
tells that story in order: what we planned, what went wrong, and why we changed course. Every step also has its
own detailed log in `steps/`, with every decision, problem and version.

### 6.1 Preparing the data without fooling ourselves (Step 2)
We started by downloading ASLG-PC12, the standard gloss–English corpus (87,710 pairs), and the full Tatoeba
collection of everyday English sentences (2,041,097 sentences). The first thing we noticed was that ASLG-PC12
repeats itself: 6,618 pairs (7.5%) were exact duplicates. If we had split the data randomly, the same sentence
would have ended up in both training and test, and our model would have looked better than it really was. So we
removed the duplicates and split the corpus **by gloss**, so that a gloss never appears in two splits. That left
76,085 pairs for training, 2,006 for development and 3,001 for testing. The price is that our ASLG-PC12 scores
are not directly comparable to published papers, which use other splits; we only compare our own models with
each other.

Looking at the test sentences also confirmed our worry from the proposal. ASLG-PC12 is European Parliament
language ("commission", "treaty"), with sentences of about 14 words, while Tatoeba sentences are everyday talk of
about 8 words. A model trained only on the first would have to translate the second.

### 6.2 Building an everyday test set (Step 3)
No existing dataset tested everyday gloss-to-English translation with the 250 signs our recogniser would know,
so we built one. The idea was simple: take everyday Tatoeba sentences whose words all have a sign, and turn each
one into a gloss with grammar rules. We used spaCy to find each word's base form, part of speech and role in the
sentence, then dropped the small words ASL does not sign (*the, is, to*) and kept the base forms (*drinks* →
DRINK).

The rules took four versions to get right, because each version turned out to change the meaning of some
sentences, and a wrong gloss in a test set would punish correct translations. The first draft turned "It is
raining" into HE-SHE-IT RAIN, treating the empty "it" as a person; we taught it to drop empty subjects. The
first full run then dropped small words that carry meaning: "She went **without** saying why" became HE-SHE-IT GO
SAY WHY, which says the opposite. Version 2 therefore rejected any sentence whose meaning depended on a word
with no sign. Version 2 still dropped modal verbs ("We **shouldn't** have stayed up" became WE NOT STAY UP) and
confused word senses ("glasses on the table" became the GLASS-WINDOW sign), so version 3 rejected modal verbs too
and fixed the word list. We caught each of these problems by reading sample outputs after every run, before any
labelling, so no hand-checking work was wasted.

Version 3 produced 3,474 candidate pairs. Rules can never catch everything, so Saika hand-checked a sample of
400 on a click-to-label web page made by the notebook. To measure how reliable one person's labels are, 40 items
were secretly shown a second time, at least 100 items later. The result was itself a finding: **24% of the rule
glosses were wrong**, mostly because of word senses no rule can see ("puzzled" → PUZZLE, the toy). Saika gave the
same answer on 85% of the repeated items (Cohen's kappa 0.687, "substantial" agreement). The 270 pairs marked
correct (both times, when repeated) became our everyday test set. All 400 checked sentences were removed from the
remaining pool, so no test sentence could leak into training; the remaining 2,774 pairs (plus 300 held out for
development) became our everyday training pool, knowing that about a quarter of them would be wrong.

### 6.3 Measuring the problem first (Step 4)
Before fixing anything, we measured how existing methods do. We trained three systems: a small Transformer from
scratch (the base paper's simple baseline), BART-base fine-tuned on ASLG-PC12 (the base paper's best model
family), and a 1.5-billion-parameter LLM, Qwen2.5-1.5B-Instruct, which was not trained at all but shown 8
examples in its prompt. Each trained system was run with three random seeds, and the checkpoint was always
chosen on the ASLG development set, never on a test set.

The first attempt, on Google Colab, would have taken about 30 hours: one BART training step took 1.26 seconds.
The cause was hidden: the software reported that the T4 graphics card supports a fast 16-bit number format
(bf16), but the T4 only imitates it, very slowly. We switched to the other 16-bit format (fp16), decided from the
card's real hardware generation instead of trusting the report, and moved to Kaggle when Colab's free GPU time ran
out. The same step then took 0.121 seconds, ten times faster, and all seven runs finished in about 5.5 hours. We
also found and removed an invisible character at the start of the data file.

The results (section 8.1) showed the domain gap clearly: BART scored 89.0 BLEU-4 on formal ASLG-PC12 but only
17.4 on our everyday sentences, and the untrained LLM did better on everyday sentences (28.2) than both trained
models.

### 6.4 Closing the gap, and finding a hidden weakness (Step 5)
Our first fix was data. We added the everyday training pool to ASLG-PC12, copied five times so that it made up
about 15% of the training data, and kept everything else (model, settings, epochs, checkpoint rule) exactly as in
Step 4, so that any change could only come from the data. The original plan was also to let an LLM write extra
glosses, but that needed a paid API or a much larger model than we could run, so we dropped it.

Instead we asked a question the base paper does not: what happens if the signs are **not in English word order**?
Our rule glosses follow English order, but real signers often don't, and a recogniser can output signs in any
order. We made a second test set, the same 270 sentences with their signs shuffled, and trained a second model in
which four of the five copies of every everyday sentence had shuffled signs.

The everyday data closed the gap almost completely: everyday BLEU-4 rose from 17.4 to 68.8, with no loss on
ASLG-PC12. But the shuffled test exposed a weakness nobody had measured: every model trained on English-order
glosses collapsed when the order changed (68.8 → 6.4), and so did the LLM. The models had learned to read glosses
as "English with missing words", not as signs. The shuffle-trained model kept 53.4 on shuffled signs, at the
cost of about 12 points on English-order input. Because real signing and recogniser output will not always follow
English order, we chose the shuffle-trained model for everything that followed.

### 6.5 Teaching the computer to read signs (Step 6)
To translate real signing, we needed a sign recogniser. We used the Google ASL Signs data from Kaggle: 94,477
clips of 250 signs, recorded on phones by 21 Deaf signers, with hand, body and face points already found by
MediaPipe. From the 543 points per frame we kept the 95 that matter for signing (both hands, 13 upper-body points
and 40 lip points) and only their x and y positions, because the depth value is noisy and a webcam gives 2-D
images anyway.

We split the data **by person**: 16 signers for training, 2 for choosing the best model, and 3 kept only for the
final test. A random split would have put the same person in training and test, and accuracy on new people,
which is what matters for real users, would have been overstated. The model, about 2.5 million parameters,
combines temporal convolutions with self-attention, the family that worked best in the Kaggle competition. We put
all data normalisation inside the model itself, so that the app could never prepare the data differently from
training, and trained with random changes in speed, mirroring, rotation and scale, because people sign at
different speeds, with either hand, and at different angles to the camera.

The recogniser reached 64.3% top-1 and 83.3% top-5 accuracy on the three unseen signers. Most of its mistakes
were between near-identical signs (CAT and KITTY, WAKE and AWAKE). That gave us the idea for the next step: the
right sign was usually among the top candidates, and the sentence context could tell which one was meant.

### 6.6 Making the translation robust to recognition mistakes (Step 7)
This step addresses the open problem named by our base paper. First we needed realistic mistakes. For every sign
of every test sentence, we picked a real video clip of that sign from one of the three unseen test signers and
used the recogniser's real output for it: its 10 best guesses with their probabilities. Each test sentence was
done three times with different random clips. Fed straight into BART, these mistakes cut the score from 57.2 to
20.8 BLEU-4: recognition errors were now the bottleneck.

We tried two fixes. The first was an NLP classic: a **Kneser-Ney n-gram language model** of sign sequences,
written from scratch and trained on the everyday sign sequences. For each sentence, a Viterbi search picks the
sequence of candidate signs with the best combined score: how sure the recogniser is about each sign, plus how
likely the language model finds the sequence. Our first version was a brute-force search over all combinations,
which was far too slow, so we replaced it with exact Viterbi decoding. The number of candidates (k), the weight of
the language model (λ) and the model order were all chosen on the development set (Figure 6): a 2-gram model with
k = 10 and λ = 1.0.

The second fix was the direction the base paper suggests: train BART on glosses that contain real recogniser
mistakes, so that it learns to cope with them. In our first version, all everyday training copies were noisy.
That model got better on noisy input but clearly worse on correct input (−5 BLEU-4, −7 chrF), which is not
acceptable.

Before a second version we checked our choices against the literature, using a research assistant and then
verifying each source ourselves. Two things changed. The Kneser-Ney discount we had used, 0.75, is only a common
default; Ney, Essen and Kneser (1994) estimate it from the data with D = n1/(n1 + 2·n2), so we estimated it from
our own counts and compared both on the development set. And Martucci et al. (2021) train on a clean and a noisy
copy of each sentence together, so our second noise model used clean and noisy copies 1:1. We fixed the rule for
choosing the final system before running: the best development chrF on language-model-corrected input.

The language model was the clear winner: it cut sign errors from 35.7% to 24.9% and raised translation quality by
about 9 BLEU-4 and 8 chrF, in every seed, with p < 0.001, without retraining anything. Noise training, even done
the literature's way, added nothing reliable once the language model was used. While analysing the results we
also found that our development set had been biased in favour of the noise models (their noisy training data and
the development data came from the same two validation signers); this did not change the choice, but we
documented it. The final system is the Step 5 BART with the recogniser's top 10 candidates and the 2-gram
language model.

![Figure 6. Dev sign error rate for each number of candidates k and LM weight λ (Step 7)](results/figures/step07_fig1_lm_tuning_v2.png)
*Figure 6. Dev sign error rate for each number of candidates k and LM weight λ (Step 7)* — `results/figures/step07_fig1_lm_tuning_v2.png`

### 6.7 Putting it in everyone's browser (Step 8)
The proposal promised a demo, and we wanted anyone to be able to use it. The obvious plan, a server running BART,
did not work out: free Hugging Face Spaces with computing power now need a paid plan, and Render's free tier has
too little memory for BART. So we decided to run **everything inside the user's web browser**. That has a second
benefit: no camera video ever leaves the user's device.

We first prepared the app's models. The recogniser was retrained on all 21 signers, since the test was finished.
The language model was exported as a table of probabilities; our first export rounded the numbers, which flipped a
few near-tied decisions, so we stored them at full precision and checked that the table reproduces Step 7's
decisions exactly. BART had to be converted to ONNX, a format browsers can run. Here we found that the browser
library always decodes greedily, one best word at a time, instead of the beam search we had used, so we measured
the difference: −0.42 BLEU-4, not significant. We also shrank BART to 8-bit numbers (218 MB instead of 867 MB);
the first attempt silently left the decoder unshrunk, which we fixed, and the 8-bit model then gave the same
quality as the full model.

Then we built the web page: MediaPipe tracks the person, the recogniser and the language model run in JavaScript,
BART writes the sentence, and the browser reads it aloud. Before anyone used it, we checked that the JavaScript
gives exactly the same results as our Python code (10 of 10 test clips, 1,200 of 1,200 language-model decisions),
and the app now checks itself after loading by translating five sentences whose outputs we know.

The first real test on Saika's laptop worked end to end, but her test log showed a design flaw: in manual mode, a
"sign" included everything since the previous key press, so the time spent getting ready and reaching for the
keyboard became part of the sign, once even an extra sign. Version 2 records only between two presses of the
Space bar. With it, the recogniser got 17 of 18 practice signs right, and the language model corrected the last
one live (PLEASE WET → PLEASE WAIT). The app was then published at https://glossflow.vercel.app/. Automatic sign
cutting, without any key, is built in but not yet the default: its timing values will be measured from the
testers' recordings.

### 6.8 Method at a glance (the same steps as points)

The project was done in 8 steps; each step has its own log file (`steps/StepXX_*.md`) with every decision,
problem and version.

| Step | What | Output |
|---|---|---|
| 1 | Topic, plan, literature | Plan v1–v4 |
| 2 | Download and clean ASLG-PC12 and Tatoeba; leakage-free split | Clean data |
| 3 | Build the everyday test set (rules + hand check) | 270 test pairs, 2,774 training-pool pairs |
| 4 | Baselines: Transformer (scratch), BART-base, Qwen 8-shot | Measured domain gap |
| 5 | Everyday training data, with and without shuffled sign order | Gap closed; order robustness |
| 6 | Sign recogniser on MediaPipe keypoints | 64.3% top-1 on unseen signers |
| 7 | Robustness to recogniser mistakes: n-gram LM vs noise training | LM chosen (+9 BLEU-4) |
| 8 | Browser app: export, 8-bit BART, web app, deployment | https://glossflow.vercel.app/ |

#### Translator (Steps 4–5)
- **BART-base** (`facebook/bart-base`) fine-tuned for up to 6 epochs; the checkpoint with the best ASLG dev
  BLEU is kept. Same settings for every system, so only the training data differs.
- **Everyday data:** the 2,774 pool pairs, copied 5 times (about 15% of the training data), added to ASLG-PC12.
- **Shuffle variant:** same sentences, but 4 of the 5 copies have the signs in random order.
- Every trained system was run with **3 random seeds**; results are mean ± standard deviation.

#### Sign recogniser (Step 6)
- Input: 95 of MediaPipe's 543 points per frame (left hand 21, right hand 21, 13 upper-body, 40 lip points),
  x and y only, up to 64 frames.
- Model: about 2.5 million parameters: 6 depthwise temporal convolution blocks + 2 self-attention blocks.
  All normalisation happens inside the model, so the app cannot prepare data differently from training.
- Augmentation: speed, left-right flip, rotation, scale, shear.

#### Language model and decoding (Step 7, our main NLP fix)
- The recogniser gives its **10 most likely signs** for every position, with probabilities.
- A **2-gram Kneser-Ney language model**, written from scratch and trained on the everyday sign sequences,
  scores each possible sign sequence. The discount was estimated from our own counts with Ney's formula
  D = n1/(n1+2·n2), not taken as the usual default 0.75.
- **Viterbi search** finds the sequence with the best total score:
  score = Σ recogniser log-probability + λ × language-model log-probability.
- Order (2-gram), number of candidates (k = 10) and λ = 1.0 were all chosen on the **dev** set; the test set
  was used once at the end.

**How the recogniser mistakes were made realistic:** for every sign of a test sentence, a **real clip** of that
sign from one of the 3 unseen test signers was picked, and the recogniser's real output was used. Each test
sentence was done with 3 random draws (270 × 3 = 810 sentences).

#### Web app (Step 8)
Everything runs **inside the user's browser**: no server, no account, no data uploaded.
- MediaPipe Holistic (Tasks Vision) → the same 95 points as in training.
- Recogniser: ONNX file in ONNX Runtime Web.
- Language model: the 2-gram table + Viterbi in JavaScript.
- BART: exported to ONNX and quantised to **8-bit** (218 MB instead of 867 MB), run with Transformers.js.
- Speech: the browser's text-to-speech.
- Checked before release: the JavaScript gives **identical** results to the Python code (10/10 clips, 1,200/1,200
  language-model decodings), and a built-in self-check translates 5 sentences and compares them with the
  measured model's outputs (5/5 identical).

> **🎞 Slide (Method, 2–3 slides):** tell the story in three parts, each with one picture:
> (1) data and the everyday test set (the 24% finding), (2) the translator journey (gap → everyday data →
> shuffled order), (3) the recogniser + language model fix (Figure A and Figure 6). One more slide for the app if
> time allows (Figure B).

---

## 7. Evaluation metrics
| Metric | What it measures | Used for |
|---|---|---|
| **BLEU-1 to BLEU-4** | Overlap of words and word groups (1–4 words) with the correct sentence | Translation |
| **chrF** | Overlap of characters; gives partial credit for *drink* vs *drinks* | Translation |
| **ROUGE-L** | Longest shared word sequence | Translation |
| **METEOR** | Matching that also accepts word stems and synonyms | Translation |
| **Top-1 / top-5 accuracy** | % of clips where the right sign is the first guess / in the first 5 | Recogniser |
| **Macro precision, recall, F1** | Same, but every sign counts equally | Recogniser |
| **Sign error rate** | % of signs in a sentence that are wrong (like word error rate) | Recogniser + LM |
| **Perplexity** | How surprised the language model is by new sign sequences (lower = better) | Language model |

**Fair testing rules we followed:**
- Test sets were **never** used to choose models or settings (dev sets only).
- 3 random seeds per trained system; mean ± standard deviation.
- **Paired bootstrap tests** (1,000 resamples) to check that improvements are real, not luck.
- The recogniser is tested only on signers it never saw.

> **🎞 Slide:** the metric table with the worked example: correct "I want to drink water." vs output "I want
> drink water.": BLEU-1 high (all words present), BLEU-4 lower ("want to drink" missing), chrF in between.

---

## 8. Results

### 8.1 The domain gap is real (Step 4)
**Table 1: BLEU-4 / chrF, mean ± std over 3 seeds (LLM: 1 run)** — `results/tables/step04_table1_baselines_v2.md`

| System | ASLG-PC12 BLEU-4 | Everyday BLEU-4 | Everyday chrF |
|---|---|---|---|
| Transformer (scratch) | 80.16 ± 1.38 | 12.57 ± 0.28 | 45.67 ± 0.81 |
| BART-base (fine-tuned) | **89.00 ± 0.27** | 17.39 ± 0.68 | 50.46 ± 0.45 |
| Qwen2.5-1.5B (8-shot) | 58.27 | **28.19** | **54.64** |

- Models trained on formal ASLG-PC12 lose about **70 BLEU-4 points** on everyday sentences.
- Pretraining helps: BART beats the scratch Transformer by +8.8 BLEU-4 on ASLG, the same direction as the base
  paper (+9.47 with mBART).
- The few-shot LLM is best on everyday sentences but worst on ASLG: it knows everyday English, not ASLG's style.
- Short glosses are hardest: all systems score ≤ 4 BLEU-4 on 2-sign items (`step04_fig2_by_length_v2.png`).

> **Figure:** `step04_fig1_domain_gap_v2.png` (the drop from ASLG to everyday per system).
> Optional: `step04_fig2_by_length_v2.png`. Training curves `step04_fig3_training_curves_v2.png` go in the
> appendix (no overfitting).

![Figure 1. BLEU-4 on formal ASLG-PC12 vs everyday sentences, per system (Step 4)](results/figures/step04_fig1_domain_gap_v2.png)
*Figure 1. BLEU-4 on formal ASLG-PC12 vs everyday sentences, per system (Step 4)* — `results/figures/step04_fig1_domain_gap_v2.png`

![Figure 2. Everyday BLEU-4 by number of signs (Step 4)](results/figures/step04_fig2_by_length_v2.png)
*Figure 2. Everyday BLEU-4 by number of signs (Step 4)* — `results/figures/step04_fig2_by_length_v2.png`


### 8.2 Closing the gap with everyday data (Step 5)
**Table 2: BLEU-4, mean ± std over 3 seeds** — `results/tables/step05_table1_v1.md`

| System | ASLG BLEU-4 | Everyday BLEU-4 | Everyday chrF | Everyday, **shuffled signs** BLEU-4 |
|---|---|---|---|---|
| BART (ASLG only) | 89.00 ± 0.27 | 17.39 ± 0.68 | 50.46 ± 0.45 | 1.73 ± 0.31 |
| BART + everyday (rules) | 89.11 ± 0.12 | **68.84 ± 0.66** | **81.85 ± 0.49** | 6.43 ± 0.49 |
| BART + everyday (rules + shuffle) | **89.24 ± 0.14** | 57.17 ± 1.55 | 73.62 ± 0.61 | **53.37 ± 0.64** |
| Qwen2.5-1.5B (8-shot) | 58.27 | 28.19 | 54.64 | 6.33 |

- 2,774 everyday pairs raise everyday BLEU-4 from **17.4 to 68.8** (+51, every seed p < 0.001), with **no loss**
  on ASLG-PC12. Both new models beat the LLM.
- **Hidden weakness:** when signs are not in English order, every model trained on English-order glosses
  collapses (68.8 → 6.4). Training with shuffled order keeps **53.4**, at a cost of 11.7 BLEU-4 on English-order
  input.
- **The app uses the shuffle model**, because real signers and recogniser output do not always follow English
  word order.
- **Honest reading:** the 68.8 is an in-domain upper bound, not "68.8 on real ASL". The extra training data and
  the test sentences come from the same source (Tatoeba) and the same gloss rules.

> **Figure (key result):** `step05_fig1_everyday_v1.png` (everyday BLEU-4, normal vs shuffled sign order, per
> system). Appendix: `step05_fig2_dev_curves_v1.png`. Paired tests: `step05_table2_paired_v1.md`.

![Figure 3. Everyday BLEU-4 with signs in English order vs shuffled order, per system (Step 5)](results/figures/step05_fig1_everyday_v1.png)
*Figure 3. Everyday BLEU-4 with signs in English order vs shuffled order, per system (Step 5)* — `results/figures/step05_fig1_everyday_v1.png`


### 8.3 The sign recogniser (Step 6)
**Table 3: 3 unseen test signers, 13,088 clips** — `results/tables/step06_table1_accuracy_v1.md` + Step 6 log, Table 1b

| | Top-1 | Top-5 | Macro precision | Macro recall | Macro-F1 |
|---|---|---|---|---|---|
| Mean ± std (3 seeds) | **64.33 ± 1.18** | **83.33 ± 0.42** | 65.73 ± 0.72 | 63.99 ± 1.17 | 63.60 ± 1.23 |

- The right sign is the first guess about 2 times in 3, and in the top 5 about 5 times in 6.
- The signer matters a lot: 52–77% top-1 across the 3 test signers.
- **Many mistakes are near-identical signs** (`step06_table3_confusions_v1.md`): CAT → KITTY (57% of CAT clips),
  AWAKE ↔ WAKE, LISTEN → HEAR, SLEEPY → SLEEP. A language model can fix these from context, which is Step 7.
- The ONNX file used by the app gives the same answers as PyTorch (256/256 clips).

> **Figure:** `step06_fig2_per_sign_v1.png` (accuracy per sign; shows strong and weak signs).
> Appendix: `step06_fig1_training_v1.png` (training curves; overfitting to training signers after about epoch 15).

![Figure 4. Recogniser accuracy per sign on the 3 unseen test signers (Step 6)](results/figures/step06_fig2_per_sign_v1.png)
*Figure 4. Recogniser accuracy per sign on the 3 unseen test signers (Step 6)* — `results/figures/step06_fig2_per_sign_v1.png`


### 8.4 Robustness to recogniser mistakes: our main NLP contribution (Step 7)
**Table 4: signs** — `results/tables/step07_table1_signs_v2.md`

| Measure (test, unseen signers) | Recogniser alone | **+ n-gram LM** |
|---|---|---|
| Sign error rate | 35.65% | **24.9%** |
| Sentences with every sign right | 23.46% | **36.3%** |
| Signs fixed / broken by the LM | — | 370 / 40 |

**Table 5: sentences, BLEU-4 / chrF, mean ± std over 3 seeds** — `results/tables/step07_table2_translation_test_v2.md`

| BART model | Correct signs (upper bound) | Recogniser top-1 | **Top-10 + n-gram LM** |
|---|---|---|---|
| All clean (Step 5 shuffle model, **used in the app**) | 57.17 / 73.62 | 20.83 / 41.01 | 30.11 / **49.34** |
| Trained on noisy glosses (v1) | 52.21 / 66.70 | 24.00 / 40.84 | 30.97 / 47.53 |
| Trained on clean + noisy (v2) | 54.59 / 69.74 | 23.46 / 41.02 | **31.09** / 48.15 |

- **Recogniser mistakes are the bottleneck:** they drop BART from 57.2 to 20.8 BLEU-4.
- **The n-gram LM is the fix that holds:** +8.6 / +9.8 / +9.4 BLEU-4 and +7.9 / +8.6 / +8.5 chrF (seeds 0/1/2),
  all p < 0.001 (`step07_table3_paired_v2.md`), with no retraining.
- **Noise training** (the base paper's suggested direction) gave **no reliable gain** once the LM is used, and
  costs quality on correct input. That is a useful negative result.
- Perplexity: 251 without a model → 32.2 with the 2-gram LM (`step07_table1b_perplexity_v2.md`).

**Table 6: what the LM does, real examples** — `results/tables/step07_table4_examples_v2.md`

| Correct signs | Recogniser alone → BART | With LM → BART |
|---|---|---|
| CAT LOOK BIRD | KITTY LOOK BIRD → *look! a kitty!* | CAT LOOK BIRD → *look! a cat!* |
| THANK-YOU FOR PIZZA | THANK-YOU FOR WHERE → *thank you for where.* | THANK-YOU FOR PIZZA → *thanks for the pizza.* |
| WHO SAY HE-SHE-IT | WHO CHIN CARROT → *who has the carrot under the chin?* | WHO SAY HE-SHE-IT → *who said it?* |
| MY HORSE LIKE APPLE | HAPPY HORSE LIKE APPLE → *the apple is happy.* | MY HORSE LIKE APPLE → *my horse likes apples.* |
| OWL CUTE *(LM mistake)* | OWL CUTE → *the owl is cute.* | BOY CUTE → *this boy is cute.* |

> **Figures (key results):** `step07_fig2_translation_v2.png` (BLEU/chrF for correct signs vs recogniser vs
> recogniser + LM) and **Table 6**, the examples, which audiences understand best. Method/appendix:
> `step07_fig1_lm_tuning_v2.png`.

![Figure 5. BLEU-4 / chrF with correct signs, recogniser top-1, and top-10 + n-gram LM (Step 7)](results/figures/step07_fig2_translation_v2.png)
*Figure 5. BLEU-4 / chrF with correct signs, recogniser top-1, and top-10 + n-gram LM (Step 7)* — `results/figures/step07_fig2_translation_v2.png`


### 8.5 The model in the browser (Step 8.2)
`results/tables/step08_table1_bart_web_v1.md`, 1,890 test sentences:
- The browser library decodes greedily (one best word at a time) instead of 4-beam search: −0.42 BLEU-4 on LM
  input, not significant (p = 0.87).
- Browser full precision = PyTorch greedy, **100% identical**.
- **8-bit** model (218 MB, 63 ms per sentence) vs full precision: +0.24 BLEU-4 / −0.20 chrF, not significant.
  So the app uses the 8-bit model with no measurable quality loss.

> **Figure:** none needed; one sentence on the slide: "8-bit browser model = same quality, 4× smaller".

### 8.6 The live app (Step 8)
**Practice run, app v2, Saika, 2026-12-04** — `glossflow_testlog_v2_2026-12-04T14-18-46.json`

| Camera size | Recogniser right | After LM right | Sentence meaning right |
|---|---|---|---|
| 1280×720 | 9/9 | 9/9 | 3/4 |
| 640×480 | 8/9 (WAIT → WET) | **9/9** (LM fixed WET → WAIT) | 3/4 |

- The LM fixed a real mistake live: PLEASE **WET** → PLEASE **WAIT** ("please wait").
- Both wrong sentences: `hello mom` → "hello and mom." (signs right; BART adds "and").
- Tracking speed on Saika's laptop: about 9 frames per second.
- **Limit:** one hearing signer, 4 practised sentences twice; it shows the app works end to end, not a general
  accuracy.

**Jeem's test (Step 8.4)** — *to be added after her hand-back:* 6 sentences × 2 rounds, signs outside the list,
results computed in Step 8.5.

> **🎞 Slide (demo):** **put Jeem's video here** (`media/glossflow_demo_jeem_v1.mp4`), right after the results
> slides and before the conclusion. Then do the live demo on the projector (HELLO MOM, PLEASE WAIT, GIRL DRINK
> MILK worked best). If the live demo fails (light, internet), play the video instead.

---

## 9. Conclusion
- We built a complete **sign → gloss → English** system with a live public web app.
- **Domain gap:** standard formal training data does not transfer to everyday language (17.4 BLEU-4); a small
  set of everyday pairs closes the gap (68.8) without forgetting the formal domain.
- **Sign order:** models silently assume English word order; shuffle training makes them robust (53.4 vs 6.4).
- **Robustness to recognition mistakes** (the base paper's open problem): a simple, explainable 2-gram
  Kneser-Ney language model over the recogniser's top-10 candidates gives the most reliable gain:
  sign errors 35.7% → 24.9%, +9 BLEU-4, in every run. Noise training did not reliably help.
- Everything runs in the browser on a normal laptop, with no data leaving the device.

> **🎞 Slide:** 3–4 bullets: gap closed, order robustness, LM fixes recognition mistakes, live app.

---

## 10. Limitations (honest)
- **250 signs only, one at a time** with a pause between signs; continuous signing is out of scope. A sign
  outside the list is always mistaken for one of the 250 (the app has no "unknown sign" answer).
- **Glosses lose information:** facial expressions and use of space carry meaning in ASL; a gloss does not.
- **Everyday test glosses are rule-made and checked by one hearing person** (self-consistency kappa 0.687),
  not by Deaf signers. The rules were wrong 24% of the time, so the unchecked training pool is noisy too.
- **68.8 BLEU-4 is an in-domain upper bound:** training and test sentences share source and rules.
- **ASLG-PC12 scores are not comparable to published papers** (our own leakage-free split).
- **Recogniser accuracy varies a lot between people** (52–77%) and was trained on phone videos; laptop webcams
  differ.
- **The LM can overrule a correct but rare sign** (OWL CUTE → BOY CUTE): 40 broken vs 370 fixed signs.
- **Automatic sign cutting** (no keyboard) exists but is not yet the default; its timing is being measured
  (Step 8.5).

---

## 11. Suggestions (future work)
1. **Test with Deaf signers**, and have the everyday test set checked by fluent ASL users.
2. **More signs and continuous signing:** needs continuous-signing datasets and a different recogniser.
3. **An "unknown sign" answer:** reject low-confidence signs instead of forcing one of the 250.
4. **Use the n-gram LM inside BART** (combined decoding) or a larger sign-sequence corpus for the LM.
5. **Real sign order:** collect real ASL gloss sequences instead of rule-made ones.
6. **Bangla Sign Language:** the same pipeline can be retrained once sentence-level BdSL data exists.
7. **Phones:** test the web app on Android and iPhone browsers.

---

## 12. Use case scenarios and benefit to society
**Use cases**
1. **Clinic or pharmacy:** a deaf patient signs `HEAD OWIE` (OWIE, a child's word for "it hurts", is one of the
   250 signs) and the screen shows and speaks a sentence to the staff.
2. **Shop:** a customer signs what they want; the shopkeeper sees a clear sentence instead of guessing.
3. **Home:** 95% of deaf children have hearing parents; the 250 signs come from early-childhood vocabulary, so
   families can practise and communicate.
4. **Learners:** hearing people learning ASL can check whether their signs are understood.

**Benefit to society**
- **Independence:** short everyday tasks without waiting for an interpreter or a family member.
- **Low cost:** runs free in a web browser on a normal laptop with a webcam; important where most deaf people
  live (developing countries).
- **Privacy:** no video or data ever leaves the user's device.
- **Reusable:** the pipeline can be retrained for Bangla Sign Language.
- **Not a replacement for interpreters:** a helper for short messages; the screen also shows the recognised
  signs, so users can see when it is wrong.

> **🎞 Slide:** use case icons (clinic, shop, home, learner) + 3 benefit bullets.

---

## 13. Figure and table guide (what to use where)

### Figures to make (not from the notebooks)
| ID | What | Where |
|---|---|---|
| **A** | System diagram: offline training (Kaggle) → model files on Hugging Face → browser app (camera → MediaPipe → recogniser → LM → BART → text + speech). Text for it: ask Claude for "the system diagram text" (already given in chat) | Introduction, Method |
| **B** | Staircase flowchart of the app (INPUT → TRACKING → RECOGNISER → LANGUAGE MODEL → BART → OUTPUT) | Method / app slide |
| **C** | Use case diagram (Signer, Hearing person, Tester, Model host) | Use cases / app slide |
| **D** | App screenshots: start page, signs + sentence, Self-check 5/5 | Results 8.6 / demo |

### Figures from the notebooks (all in `results/figures/`)
| File | What it shows | Use in | Priority |
|---|---|---|---|
| `step04_fig1_domain_gap_v2.png` | BLEU-4 drop from ASLG to everyday, per system | Status / Results 8.1 | **Must** |
| `step04_fig2_by_length_v2.png` | Everyday BLEU-4 by number of signs | Results 8.1 | Optional |
| `step04_fig3_training_curves_v2.png` | Dev BLEU per epoch, training loss | Appendix | Report only |
| `step05_fig1_everyday_v1.png` | Everyday BLEU-4, normal vs shuffled order, per system | Results 8.2 | **Must** |
| `step05_fig2_dev_curves_v1.png` | ASLG and everyday dev BLEU per epoch | Appendix | Report only |
| `step06_fig1_training_v1.png` | Recogniser training curves | Appendix | Report only |
| `step06_fig2_per_sign_v1.png` | Accuracy per sign | Results 8.3 | Recommended |
| `step07_fig1_lm_tuning_v2.png` | Dev sign error rate for each k and λ | Method 6.6 | Recommended |
| `step07_fig2_translation_v2.png` | BLEU/chrF: correct signs vs recogniser vs recogniser + LM | Results 8.4 | **Must** |

### Tables (all in `results/tables/`)
| File | Use in |
|---|---|
| `step04_table1_baselines_v2.md` | Results 8.1 (Table 1) |
| `step05_table1_v1.md`, `step05_table2_paired_v1.md` | Results 8.2 (Table 2, significance) |
| `step06_table1_accuracy_v1.md`, `step06_table2_demo_signs_v1.md`, `step06_table3_confusions_v1.md` | Results 8.3 |
| `step07_table1_signs_v2.md`, `step07_table1b_perplexity_v2.md` | Results 8.4 (Table 4, perplexity) |
| `step07_table2_translation_test_v2.md`, `step07_table3_paired_v2.md` | Results 8.4 (Table 5, significance) |
| `step07_table4_examples_v2.md` | Results 8.4 (Table 6, examples) — **best for slides** |
| `step08_table1_bart_web_v1.md` | Results 8.5 |

### Video
| File | Where |
|---|---|
| `media/glossflow_demo_jeem_v1.mp4` | Demo slide, after Results and before Conclusion; backup if the live demo fails |

**Suggested slide order** (one slide per template item; results may take 2–3 slides):
Title → Introduction (Fig A) → Why important → Current techniques + gap (step04_fig1) → Techniques overview →
Datasets → Method (Fig A/B, step07_fig1) → Metrics → Results: gap closed (step05_fig1) → Results: recogniser +
LM (step07_fig2, Table 6) → Demo (Jeem's video + live) → Conclusion → Suggestions → Use cases + society.

---

## 14. Research repository (`glossflow-research`)
Suggested layout, so the paths in this report work as links on GitHub:
```
glossflow-research/            (public)
├── GlossFlow_Report_v6.md     ← this file
├── Proposal_Presentation.md
├── steps/                     ← Step01_… to Step08_… logs
├── notebooks/                 ← Step02_… to Step08_2_….ipynb
├── configs/                   ← the YAML configs
├── src/                       ← sign_nlp/ and sign_rec/ code
├── results/
│   ├── figures/               ← all step0X_fig*.png (unzipped from each results zip)
│   └── tables/                ← all step0X_table*.md
├── handover/                  ← handover files and Jeem's README
└── media/                     ← glossflow_demo_jeem_v1.mp4, app screenshots
```
**Never upload:** the HF token, `.env` files, model weights (`*.onnx`, `*.safetensors`), the Kaggle or ASLG
data, or raw test logs. GitHub's web upload takes files up to 25 MB; if Jeem's video is larger, compress it or
keep it in Google Drive and put the link in `media/README.md`.

---

## 15. How this project connects to NLP (CSE4465 topics)
Our main task, turning glosses into English, is **machine translation**: a sequence-to-sequence **natural language
generation** task. Almost every part of the course appears in the project, and each row below is something we
actually built or measured, not only mentioned.

| Course topic | Where it is in our project | Step |
|---|---|---|
| **Regular expressions, text normalisation** | Cleaning ASLG-PC12 (line breaks, spaces, invisible BOM character), removing gloss prefixes (`X-`, `DESC-`), normalising English the same way for training and scoring | 2, 4 |
| **Tokenization** | BART's subword (BPE) tokenizer; glosses lowercased because upper-case words split into many pieces; the browser tokenizer checked to give identical tokens (1,890/1,890) | 4, 8 |
| **Lemmatization, part-of-speech tagging, dependency parsing** | spaCy turns everyday English into glosses: base forms (*drinks → DRINK*), dropping words with no sign (*the, is*), removing dummy subjects ("**It** is raining") | 3 |
| **Word sense disambiguation** | The labelling found that 24% of rule-made glosses were wrong, mostly word-sense errors ("puzzled" → PUZZLE the toy, "Were there any glasses on the table?" → the GLASS-WINDOW sign) | 3 |
| **n-gram language models** | A Kneser-Ney 1-, 2- and 3-gram model of sign sequences, written from scratch | 7 |
| **Smoothing** | Kneser-Ney discounting; the discount estimated from our own counts with Ney's formula D = n1/(n1+2·n2) instead of the default 0.75 | 7 |
| **Perplexity** | Used to compare LM orders: 251 (no model) → 32.2 (2-gram) | 7 |
| **Decoding / dynamic programming (Viterbi)** | Exact Viterbi search over the recogniser's top-10 candidates; also greedy vs beam-search decoding for BART | 7, 8 |
| **Text classification** | The sign recogniser is a 250-class classifier, evaluated with accuracy, macro precision/recall/F1 and a confusion matrix | 6 |
| **Sequence learning, Transformers, attention** | Transformer trained from scratch (baseline), BART encoder-decoder, self-attention in the recogniser | 4, 6 |
| **Pretrained language models, fine-tuning** | BART-base fine-tuned; pretraining gave +8.8 BLEU-4 over the scratch model | 4, 5 |
| **Large language models, few-shot prompting** | Qwen2.5-1.5B-Instruct with 8 examples in the prompt, as a baseline | 4, 5 |
| **Data augmentation for low-resource translation** | Rule-made everyday pairs; shuffled sign order; noisy training glosses | 5, 7 |
| **Evaluation of generated text** | BLEU-1–4, chrF, ROUGE-L, METEOR; paired bootstrap significance tests | 4–8 |
| **Speech processing** | Text-to-speech output of the final sentence | 8 |
| **Ethics in NLP** | Consent of the signers, honest limits (glosses lose facial grammar), privacy (nothing leaves the device), non-commercial licence | all |

> **🎞 Slide:** this table, shortened to the 6–8 rows the teacher will recognise most (tokenization,
> lemmatization/POS, n-gram LM + smoothing + perplexity, Viterbi, Transformers/BART, LLM few-shot, evaluation
> metrics). This slide answers "why is this an NLP project?" directly.

---

## Appendix A: Training curves (overfitting checks)

![Figure A1. Step 4: (a) dev BLEU per epoch, (b) training loss; one line per seed](results/figures/step04_fig3_training_curves_v2.png)
*Figure A1. Step 4: (a) dev BLEU per epoch, (b) training loss; one line per seed* — `results/figures/step04_fig3_training_curves_v2.png`

![Figure A2. Step 5: (a) ASLG dev BLEU, (b) everyday dev BLEU per epoch](results/figures/step05_fig2_dev_curves_v1.png)
*Figure A2. Step 5: (a) ASLG dev BLEU, (b) everyday dev BLEU per epoch* — `results/figures/step05_fig2_dev_curves_v1.png`

![Figure A3. Step 6: recogniser training loss and validation accuracy per epoch](results/figures/step06_fig1_training_v1.png)
*Figure A3. Step 6: recogniser training loss and validation accuracy per epoch* — `results/figures/step06_fig1_training_v1.png`

---

## References
1. S. Chen and Y. Wang, "Improving Sign Language-Gloss Translations With Pretrained Models," *IEEE Access*,
   vol. 14, pp. 39461–39470, 2026. DOI: 10.1109/ACCESS.2026.3665295 **(base paper)**
2. A. Núñez-Marcos, O. Perez-de-Viñaspre, and G. Labaka, "A survey on Sign Language machine translation,"
   *Expert Systems with Applications*, vol. 213, 2023.
3. K. Yin and J. Read, "Better Sign Language Translation with STMC-Transformer," *COLING*, 2020.
4. A. Moryossef, K. Yin, G. Neubig, and Y. Goldberg, "Data Augmentation for Sign Language Gloss Translation,"
   *AT4SSL Workshop*, 2021.
5. X. Zhang and K. Duh, "Approaching Sign Language Gloss Translation as a Low-Resource Machine Translation
   Task," *AT4SSL Workshop*, 2021.
6. N. C. Camgoz, S. Hadfield, O. Koller, H. Ney, and R. Bowden, "Neural Sign Language Translation," *CVPR*, 2018.
7. A. Othman and M. Jemni, "English-ASL Gloss Parallel Corpus 2012: ASLG-PC12," *LREC Workshop on Sign
   Languages*, 2012.
8. T. Starner et al., "PopSign ASL v1.0: An Isolated American Sign Language Dataset Collected via Smartphones,"
   *NeurIPS Datasets and Benchmarks*, 2023.
9. D. Uthus, G. Tanzer, and M. Georg, "YouTube-ASL: A Large-Scale, Open-Domain American Sign Language-English
   Parallel Corpus," *NeurIPS Datasets and Benchmarks*, 2023.
10. M. Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation,
    Translation, and Comprehension," *ACL*, 2020.
11. R. Kneser and H. Ney, "Improved backing-off for M-gram language modeling," *ICASSP*, 1995.
12. H. Ney, U. Essen, and R. Kneser, "On structuring probabilistic dependences in stochastic language
    modelling," *Computer Speech & Language*, vol. 8, no. 1, 1994. DOI: 10.1006/csla.1994.1001
13. G. Martucci et al., *Interspeech*, 2021 (clean + noisy training copies). DOI: 10.21437/Interspeech.2021-265
    *(check the full title before submitting)*
14. United Nations, "International Day of Sign Languages." https://www.un.org/observances/sign-languages-day
15. World Federation of the Deaf, "Frequently Asked Questions." https://wfdeaf.org/contact/faqs/
