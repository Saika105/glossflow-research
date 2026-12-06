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
> **This file is also the slide guide.** Wherever a slide belongs, a block **🎞 Slide N** shows exactly what goes on
> it: the goal, the text, the figure (shown as it will look), what the presenter says, and a design tip.
> 19 slides + 1 backup, about 16–18 minutes. Appendix A has answers for likely presentation questions; Appendix B has viva answers on metrics and datasets.
> Section 13 lists every figure and table in one place, with its file path and where to use it.
> The figures from the notebooks are shown inside the report (Figures 1–9); they load from `results/figures/`.

### Slide overview
| # | Slide | Main figure | Time |
|---|---|---|---|
| 1 | Title | App screenshot | 0:30 |
| 2 | Introduction | System architecture | 1:00 |
| 3 | Why is this important? | — | 0:45 |
| 4 | Status of current techniques | Domain gap (Step 4) | 1:00 |
| 5 | Experimented techniques | — | 0:45 |
| 6 | Datasets | — | 1:00 |
| 7 | Method 1: data and everyday test set | Labelling page | 1:00 |
| 8 | Method 2: translator journey | Everyday vs shuffled (Step 5) | 1:00 |
| 9 | Method 3: recogniser + language model | Architecture + LM tuning | 1:15 |
| 10 | Evaluation metrics | — | 0:45 |
| 11 | Results 1: domain gap closed | Step 4 + Step 5 figures | 1:00 |
| 12 | Results 2: recogniser precision, recall, F1 | Confusion matrix + precision/recall | 1:15 |
| 13 | Results 3: recogniser + LM | Translation (Step 7) | 1:00 |
| 14 | Results 4: what the LM does | Examples table | 0:45 |
| 15 | Results 5: training and validation curves | Step 4, 5, 6 training curves | 1:00 |
| 16 | Live demo | Jeem's video | 2:00 |
| 17 | Conclusion | — | 0:45 |
| 18 | Limitations and suggestions | — | 0:45 |
| 19 | Use cases and benefit to society | Use case diagram | 0:45 |
| B | Backup: connection to NLP topics | — | if asked |

Still to add (marked 📌 where they go): the system architecture diagram, the use case diagram, a screenshot of the app, and a screenshot of the labelling page.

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


#### 🎞 Slide 1: Title
**Goal:** who we are, what we built, and that it is live.

**On the slide**
- **GlossFlow: From Signs to Sentences**
- Robust, everyday gloss-to-English translation for American Sign Language
- CSE4465 Natural Language Processing · ULAB · Fall 2026
- Course teacher: Raihan Kibria
- Team: *(names and IDs)*
- **Live app: glossflow.vercel.app**

**Figure:** a screenshot of the app showing recognised signs and a sentence (take it from the live app:
sign `please wait` and screenshot the page). Save as `results/figures/app_screenshot_v1.png`.

> 📌 **Add the screenshot of the app (signs + sentence on screen) here.** (file: `results/figures/app_screenshot_v1.png`)

**Say:** "Good morning. Our project is GlossFlow. It turns American Sign Language signs, made in front of a normal
laptop camera, into an English sentence that is shown on the screen and spoken aloud. It is not only a
prototype on our laptops: it is live at glossflow.vercel.app, and we will show it at the end."

**Design tip:** title on the left, screenshot on the right; the link in large text at the bottom.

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


#### 🎞 Slide 2: Introduction
**Goal:** the audience understands the three-step chain and what a gloss is.

**On the slide**
- Camera → **sign recogniser** → **gloss** → **language model + BART** → English sentence → speech
- **Gloss** = a written label for each sign, in the order it is signed
- `DOG DRINK WATER` → "The dog is drinking water."
- `THANK-YOU FOR PIZZA` → "Thanks for the pizza."
- **Our focus: the NLP part**, turning glosses into correct English

**Figure:** system architecture diagram.

> 📌 **Add the system architecture diagram here.** (file: `results/figures/system_architecture_v1.png`)

**Say:** "The system is a chain. First, MediaPipe finds the hands, body and lips in every video frame; it does not
understand anything, it only tracks positions. Second, our sign recogniser decides which of 250 signs was made,
and writes it as a gloss, a label like DOG or DRINK. Third, the NLP part: sign languages drop small words like
*the* and *is*, and use base forms like *drink* instead of *drinks*. So DOG DRINK WATER is not English yet. Turning
glosses into a correct sentence is a machine translation problem, and that is where our main work is."

**Design tip:** diagram large across the top; the two gloss examples below it in a small two-column table.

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


#### 🎞 Slide 3: Why is this important?
**Goal:** the problem is big and real, especially in Bangladesh.

**On the slide**
- **70+ million** deaf people worldwide; **80%+** live in developing countries *(United Nations)*
- **300+** sign languages *(United Nations)*
- **430 million** people with some hearing loss *(WHO, via World Federation of the Deaf)*
- **95%** of deaf children are born to hearing parents *(Moores 2000, cited in the PopSign paper)*
- Interpreters are rare and expensive, and absent in shops, clinics and homes

**Figure:** none. Show the four numbers very large, one per corner, with the source in small text.

**Say:** "More than 70 million deaf people use sign language, and most of them live in countries like ours, where
interpreters are even harder to find and afford. And 95% of deaf children are born to hearing parents, so many
families struggle to communicate at home. A free tool that runs on any laptop can help in short everyday
situations."

**Design tip:** big numbers, little text. No bullet list.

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


![Figure 1. BLEU-4 on formal ASLG-PC12 vs everyday sentences, per system (Step 4)](results/figures/step04_fig1_domain_gap_v2.png)
*Figure 1. The domain gap (Step 4).* Each colour is one system: **orange-red** = Transformer trained from scratch, **blue** = BART-base fine-tuned, **green** = Qwen2.5-1.5B LLM with 8 examples. For each system, the **dark bar** is BLEU-4 on the formal ASLG-PC12 test set and the **light (faded) bar** is BLEU-4 on our everyday test set. The black lines on top are the standard deviation over 3 seeds (the LLM ran once). Both trained models fall sharply from the dark to the light bar (BART 89.0 → 17.4); the LLM is the only system that is better on everyday sentences (58.3 → 28.2). — `results/figures/step04_fig1_domain_gap_v2.png`


#### 🎞 Slide 4: Status of current techniques
**Goal:** what already exists, and the two open problems we target.

**On the slide**
- **End-to-end** (video → sentence) vs **cascaded** (video → glosses → sentence)
- Cascaded scored much higher: **18.13 vs 9.58 BLEU** *(Camgoz et al., CVPR 2018)*
- Full video → sentence is still hard: 12.39 BLEU with 984 hours of video *(YouTube-ASL, NeurIPS 2023)*
- Pretrained models help gloss → text: **+9.47 BLEU** *(Chen & Wang 2026, our base paper)*
- **Open problem 1:** recognition mistakes hurt the pretrained model most (−1.01 vs −0.36 BLEU); the paper asks for
  "robustness-oriented" future work
- **Open problem 2:** the standard dataset, ASLG-PC12, is formal European Parliament text, not everyday talk

**Figure:** our measurement of problem 2 (Step 4).

![BLEU-4 on formal ASLG-PC12 vs everyday sentences](results/figures/step04_fig1_domain_gap_v2.png)
*Figure 1. The domain gap (Step 4).* Each colour is one system: **orange-red** = Transformer trained from scratch, **blue** = BART-base fine-tuned, **green** = Qwen2.5-1.5B LLM with 8 examples. For each system, the **dark bar** is BLEU-4 on the formal ASLG-PC12 test set and the **light (faded) bar** is BLEU-4 on our everyday test set. The black lines on top are the standard deviation over 3 seeds (the LLM ran once). Both trained models fall sharply from the dark to the light bar (BART 89.0 → 17.4); the LLM is the only system that is better on everyday sentences (58.3 → 28.2). — `results/figures/step04_fig1_domain_gap_v2.png`

**Say:** "There are two ways to build such a system. The cascaded way, which we follow, splits the job into
recognising signs and translating them, and it worked much better in the literature. Our base paper showed that
pretrained models improve the translation, but also that they suffer most from recognition mistakes, and the
authors themselves call for robustness work. The second problem is that the standard dataset is parliament
language. This figure is our own measurement of how big that problem is: every model loses most of its score on
everyday sentences."

**Design tip:** text on the left half, the figure on the right half. Highlight the two open problems in a box.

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


#### 🎞 Slide 5: Experimented techniques (overview)
**Goal:** the toolbox, before the details.

**On the slide**

| Technique | Role in our project |
|---|---|
| **BART-base** (encoder-decoder), fine-tuned | Main translator |
| Transformer from scratch | Baseline |
| **Qwen2.5-1.5B LLM**, 8 examples in the prompt | Baseline, no training |
| Rule-made everyday data + **shuffled sign order** | Fix for the domain gap |
| **Kneser-Ney n-gram LM + Viterbi decoding** | Fix for recognition mistakes |
| 1D-CNN + Transformer on MediaPipe points | Sign recogniser |

**Figure:** none; the table is the content.

**Say:** "Our main translator is BART. Why not BERT, which we studied in class? BERT only understands text; it
cannot write a new sentence. Translation must generate a sentence, so it needs an encoder and a decoder. BART is a
BERT-like encoder plus a decoder, and it is small enough to train on a free GPU and even to run in a web browser.
We compared it with a model trained from scratch and with a small LLM that is only given examples."

**Design tip:** the table only; bold the two fixes (rows 4 and 5), since they are our contributions.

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


#### 🎞 Slide 6: Datasets
**Goal:** what data we used, and that we built our own test set.

**On the slide**

| Dataset | Size | Used for |
|---|---|---|
| **ASLG-PC12** (gloss ↔ English) | 81,092 pairs after removing duplicates | Train and test the translator |
| **Google ASL Signs / PopSign** | 94,477 clips, 250 signs, 21 Deaf signers | Train the sign recogniser |
| **Tatoeba** | 2 million everyday English sentences | Source of everyday data |
| **Our everyday test set** | **270 hand-checked pairs** | Test everyday translation |

- Formal: `WRITE STATEMENT AND DESC-ORAL QUESTION TABLE SEE MINUTE` → "written statements and oral questions tabling see minutes"
- Everyday: `THANK-YOU FOR PIZZA` → "thanks for the pizza"

**Figure:** none; the two example lines make the point.

**Say:** "ASLG-PC12 is the standard dataset, but look at its style compared with an everyday sentence. The sign
data comes from Google's ASL dataset, recorded on phones by Deaf signers who consented. And because no everyday
test set existed for these 250 signs, we built one ourselves, which the next slide explains."

**Design tip:** the table on top; the two example lines below in a coloured box labelled "Formal vs everyday".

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
the language model (λ) and the model order were all chosen on the development set: a 2-gram model with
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

### 6.8 Method at a glance: short points, figures and slides
The same steps as the story above, as short points. The figures and the method slides (Slides 7–9) are here.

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

#### Data and the everyday test set (Steps 2–3)
- ASLG-PC12: 87,710 pairs → 6,618 exact duplicates removed → 81,092; split **by gloss** (76,085 / 2,006 / 3,001)
- Tatoeba: 2,041,097 sentences → kept those whose words all have a sign
- spaCy rules (lemma, POS tag, dependency) turn sentences into glosses; 4 rule versions, each fixing meaning errors
- 3,474 candidate pairs → **400 checked by hand** (Saika), 40 hidden repeats → kappa **0.687**
- **24%** of rule glosses wrong → **270 correct pairs** = everyday test set; 2,774 + 300 pairs left for training/dev

#### 🎞 Slide 7: Method 1: data and the everyday test set
**Goal:** how we made a fair, hand-checked everyday test set.

**On the slide**
1. Removed **6,618 duplicate** pairs; split **by gloss**, so no test sentence is in training
2. spaCy rules (lemmas, POS tags, parsing) turned Tatoeba sentences into glosses
3. **4 versions** of the rules, each fixing meaning errors:
   "She went **without** saying why" → HE-SHE-IT GO SAY WHY ✗ (meaning flipped)
4. **400 pairs checked by hand**, 40 hidden repeats → consistency kappa **0.687**
5. **24% of rule glosses were wrong** → only correct pairs kept: **270 test pairs**

**Figure:** screenshot of the click-to-label page (open `results/step03/audit_page_saika_v3.html` in a browser and
take a screenshot). Save as `results/figures/labelling_page_v1.png`.

> 📌 **Add the screenshot of the click-to-label page here.** (file: `results/figures/labelling_page_v1.png`)

**Say:** "Making glosses by rules sounds easy, but every version of our rules changed the meaning of some
sentences: 'She went without saying why' lost the word *without* and meant the opposite. We fixed each problem
before any labelling. Then Saika checked 400 pairs by hand on this page. Forty of them came back a second time
without her knowing, to measure how consistent one person is. The finding: a quarter of the rule-made glosses
were wrong, mostly because of word senses no rule can see. Only the correct ones became our test set."

**Design tip:** numbered steps on the left, the screenshot on the right; make "24%" stand out.

#### Translator (Steps 4–5)
- **BART-base** (`facebook/bart-base`) fine-tuned for up to 6 epochs; the checkpoint with the best ASLG dev
  BLEU is kept. Same settings for every system, so only the training data differs.
- **Everyday data:** the 2,774 pool pairs, copied 5 times (about 15% of the training data), added to ASLG-PC12.
- **Shuffle variant:** same sentences, but 4 of the 5 copies have the signs in random order.
- Every trained system was run with **3 random seeds**; results are mean ± standard deviation.

#### 🎞 Slide 8: Method 2: the translator journey
**Goal:** the three moves that built the translator.

**On the slide**
1. **Measure first:** BART trained on formal data scores 89.0 BLEU-4 on formal text but **17.4** on everyday text
2. **Fix the data:** add 2,774 everyday pairs (15% of training); nothing else changed
3. **Test sign order:** shuffle the signs → models collapse → **train with shuffled order too**
- 3 random seeds per system; models chosen on development sets, never on the test set

**Figure:** everyday BLEU-4 with English order vs shuffled order (Step 5).

![Everyday BLEU-4: English order vs shuffled order](results/figures/step05_fig1_everyday_v1.png)
*Figure 3. Everyday BLEU-4 with signs in English order vs shuffled (Step 5).* Each colour is one system: **blue** = BART trained on ASLG only, **pink** = BART + everyday data (rules), **orange** = BART + everyday data with shuffled order (**the model used in the app**), **green** = Qwen2.5 LLM. For each system, the **solid bar** is the everyday test with signs in English order and the **faded bar** the same sentences with the signs shuffled. Black lines = standard deviation over 3 seeds. Pink is highest in English order (68.8) but collapses when the order changes (6.4); orange is the only system that stays high on shuffled signs (53.4). — `results/figures/step05_fig1_everyday_v1.png`

**Say:** "We always measured before changing anything. Our first training run would have taken 30 hours, because
the graphics card only imitated a 16-bit number format; switching formats made it ten times faster. The first fix
was data: adding everyday pairs, with everything else unchanged so that any difference comes from the data. Then
we asked a question nobody had measured: what if the signs are not in English word order? Real signers and the
recogniser don't always follow English order. The models collapsed, so we trained with shuffled order as well."

**Design tip:** the three steps as three boxes with arrows (left to right); the figure underneath.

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

![Figure 6. Dev sign error rate for each number of candidates k and LM weight λ (Step 7)](results/figures/step07_fig1_lm_tuning_v2.png)
*Figure 6. Choosing the language-model settings on the development set (Step 7).* The y-axis is the sign error rate on the development set (lower is better); the x-axis is the language-model weight λ. The colours are the number of recogniser candidates k: **light blue** = 3, **dark blue** = 5, **green** = 10. **Solid lines** use the discount estimated with Ney's formula, **dashed lines** the default 0.75; they are almost the same. The **grey dotted line** at the top is the recogniser alone (about 37%). The **orange dot** is the chosen setting: k = 10, λ = 1.0, Ney discount (about 27%). A small λ gives the language model too little say; a large λ lets it overrule correct signs. — `results/figures/step07_fig1_lm_tuning_v2.png`

#### 🎞 Slide 9: Method 3: recogniser + language model
**Goal:** how we made the translation robust to recognition mistakes, our main NLP contribution.

**On the slide**
- Recogniser: 95 MediaPipe points per frame → **top-10 sign candidates** with probabilities
- Realistic mistakes: real clips from **3 signers never seen in training**
- **2-gram Kneser-Ney language model**, written from scratch, scores each sign sequence
- **Viterbi** finds the best sequence: recogniser confidence + λ × language model
- Discount estimated from our counts (Ney et al. 1994); k = 10, λ = 1.0 chosen on the dev set

**Figures:** the architecture diagram (language model box highlighted) and the tuning result.

> 📌 **Add the system architecture diagram here.** (file: `results/figures/system_architecture_v1.png`)

![Dev sign error rate for each k and λ](results/figures/step07_fig1_lm_tuning_v2.png)
*Figure 6. Choosing the language-model settings on the development set (Step 7).* The y-axis is the sign error rate on the development set (lower is better); the x-axis is the language-model weight λ. The colours are the number of recogniser candidates k: **light blue** = 3, **dark blue** = 5, **green** = 10. **Solid lines** use the discount estimated with Ney's formula, **dashed lines** the default 0.75; they are almost the same. The **grey dotted line** at the top is the recogniser alone (about 37%). The **orange dot** is the chosen setting: k = 10, λ = 1.0, Ney discount (about 27%). A small λ gives the language model too little say; a large λ lets it overrule correct signs. — `results/figures/step07_fig1_lm_tuning_v2.png`

**Say:** "The recogniser is right first time about two times in three, but its mistakes are mostly near-identical
signs, like CAT and KITTY. The right sign is usually among its top ten guesses. So we let a language model use the
sentence context to choose: an n-gram model of sign sequences, with Kneser-Ney smoothing, exactly as in the
course, and Viterbi search to find the best path. This figure shows how we chose its settings on the development
set: every setting beats the recogniser alone, and ten candidates work best."

**Design tip:** architecture diagram small at the top with the LM box circled; the tuning figure large below.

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


#### 🎞 Slide 10: Evaluation metrics
**Goal:** how we judged everything.

**On the slide**

| Metric | Measures | For |
|---|---|---|
| BLEU-1–4 | Matching words and word groups | Sentences |
| chrF | Matching characters (*drink* vs *drinks*) | Sentences |
| ROUGE-L, METEOR | Shared word order; stems and synonyms | Sentences |
| Top-1 / top-5, macro F1 | Correct sign first / in top 5 | Recogniser |
| Sign error rate | % wrong signs in a sentence | Recogniser + LM |
| Perplexity | How surprised the LM is | Language model |
| Paired bootstrap test | Is a gain real or luck? | All comparisons |

**Example:** correct "I want to drink water." vs output "I want drink water." → BLEU-1 high (all words present),
BLEU-4 lower ("want to drink" missing), chrF in between.

**Figure:** none.

**Say:** "Each metric sees a different kind of error, so we use several. And we only call something an improvement
when the paired bootstrap test says it is significant, so that one lucky run cannot fool us."

**Design tip:** table on top, the example in a box below.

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
> Optional: `step04_fig2_by_length_v2.png`. Training curves: section 8.5.

![Figure 1. BLEU-4 on formal ASLG-PC12 vs everyday sentences, per system (Step 4)](results/figures/step04_fig1_domain_gap_v2.png)
*Figure 1. The domain gap (Step 4).* Each colour is one system: **orange-red** = Transformer trained from scratch, **blue** = BART-base fine-tuned, **green** = Qwen2.5-1.5B LLM with 8 examples. For each system, the **dark bar** is BLEU-4 on the formal ASLG-PC12 test set and the **light (faded) bar** is BLEU-4 on our everyday test set. The black lines on top are the standard deviation over 3 seeds (the LLM ran once). Both trained models fall sharply from the dark to the light bar (BART 89.0 → 17.4); the LLM is the only system that is better on everyday sentences (58.3 → 28.2). — `results/figures/step04_fig1_domain_gap_v2.png`

![Figure 2. Everyday BLEU-4 by number of signs (Step 4)](results/figures/step04_fig2_by_length_v2.png)
*Figure 2. Everyday BLEU-4 by sentence length (Step 4).* The x-axis is the number of signs in the gloss, the y-axis BLEU-4 on the everyday test set; one line per system, in the same colours as Figure 1 (orange-red = Transformer, blue = BART, green = Qwen). Error bars = standard deviation over seeds. Short glosses are the hardest for every system: all score 4 BLEU-4 or less on 2-sign items. — `results/figures/step04_fig2_by_length_v2.png`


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
> system). Training curves: section 8.5. Paired tests: `step05_table2_paired_v1.md`.

![Figure 3. Everyday BLEU-4 with signs in English order vs shuffled order, per system (Step 5)](results/figures/step05_fig1_everyday_v1.png)
*Figure 3. Everyday BLEU-4 with signs in English order vs shuffled (Step 5).* Each colour is one system: **blue** = BART trained on ASLG only, **pink** = BART + everyday data (rules), **orange** = BART + everyday data with shuffled order (**the model used in the app**), **green** = Qwen2.5 LLM. For each system, the **solid bar** is the everyday test with signs in English order and the **faded bar** the same sentences with the signs shuffled. Black lines = standard deviation over 3 seeds. Pink is highest in English order (68.8) but collapses when the order changes (6.4); orange is the only system that stays high on shuffled signs (53.4). — `results/figures/step05_fig1_everyday_v1.png`


#### 🎞 Slide 11: Results 1: the domain gap, and closing it
**Goal:** the gap was real, and our data fix closed it.

**On the slide**
- BART: **89.0** BLEU-4 on formal text → **17.4** on everyday sentences
- \+ everyday data: **17.4 → 68.8**, with **no loss** on formal text
- Shuffled signs: models collapse (**68.8 → 6.4**); shuffle training keeps **53.4**

| System | Formal | Everyday | Everyday, shuffled |
|---|---|---|---|
| BART (formal data only) | 89.0 | 17.4 | 1.7 |
| + everyday data | 89.1 | **68.8** | 6.4 |
| + everyday data, shuffled order (**used in the app**) | 89.2 | 57.2 | **53.4** |
| Qwen2.5 LLM, 8 examples | 58.3 | 28.2 | 6.3 |

**Figures**

![BLEU-4 on formal vs everyday](results/figures/step04_fig1_domain_gap_v2.png)
*Figure 1. The domain gap (Step 4).* Each colour is one system: **orange-red** = Transformer trained from scratch, **blue** = BART-base fine-tuned, **green** = Qwen2.5-1.5B LLM with 8 examples. For each system, the **dark bar** is BLEU-4 on the formal ASLG-PC12 test set and the **light (faded) bar** is BLEU-4 on our everyday test set. The black lines on top are the standard deviation over 3 seeds (the LLM ran once). Both trained models fall sharply from the dark to the light bar (BART 89.0 → 17.4); the LLM is the only system that is better on everyday sentences (58.3 → 28.2). — `results/figures/step04_fig1_domain_gap_v2.png`

![Everyday BLEU-4: English order vs shuffled order](results/figures/step05_fig1_everyday_v1.png)
*Figure 3. Everyday BLEU-4 with signs in English order vs shuffled (Step 5).* Each colour is one system: **blue** = BART trained on ASLG only, **pink** = BART + everyday data (rules), **orange** = BART + everyday data with shuffled order (**the model used in the app**), **green** = Qwen2.5 LLM. For each system, the **solid bar** is the everyday test with signs in English order and the **faded bar** the same sentences with the signs shuffled. Black lines = standard deviation over 3 seeds. Pink is highest in English order (68.8) but collapses when the order changes (6.4); orange is the only system that stays high on shuffled signs (53.4). — `results/figures/step05_fig1_everyday_v1.png`

**Say:** "Adding 2,774 everyday pairs raised the everyday score from 17 to 69 in every run, without forgetting the
formal domain: the gap is a data problem, not a model problem. But the shuffled test showed that all models
secretly rely on English word order. The shuffle-trained model survives, and that is the one our app uses. Honest
note: 68.8 is an upper bound, because training and test sentences come from the same source and the same rules."

**Design tip:** the two figures side by side; the table only in the report, or as a small table under the figures.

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
> Training curves: section 8.5.

![Figure 4. Recogniser accuracy per sign on the 3 unseen test signers (Step 6)](results/figures/step06_fig2_per_sign_v1.png)
*Figure 4. Recogniser accuracy per sign (Step 6).* **(a)** Test accuracy of all 250 signs on the 3 unseen signers, sorted from best to worst (**blue line**); the **orange dots** are the 25 signs used in our demo sentences. **(b)** The demo signs one by one (orange bars): PLEASE, STORE, DRINK and HELLO are right almost 90% of the time; CAT (34%) and GLASS-WINDOW (13%) are the weakest. (Labels as in the dataset: "minemy" = MY, "weus" = WE.) — `results/figures/step06_fig2_per_sign_v1.png`


#### Precision, recall, F1 and the confusion matrix
Accuracy alone hides which signs fail and how. So we also computed **precision** (when the model says a sign, how often is it right?),
**recall** (of all clips of a sign, how many did it find?) and their balance **F1**, for every one of the 250 signs, from the saved test
confusion matrices. **Macro** averages count every sign equally; **weighted** averages count each sign by its number of test clips.

**Table 3b: precision, recall and F1 (%), 3 unseen test signers, 13,088 clips** — `results/tables/step06_table4_prf_v1.md`

| Run | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |
|---|---|---|---|---|---|---|
| rec_s0 | 65.36 | 63.36 | 62.91 | 65.88 | 63.68 | 63.33 |
| rec_s1 (release) | 66.56 | 65.34 | 65.02 | 67.14 | 65.69 | 65.48 |
| rec_s2 | 65.27 | 63.28 | 62.86 | 65.67 | 63.63 | 63.22 |
| **Mean ± std** | **65.73 ± 0.72** | **63.99 ± 1.17** | **63.60 ± 1.23** | **66.23 ± 0.79** | **64.33 ± 1.17** | **64.01 ± 1.28** |

**Table 3c: best and worst signs (release model rec_s1)** — `results/tables/step06_table5_prf_signs_v1.md` (all 250 signs: `results/figures/step06_prf_per_sign_v1.csv`)

| | Sign | Precision | Recall | F1 | Most often confused with |
|---|---|---|---|---|---|
| best | AIRPLANE | 93.4 | 98.3 | 95.8 | READ (2%) |
| best | FLOWER | 86.9 | 96.4 | 91.4 | FOOD (2%) |
| best | CALL-ON-PHONE | 95.7 | 84.9 | 90.0 | YELLOW (8%) |
| best | COW | 86.9 | 93.0 | 89.8 | CLOUD (2%) |
| best | CLOWN | 85.5 | 94.0 | 89.5 | FLOWER (2%) |
| worst | GLASS-WINDOW | 35.3 | 13.0 | 19.0 | TOOTH (37%) |
| worst | CHIN | 19.1 | 23.1 | 20.9 | SAY (38%) |
| worst | GIVE | 23.1 | 20.0 | 21.4 | MANY (9%) |
| worst | SUN | 50.0 | 19.2 | 27.8 | HELLO (21%) |
| worst | INTO | 25.0 | 31.4 | 27.8 | ELEPHANT (8%) |

- **Precision is about 1.7 points higher than recall** (macro 65.7 vs 64.0): a few "magnet" signs are predicted too often, which lowers
  their precision and steals recall from the signs they swallow.
- **Weighted recall equals top-1 accuracy** (64.33), as it must; the macro and weighted values are close because every sign has a similar
  number of test clips (39–62).
- **The confusion matrix shows mostly look-alike or mean-alike pairs** (Figure 10): CAT/KITTY, AWAKE/WAKE, LISTEN/HEAR, GOOSE/BIRD,
  PUPPY/DOG. These are exactly the mistakes the language model in Step 7 can fix from context.
- **SUN → HELLO (21%)** is the same mistake the app made in Saika's first live test.
- How it was computed: `src/sign_rec/report_confusion.py` reads `results/step06/rec_s*_test_confusion_v1.npy`; no new training. Its macro
  values equal those from the Step 6 log exactly.

![Figure 10. Confusion matrix of the sign recogniser](results/figures/step06_fig3_confusion_v1.png)
*Figure 10. Confusion matrix of the sign recogniser (release model rec_s1, 3 unseen test signers, 13,088 clips).* Each row is the **true sign**, each column the **sign the model predicted**; a cell's colour is the share of that true sign's test clips (white = 0%, dark blue = 100%). **(a)** All 250 signs: the dark **diagonal** line is the correct predictions; the faint dots away from it are mistakes, spread thinly over many signs. **(b)** Zoom on the 20 signs involved in the most frequent mistakes (alphabetical; numbers = % of the row's clips, shown when ≥ 10%). Diagonal cells are correct answers; off-diagonal cells are confusions, e.g. **CAT → KITTY 57%**, **WOLF → SLEEPY 53%**, **AWAKE → WAKE 48%**, **GOOSE → BIRD 41%**, **CHIN → SAY 38%**, **LISTEN → HEAR 38%**: mostly signs that look almost the same or mean almost the same. — `results/figures/step06_fig3_confusion_v1.png`

![Figure 11. Precision vs recall for each sign](results/figures/step06_fig4_prf_v1.png)
*Figure 11. Precision vs recall for each of the 250 signs (release model rec_s1).* Each **dot is one sign**: its **recall** (x-axis: of all clips of this sign, the % the model got right) against its **precision** (y-axis: of all the times the model said this sign, the % that were right). The **colour** is the sign's F1 (dark purple = low, yellow = high). The **orange dashed lines** are the macro averages (recall 65.3%, precision 66.6%), and the **grey dotted diagonal** is where precision = recall. Top right = reliable signs (AIRPLANE, FLOWER, CALL-ON-PHONE, F1 ≈ 90–96%); bottom left = weak signs (GLASS-WINDOW, CHIN, GIVE, F1 ≈ 19–21%). A dot far above the diagonal (e.g. SUN: precision 50%, recall 19%) means the model rarely says that sign but is often right when it does; a dot below it means the model says the sign too often. — `results/figures/step06_fig4_prf_v1.png`

#### 🎞 Slide 12: Results 2: recogniser precision, recall, F1 and confusion matrix
**Goal:** show how good the recogniser is per sign, and what kind of mistakes it makes.

**On the slide**
- 3 unseen signers, 13,088 clips, 250 signs
- **Macro precision 65.7%, macro recall 64.0%, macro F1 63.6%** (mean of 3 seeds)
- Best signs: AIRPLANE (F1 96%), FLOWER (91%) · Worst: GLASS-WINDOW (19%), CHIN (21%)
- Mistakes are look-alike signs: **CAT → KITTY 57%**, WOLF → SLEEPY 53%, AWAKE → WAKE 48%, LISTEN → HEAR 38%

| | Precision | Recall | F1 |
|---|---|---|---|
| Macro (mean ± std, 3 seeds) | 65.73 ± 0.72 | 63.99 ± 1.17 | 63.60 ± 1.23 |
| Weighted | 66.23 ± 0.79 | 64.33 ± 1.17 | 64.01 ± 1.28 |

**Figures**

![Figure 10. Confusion matrix of the sign recogniser](results/figures/step06_fig3_confusion_v1.png)
*Figure 10. Confusion matrix of the sign recogniser (release model rec_s1, 3 unseen test signers, 13,088 clips).* Each row is the **true sign**, each column the **sign the model predicted**; a cell's colour is the share of that true sign's test clips (white = 0%, dark blue = 100%). **(a)** All 250 signs: the dark **diagonal** line is the correct predictions; the faint dots away from it are mistakes, spread thinly over many signs. **(b)** Zoom on the 20 signs involved in the most frequent mistakes (alphabetical; numbers = % of the row's clips, shown when ≥ 10%). Diagonal cells are correct answers; off-diagonal cells are confusions, e.g. **CAT → KITTY 57%**, **WOLF → SLEEPY 53%**, **AWAKE → WAKE 48%**, **GOOSE → BIRD 41%**, **CHIN → SAY 38%**, **LISTEN → HEAR 38%**: mostly signs that look almost the same or mean almost the same. — `results/figures/step06_fig3_confusion_v1.png`

![Figure 11. Precision vs recall for each sign](results/figures/step06_fig4_prf_v1.png)
*Figure 11. Precision vs recall for each of the 250 signs (release model rec_s1).* Each **dot is one sign**: its **recall** (x-axis: of all clips of this sign, the % the model got right) against its **precision** (y-axis: of all the times the model said this sign, the % that were right). The **colour** is the sign's F1 (dark purple = low, yellow = high). The **orange dashed lines** are the macro averages (recall 65.3%, precision 66.6%), and the **grey dotted diagonal** is where precision = recall. Top right = reliable signs (AIRPLANE, FLOWER, CALL-ON-PHONE, F1 ≈ 90–96%); bottom left = weak signs (GLASS-WINDOW, CHIN, GIVE, F1 ≈ 19–21%). A dot far above the diagonal (e.g. SUN: precision 50%, recall 19%) means the model rarely says that sign but is often right when it does; a dot below it means the model says the sign too often. — `results/figures/step06_fig4_prf_v1.png`

**Say:** "Here is the recogniser per sign. Precision asks: when it says CAT, is it right? Recall asks: of all CAT clips, how many did it
find? Averaged over the 250 signs, both are about 64 to 66%. The confusion matrix shows where the errors go: almost all mistakes are
between signs that look or mean almost the same, like CAT and KITTY or LISTEN and HEAR. That is why a language model, which knows which
word fits the sentence, can fix them, which is the next slide."

**Design tip:** confusion matrix (panel b, the zoom) large on the left; the small table and the precision/recall plot on the right.
Panel (a) can be left out of the slide if space is short.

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
> recogniser + LM) and **Table 6**, the examples, which audiences understand best. Method (section 6.8):
> `step07_fig1_lm_tuning_v2.png`.

![Figure 5. BLEU-4 / chrF with correct signs, recogniser top-1, and top-10 + n-gram LM (Step 7)](results/figures/step07_fig2_translation_v2.png)
*Figure 5. Translation quality with correct signs, recogniser output, and recogniser + language model (Step 7).* The three groups on the x-axis are three kinds of input to BART: **correct signs** (the best possible case), the **recogniser's first guess** (top-1), and the **recogniser's top 10 candidates corrected by the n-gram language model**. The colours are three BART versions: **yellow-orange** = trained on clean data only (Step 5, **used in the app**), **dark orange** = trained on all-noisy glosses (Step 7 v1), **green** = trained on clean + noisy copies (Step 7 v2). Black lines = standard deviation over 3 seeds. Recognition mistakes drop every model from about 52–57 to 21–24 BLEU-4; the language model brings all of them back to about 30–31. — `results/figures/step07_fig2_translation_v2.png`


#### 🎞 Slide 13: Results 3: recogniser and language model
**Goal:** our main robustness result.

**On the slide**
- Recogniser on 3 unseen signers: **64.3%** top-1, **83.3%** top-5
- Sign errors: **35.7% → 24.9%** with the language model
- Fully correct sentences: **23% → 36%**
- Translation: **+9 BLEU-4, +8 chrF**, in every run, p < 0.001
- Noise training (the base paper's suggestion): **no reliable gain**

| Input to BART | BLEU-4 | chrF |
|---|---|---|
| Correct signs (upper bound) | 57.2 | 73.6 |
| Recogniser alone | 20.8 | 41.0 |
| **Recogniser + language model** | **30.1** | **49.3** |

**Figure:** translation quality for the three inputs (Step 7).

![BLEU-4 / chrF: correct signs, recogniser, recogniser + LM](results/figures/step07_fig2_translation_v2.png)
*Figure 5. Translation quality with correct signs, recogniser output, and recogniser + language model (Step 7).* The three groups on the x-axis are three kinds of input to BART: **correct signs** (the best possible case), the **recogniser's first guess** (top-1), and the **recogniser's top 10 candidates corrected by the n-gram language model**. The colours are three BART versions: **yellow-orange** = trained on clean data only (Step 5, **used in the app**), **dark orange** = trained on all-noisy glosses (Step 7 v1), **green** = trained on clean + noisy copies (Step 7 v2). Black lines = standard deviation over 3 seeds. Recognition mistakes drop every model from about 52–57 to 21–24 BLEU-4; the language model brings all of them back to about 30–31. — `results/figures/step07_fig2_translation_v2.png`

**Say:** "Recognition mistakes are the real bottleneck: they drop the score from 57 to 21. The language model wins
back 9 BLEU points and 8 chrF points, in every run, without retraining anything. We also tried the direction
the base paper suggested, training BART on noisy glosses, and it did not help reliably: a negative result we
report honestly."

**Design tip:** figure on the left, the small table on the right; highlight the "+ language model" row.


#### 🎞 Slide 14: Results 4: what the language model does
**Goal:** make the numbers concrete with real examples.

**On the slide** (from `results/tables/step07_table4_examples_v2.md`)

| Recogniser alone → BART | With language model → BART |
|---|---|
| KITTY LOOK BIRD → *look! a kitty!* | CAT LOOK BIRD → *look! a cat!* ✓ |
| THANK-YOU FOR WHERE → *thank you for where.* | THANK-YOU FOR PIZZA → *thanks for the pizza.* ✓ |
| WHO CHIN CARROT → *who has the carrot under the chin?* | WHO SAY HE-SHE-IT → *who said it?* ✓ |
| HAPPY HORSE LIKE APPLE → *the apple is happy.* | MY HORSE LIKE APPLE → *my horse likes apples.* ✓ |
| OWL CUTE → *the owl is cute.* | BOY CUTE → *this boy is cute.* ✗ |

- Over the test set: **370 signs fixed, 40 broken**

**Figure:** none; the table is the picture.

**Say:** "Here is what that looks like. The recogniser confused CAT with KITTY, PIZZA with WHERE, and produced
nonsense like 'who has the carrot under the chin'. The language model fixed all of these. And one honest failure:
it sometimes replaces a correct but rare sign, like OWL, with a common one, like BOY."

**Design tip:** green tick column for fixes, red cross for the failure; large font, few words.

### 8.5 Training and validation curves: did the models overfit? (Steps 4–6)
Every model was watched during training on data it was not trained on (the development or validation set), and
the checkpoint used later was always the one that was best on that data, never on the test set. The curves below
show what happened.

**Translator, Step 4 (Figure 7).** On the development set, BLEU rises and then levels off; it never falls. BART is
at about 87 after the first epoch and about 89 from epoch 2 to 6, with gains below 0.5 after epoch 2. The model
trained from scratch climbs from about 57 to about 80 and levels off from epoch 10; early stopping ended it after
about 14–16 of its 20 epochs. The training loss levels off at about 1.5, which is expected because label smoothing
keeps the loss from reaching zero. **No overfitting.**

![Figure 7. Step 4: (a) development BLEU per epoch, (b) training loss; one line per seed](results/figures/step04_fig3_training_curves_v2.png)
*Figure 7. Training curves of the Step 4 translators.* **(a)** BLEU on the ASLG development subset after each epoch; **(b)** training loss after each epoch. One line per seed: **orange-red** = Transformer from scratch, **blue** = BART-base (the LLM is not trained, so it has no curve). Development BLEU rises and then levels off; it never falls, so the models did not overfit. The loss stops near 1.5 because label smoothing keeps it from reaching zero. — `results/figures/step04_fig3_training_curves_v2.png`

**Translator with everyday data, Step 5 (Figure 8).** The formal (ASLG) development score rises to about 88.5–89.1
for both new models, the same as in Step 4, so adding everyday data did not make the model forget the formal
domain. The everyday development score is already close to its final level after the first epoch (about 65–67 for
the rules model, 53–56 for the shuffle model) and then stays flat: the everyday style is learned very fast, and
more epochs do not help it. **No overfitting.**

![Figure 8. Step 5: (a) ASLG development BLEU, (b) everyday development BLEU per epoch](results/figures/step05_fig2_dev_curves_v1.png)
*Figure 8. Development curves of the Step 5 translators.* **(a)** BLEU on the formal ASLG development subset, **(b)** BLEU on the everyday development set, after each epoch; one line per seed. **Blue** = BART (ASLG only), **pink** = + everyday (rules), **orange** = + everyday (rules + shuffle). In (a) all three reach about 88.5–89, so the everyday data did not make the model forget the formal domain. In (b) the two everyday models are already near their final level after epoch 1 and then stay flat, while blue stays low: no overfitting. — `results/figures/step05_fig2_dev_curves_v1.png`

**Sign recogniser, Step 6 (Figure 9).** Here we did see overfitting, to the 16 training signers. The figure shows that the training loss keeps falling while validation accuracy rises fast for about 10 epochs and then only creeps up (from about 61% to 65%). The training log also records the validation loss (not drawn in the figure): it is lowest around epoch 13 (1.72) and then rises to about 1.9. So the model keeps the same answers but becomes too sure of them (over-confident). Because the best checkpoint was chosen on validation accuracy, the model we tested was not the over-trained one; more signers in the training data, not more epochs, would help.

![Figure 9. Step 6: recogniser validation accuracy and training loss per epoch](results/figures/step06_fig1_training_v1.png)
*Figure 9. Training curves of the Step 6 sign recogniser.* **(a)** Validation top-1 accuracy (on the 2 validation signers) after each epoch, one line per seed: **blue** = rec_s0, **orange** = rec_s1, **green** = rec_s2. The **dotted vertical lines** mark the epoch where each seed was best (s2: 26, s0: 32, s1: 50); s2 and s0 were stopped early at 38 and 44 epochs, s1 ran all 60. **(b)** Training loss, falling from about 5 to about 1 (the three seeds lie on top of each other). Accuracy rises fast in the first 10 epochs and only slowly after that. — `results/figures/step06_fig1_training_v1.png`


#### 🎞 Slide 15: Results 5: training and validation curves
**Goal:** show that the translators did not overfit, and be honest that the recogniser did (to its training signers).

**On the slide**
- **Translator (Steps 4–5):** development BLEU rises and levels off, never falls → **no overfitting**
- Everyday style learned within **1 epoch**; formal domain not forgotten
- **Recogniser (Step 6):** accuracy flattens after ~10 epochs; validation loss (training log) lowest at **epoch 13**, then rises → overfits to the 16 training signers
- Checkpoints always chosen on validation data, **never on the test set**

**Figures:** three curves side by side.

![Figure 7. Step 4 training curves](results/figures/step04_fig3_training_curves_v2.png)
*Figure 7. Training curves of the Step 4 translators.* **(a)** BLEU on the ASLG development subset after each epoch; **(b)** training loss after each epoch. One line per seed: **orange-red** = Transformer from scratch, **blue** = BART-base (the LLM is not trained, so it has no curve). Development BLEU rises and then levels off; it never falls, so the models did not overfit. The loss stops near 1.5 because label smoothing keeps it from reaching zero. — `results/figures/step04_fig3_training_curves_v2.png`

![Figure 8. Step 5 development curves](results/figures/step05_fig2_dev_curves_v1.png)
*Figure 8. Development curves of the Step 5 translators.* **(a)** BLEU on the formal ASLG development subset, **(b)** BLEU on the everyday development set, after each epoch; one line per seed. **Blue** = BART (ASLG only), **pink** = + everyday (rules), **orange** = + everyday (rules + shuffle). In (a) all three reach about 88.5–89, so the everyday data did not make the model forget the formal domain. In (b) the two everyday models are already near their final level after epoch 1 and then stay flat, while blue stays low: no overfitting. — `results/figures/step05_fig2_dev_curves_v1.png`

![Figure 9. Step 6 recogniser training curves](results/figures/step06_fig1_training_v1.png)
*Figure 9. Training curves of the Step 6 sign recogniser.* **(a)** Validation top-1 accuracy (on the 2 validation signers) after each epoch, one line per seed: **blue** = rec_s0, **orange** = rec_s1, **green** = rec_s2. The **dotted vertical lines** mark the epoch where each seed was best (s2: 26, s0: 32, s1: 50); s2 and s0 were stopped early at 38 and 44 epochs, s1 ran all 60. **(b)** Training loss, falling from about 5 to about 1 (the three seeds lie on top of each other). Accuracy rises fast in the first 10 epochs and only slowly after that. — `results/figures/step06_fig1_training_v1.png`

**Say:** "Here are the training curves. For both translators, the development score rises and then stays flat; it
never drops, so they did not overfit, and the everyday style was learned in the first epoch. The recogniser is
different: its training loss keeps falling and its accuracy flattens, and the training log shows the validation loss is lowest around epoch 13 and then rises. It
overfits to the 16 people it was trained on. We always kept the checkpoint that was best on validation data, and
the real fix would be more signers, not more epochs."

**Design tip:** the three figures in one row (Step 4 | Step 5 | Step 6), each with a one-line verdict under it:
"no overfitting", "no overfitting", "overfits to training signers".

### 8.6 The model in the browser (Step 8.2)
`results/tables/step08_table1_bart_web_v1.md`, 1,890 test sentences:
- The browser library decodes greedily (one best word at a time) instead of 4-beam search: −0.42 BLEU-4 on LM
  input, not significant (p = 0.87).
- Browser full precision = PyTorch greedy, **100% identical**.
- **8-bit** model (218 MB, 63 ms per sentence) vs full precision: +0.24 BLEU-4 / −0.20 chrF, not significant.
  So the app uses the 8-bit model with no measurable quality loss.

> **Figure:** none needed; one sentence on the slide: "8-bit browser model = same quality, 4× smaller".

### 8.7 The live app (Step 8)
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


#### 🎞 Slide 16: Live demo
**Goal:** prove it works.

**On the slide**
- **glossflow.vercel.app**: runs fully in the browser, **no data leaves the device**
- BART shrunk to 8-bit: **4× smaller (218 MB), same quality**
- Browser code checked: **identical** results to our Python code
- First practice run: **17/18** signs right, **18/18** after the language model

**Video:** Jeem's demo, `media/glossflow_demo_jeem_v1.mp4` (embed it in the slide; on GitHub it is a link):
[▶ Jeem's demo video](media/glossflow_demo_jeem_v1.mp4)

**Say:** Play Jeem's video first (about one minute). Then: "Now live." Sign **HELLO MOM**, **PLEASE WAIT** and
**GIRL DRINK MILK** (they worked best in practice): Space before and after each sign, Enter at the end. If the
live demo fails (light, internet), say: "The video already showed it working," and move on.

**Design tip:** the video fills the slide; the four bullets in a narrow column. Before the presentation: open the
site once on the presentation laptop so the models are cached, check the light, and test the camera.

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


#### 🎞 Slide 17: Conclusion
**Goal:** the take-home message.

**On the slide**
- Everyday data closes the domain gap: **17.4 → 68.8** BLEU-4
- Shuffle training makes translation robust to **sign order**
- A simple n-gram language model fixes recognition mistakes: **+9 BLEU-4**, every run
- A working public app: in the browser, private by design

**Figure:** none.

**Say:** "Careful measurement found two problems that had not been measured before: everyday language and sign
order. And a simple, explainable NLP tool, an n-gram language model, fixed the biggest problem, recognition
mistakes, better than retraining the large model."

**Design tip:** four lines, large font, one icon each.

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


#### 🎞 Slide 18: Limitations and suggestions
**Goal:** honesty and future work.

**On the slide**

| Limitation | Suggestion |
|---|---|
| 250 signs, one at a time, with pauses | Continuous-signing data and models |
| Glosses lose facial grammar | Use face features beyond the lips |
| Test set checked by one hearing person | Check with Deaf signers |
| No "unknown sign" answer | Reject low-confidence signs |
| 68.8 is an in-domain upper bound | Real ASL gloss sequences |
| ASL only | Retrain for Bangla Sign Language |

**Figure:** none.

**Say:** "We are open about the limits: it is a helper for short everyday messages, not a replacement for
interpreters, and it should be tested with Deaf signers. The same pipeline could later be retrained for Bangla
Sign Language."

**Design tip:** two-column table; the Bangla Sign Language line last, as the hopeful ending.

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


#### 🎞 Slide 19: Use cases and benefit to society
**Goal:** who benefits, and how.

**On the slide**
- **Clinic:** HEAD OWIE → "My head hurts."
- **Shop:** order without guessing gestures
- **Home:** families with deaf children practise and talk
- **Learners:** check your own signing
- Free · runs on a normal laptop · no data leaves the device

**Figure:** use case diagram.

> 📌 **Add the use case diagram here.** (file: `results/figures/use_case_diagram_v1.png`)

**Say:** "The signer uses the app, the hearing person reads or hears the sentence, and testers can download logs.
The benefit is independence for short everyday tasks, at no cost, which matters most where interpreters are
rarest. Thank you."

**Design tip:** diagram on the left, the four use cases on the right; end with "Thank you" and the link.

---

## 13. Figure and table guide (what to use where)

### Figures to make (not from the notebooks)
| ID | What | Where |
|---|---|---|
| **A** | System diagram: offline training (Kaggle) → model files on Hugging Face → browser app (camera → MediaPipe → recogniser → LM → BART → text + speech). Text for it: ask Claude for "the system diagram text" (already given in chat) | Introduction, Method |
| **B** | Staircase flowchart of the app (INPUT → TRACKING → RECOGNISER → LANGUAGE MODEL → BART → OUTPUT) | Method / app slide |
| **C** | Use case diagram (Signer, Hearing person, Tester, Model host) | Use cases / app slide |
| **D** | App screenshots: start page, signs + sentence, Self-check 5/5 | Results 8.7 / demo |

### Figures from the notebooks (all in `results/figures/`)
| File | What it shows | Use in | Priority | Preview |
|---|---|---|---|---|
| `step04_fig1_domain_gap_v2.png` | BLEU-4 drop from ASLG to everyday, per system | Status / Results 8.1 | **Must** | <img src="results/figures/step04_fig1_domain_gap_v2.png" width="220"> |
| `step04_fig2_by_length_v2.png` | Everyday BLEU-4 by number of signs | Results 8.1 | Optional | <img src="results/figures/step04_fig2_by_length_v2.png" width="220"> |
| `step04_fig3_training_curves_v2.png` | Dev BLEU per epoch, training loss | Results 8.5 / Slide 15 | **Must** | <img src="results/figures/step04_fig3_training_curves_v2.png" width="220"> |
| `step05_fig1_everyday_v1.png` | Everyday BLEU-4, normal vs shuffled order, per system | Results 8.2 | **Must** | <img src="results/figures/step05_fig1_everyday_v1.png" width="220"> |
| `step05_fig2_dev_curves_v1.png` | ASLG and everyday dev BLEU per epoch | Results 8.5 / Slide 15 | **Must** | <img src="results/figures/step05_fig2_dev_curves_v1.png" width="220"> |
| `step06_fig1_training_v1.png` | Recogniser validation accuracy and training loss | Results 8.5 / Slide 15 | **Must** | <img src="results/figures/step06_fig1_training_v1.png" width="220"> |
| `step06_fig3_confusion_v1.png` | Confusion matrix: all 250 signs + zoom on the most-confused signs | Results 8.3 / Slide 12 | **Must** | <img src="results/figures/step06_fig3_confusion_v1.png" width="220"> |
| `step06_fig4_prf_v1.png` | Precision vs recall per sign, coloured by F1 | Results 8.3 / Slide 12 | **Must** | <img src="results/figures/step06_fig4_prf_v1.png" width="220"> |
| `step06_fig2_per_sign_v1.png` | Accuracy per sign | Results 8.3 | Recommended | <img src="results/figures/step06_fig2_per_sign_v1.png" width="220"> |
| `step07_fig1_lm_tuning_v2.png` | Dev sign error rate for each k and λ | Method 6.6 | Recommended | <img src="results/figures/step07_fig1_lm_tuning_v2.png" width="220"> |
| `step07_fig2_translation_v2.png` | BLEU/chrF: correct signs vs recogniser vs recogniser + LM | Results 8.4 | **Must** | <img src="results/figures/step07_fig2_translation_v2.png" width="220"> |

### Tables (all in `results/tables/`)
| File | Use in |
|---|---|
| `step04_table1_baselines_v2.md` | Results 8.1 (Table 1) |
| `step05_table1_v1.md`, `step05_table2_paired_v1.md` | Results 8.2 (Table 2, significance) |
| `step06_table1_accuracy_v1.md`, `step06_table2_demo_signs_v1.md`, `step06_table3_confusions_v1.md` | Results 8.3 |
| `step06_table4_prf_v1.md`, `step06_table5_prf_signs_v1.md`, `results/figures/step06_prf_per_sign_v1.csv` | Results 8.3 (Tables 3b, 3c; all 250 signs) |
| `step07_table1_signs_v2.md`, `step07_table1b_perplexity_v2.md` | Results 8.4 (Table 4, perplexity) |
| `step07_table2_translation_test_v2.md`, `step07_table3_paired_v2.md` | Results 8.4 (Table 5, significance) |
| `step07_table4_examples_v2.md` | Results 8.4 (Table 6, examples) — **best for slides** |
| `step08_table1_bart_web_v1.md` | Results 8.6 |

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
├── GlossFlow_Report_v14.md     ← this file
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


#### 🎞 Backup slide: How this project connects to NLP (show if asked)
| Course topic | In our project |
|---|---|
| Tokenization | BART's subword tokenizer; browser tokenizer checked identical |
| Lemmatization, POS tagging, parsing | spaCy rules that make glosses |
| Word sense disambiguation | 24% of rule glosses wrong, mostly word senses |
| n-gram LM, smoothing, perplexity | Kneser-Ney LM of sign sequences; perplexity 251 → 32.2 |
| Viterbi decoding | Best sign sequence from the top-10 candidates |
| Transformers, pretrained LMs | BART fine-tuning (+8.8 BLEU-4 over scratch) |
| LLMs, few-shot prompting | Qwen2.5 baseline with 8 examples |
| Evaluation of generated text | BLEU, chrF, ROUGE-L, METEOR, bootstrap tests |

**Say:** "Almost every course topic appears in the project as something we built or measured."

---

## Appendix A: Q&A preparation for the presentation
| Likely question | Answer |
|---|---|
| Why not BERT? | BERT can't generate sentences; translation needs an encoder-decoder. BART's encoder is BERT-like. |
| Why is the app's model not the 68.8 one? | The app uses the shuffle-trained model (57.2 in English order, 53.4 shuffled), because real signers don't always use English order. |
| Is 68.8 BLEU real-world accuracy? | No, an in-domain upper bound: training and test sentences share source and rules. |
| Can you compare with published ASLG scores? | Not directly: we used our own leakage-free split. |
| Does MediaPipe work for this? | Yes: the training data itself was made with MediaPipe, and the live app uses it. |
| Does it work on phones? | Not tested yet; possible in principle (it's a web page), but memory may be a limit. |
| Why a 2-gram and not a 3-gram LM? | Chosen on the dev set by sign error rate. The 3-gram had slightly lower perplexity (30.8 vs 32.2) but did not give fewer sign errors. |
| What are precision, recall and F1? | Macro precision 65.7%, recall 64.0%, F1 63.6% (3 seeds); per-sign values and the confusion matrix are on Slide 12. |
| What about continuous signing? | Out of scope: our recogniser learned isolated signs; that needs different data and models. |
| Why did noise training not help? | Once the LM corrects the signs, BART sees fewer mistakes; and noisy training data costs quality on correct input. |

---

## Appendix B: Viva questions: metrics and datasets
Short, exact answers for the oral exam. Every number comes from our measured results.

### B.1 How are precision, recall and F1 calculated?
We start from the **confusion matrix** (Figure 10): one row per **true** sign, one column per **predicted** sign. Cell (i, j) counts the
test clips of sign i that the model called sign j. For one sign, say CAT:

| Term | Meaning | Where in the matrix |
|---|---|---|
| **TP** (true positives) | CAT clips the model called CAT | the diagonal cell (CAT, CAT) |
| **FN** (false negatives) | CAT clips the model called something else | the rest of the CAT **row** |
| **FP** (false positives) | other signs the model wrongly called CAT | the rest of the CAT **column** |

- **Precision** = TP / (TP + FP): *when the model says CAT, how often is it really CAT?*
- **Recall** = TP / (TP + FN): *of all real CAT clips, how many did the model find?*
- **F1** = 2 × Precision × Recall / (Precision + Recall): the **harmonic mean** of the two. It is high only when **both** are high: a model
  that says CAT for everything has recall 100% but very low precision, and its F1 stays low.

**Worked example from our release model (rec_s1, 3 unseen test signers):**
- There are **56** CAT test clips. The model got **19** right → TP = 19. The other **37** were wrong → FN = 37 (**32** of them were called KITTY).
- The model said "CAT" **45** times in total; 19 were right, so **26** were other signs → FP = 26.
- Precision = 19 / 45 = **42.2%**; Recall = 19 / 56 = **33.9%**; F1 = 2 × 0.422 × 0.339 / (0.422 + 0.339) = **37.6%**.

**From one sign to all 250 signs:**
- **Macro average** = the plain mean over the 250 signs (every sign counts equally). Ours: precision 65.73%, recall 63.99%, F1 63.60%
  (mean of 3 seeds).
- **Weighted average** = each sign weighted by its number of test clips (its "support").
- **Top-1 accuracy** = all correct clips / all clips = sum of the diagonal / 13,088. Weighted recall is always equal to accuracy
  (64.33%), because weighting each sign's recall by its clips just counts all correct clips once.
- **Top-5 accuracy** = the right sign is among the model's 5 best guesses (83.33%).
- We report the mean ± standard deviation over **3 training seeds**, so the result does not depend on one lucky run.

### B.2 The other metrics, in one line each
| Metric | How it is calculated | Used for |
|---|---|---|
| **BLEU-n** | Share of the output's 1- to n-word groups that also appear in the reference sentence, combined as a geometric mean, with a penalty if the output is too short. BLEU-4 uses groups of up to 4 words | Sentences |
| **chrF** | Like BLEU but on groups of characters (up to 6), combining precision and recall (F-score); gives partial credit for *drink* vs *drinks* | Sentences |
| **ROUGE-L** | Length of the longest common word sequence between output and reference, as an F-score | Sentences |
| **METEOR** | Word matching that also accepts the same stem or a synonym, with a penalty for wrong word order | Sentences |
| **Sign error rate** | (substituted + deleted + inserted signs) / number of signs in the correct sentence: the edit distance, like word error rate in speech | Recogniser + LM |
| **Perplexity** | 2 to the power of the average negative log2 probability the LM gives each sign of new sentences; lower = the LM is less surprised | Language model |
| **Paired bootstrap test** | Resample the test sentences 1,000 times with replacement, compare two systems on each sample; p = share of samples where the "better" system is not better | Significance |
| **Cohen's kappa** | (observed agreement − agreement expected by chance) / (1 − chance agreement); used for Saika's repeated labels (0.687) | Labelling consistency |

### B.3 Which datasets, under what conditions, and how did we clean them?

**1. ASLG-PC12 (gloss ↔ English), used to train and test the translator**
- **What:** 87,710 ASL gloss–English sentence pairs (Othman & Jemni, 2012), downloaded from Hugging Face (`achrafothman/aslg_pc12`).
  Licence CC BY-NC 4.0 (non-commercial).
- **Conditions:** the glosses were **made by rules** from English **European Parliament** text, not written by Deaf signers. So the
  language is formal ("commission", "treaty"), sentences are long (about 14 words), 92.3% of rows contain gloss prefixes like `DESC-`
  and `X-`, and the English side is lower-cased with spaces around punctuation.
- **Cleaning:**
  1. Removed line breaks, extra spaces and empty rows (0 empty rows found).
  2. Removed an invisible byte-order-mark character at the start of the file.
  3. Removed **6,618 exact duplicate pairs** (7.5%) → **81,092 pairs**.
  4. Removed the `DESC-` / `X-` prefixes from the glosses (as Yin & Read 2020 do), because everyday glosses have none.
  5. Lower-cased glosses for BART (its tokenizer splits upper-case words into many pieces).
  6. Normalised the English the same way for training and for scoring, so BLEU is fair.
- **Split:** **by gloss** (seed 42), so the same gloss never appears in two splits: 76,085 train / 2,006 dev / 3,001 test. A random
  split would have put repeated sentences in both training and test.

**2. Google ASL Signs / PopSign ASL v1.0, used to train and test the sign recogniser**
- **What:** the Kaggle "Isolated Sign Language Recognition" data: **94,477 clips of 250 signs by 21 Deaf signers**. Licence CC BY 4.0.
- **Conditions:** recorded on **phone selfie cameras** inside a game app, in everyday places, **one sign per clip** (isolated signs, no
  sentences). The data has **no video**, only the **543 MediaPipe Holistic points** per frame (face, body, both hands; x, y, z). Points are
  missing when MediaPipe did not find a hand.
- **Cleaning / preparation:**
  1. Read all 94,477 clips (0 read errors).
  2. Kept **95 of the 543 points**: both hands (21 + 21), 13 upper-body points, 40 lip points; only **x and y** (the depth value is
     noisy, and a webcam is 2-D anyway).
  3. Kept missing points as "missing" (the model ignores them) instead of guessing them.
  4. Shortened long clips by taking frames evenly (to at most 64 frames for the model).
  5. Normalised positions and scale **inside the model**, so the app cannot prepare data differently from training.
- **Split:** **by signer** (seed 42): 16 signers for training, 2 for validation, **3 only for testing** (13,088 test clips). A clip
  split would put the same person in training and test and overstate accuracy on new users.
- **Augmentation (training only):** speed 0.8–1.25×, left-right flip (p = 0.5), rotation ±15°, scale 0.85–1.15, shear ±0.1.

**3. Tatoeba, the source of our everyday sentences**
- **What:** 2,041,097 English sentences written by volunteers. Licence CC BY 2.0 FR.
- **Conditions:** everyday language, short (about 8 words), but plain English: it has no glosses.
- **Cleaning and filtering:**
  1. Kept sentences of 3–8 words, plain letters only (no digits or quotes), duplicates removed, and every word either has one of the
     250 signs or is a small function word (*the, is, to*) → **29,635 sentences**.
  2. Parsed them with spaCy (base forms, parts of speech, sentence structure) and turned each into a gloss with grammar rules.
  3. Strict rules rejected sentences whose meaning would be lost: a pronoun with no sign (17,311), a meaning word with no sign (3,973),
     another word with no sign (390), names (11). Kept sentences with 2–6 signs and removed glosses shared by several sentences
     → **3,474 pairs**.

**4. Our everyday test set (built in Step 3)**
- 400 of the 3,474 pairs were **checked by hand by Saika** on a click-to-label page; 40 hidden repeats measured her consistency
  (85% same answer, kappa 0.687).
- Result: 69.0% OK, **24.0% gloss wrong**, 7.0% bad sentence. Only pairs marked OK (both times, if repeated) were kept: **270 pairs**.
- **Condition:** checked by one hearing person, not by Deaf signers (stated as a limitation).

**5. Our everyday training pool**
- The other 2,774 pairs (+ 300 for development), **not** hand-checked. All 400 checked sentences were removed from it, so no test
  sentence can leak into training. From the hand check, we expect about a quarter of these glosses to be wrong; training still worked
  (everyday BLEU-4 17.4 → 68.8).

### B.4 Why did we split the data this way?
To avoid **data leakage**: the test must contain only things the model has never seen. ASLG-PC12 repeats sentences, so we split by
gloss; the same signer appears in many clips, so we split by signer; and the hand-checked test sentences were removed from the everyday
training pool. Settings were always chosen on development or validation data, and each test set was used once at the end.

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
