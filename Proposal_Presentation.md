# Project Proposal: From Signs to Sentences

**Robust, Everyday Gloss-to-English Translation for an American Sign Language (ASL) Recognition Pipeline**

CSE4465 Natural Language Processing, Section 2, Fall 2026, ULAB
Course teacher: Raihan Kibria

> **Note for the slide makers:** each `##` section below is about one slide (two at most). Every number in this file comes from a paper or official source listed under **References** at the end. Please don't add numbers that aren't in the sources. This is a proposal, so there are **no results yet**. We only say what we will measure.

---

## 1. Introduction: What is this project?

- Deaf people who use sign language often can't communicate easily with hearing people who don't know it.
- Our system goes from **sign → word → sentence**:
  1. A camera watches a person sign, one sign at a time.
  2. A model recognizes each sign as a word, written as a **gloss**, for example `DOG DRINK WATER`.
  3. An **NLP model** turns the glosses into a correct English sentence, for example *"The dog is drinking water."*
  4. *(Bonus)* The sentence is read aloud with text-to-speech.
- **Our focus is step 3**, the language part. Making a correct, natural sentence from a list of sign words is an NLP problem.

**Explanation:**
Think of the system as a chain of three helpers. The first helper is the **camera**: it doesn't understand anything, it just tracks where the hands, fingers and body are in each video frame. The second helper is the **sign recognizer**: it looks at those hand movements and decides which sign it is, for example "this movement means WATER". The third helper is the **language model**: it receives the list of recognized signs and writes them as a proper sentence. Steps 1 and 2 are computer vision. Step 3 is pure NLP, and that's where most of our work and our contribution will be.

**What is a gloss?** A gloss is a written label for each sign, in the order it is signed. Sign languages have their own grammar. They often drop small words (*to, the, is*) and use base word forms (*drink*, not *drinking*), so the glosses are not a proper English sentence yet.

| Glosses (what the signer signs) | English sentence (what we produce) |
|---|---|
| `DOG DRINK WATER` | The dog is drinking water. |
| `MOM GO STORE` | Mom is going to the store. |

*(Illustrative examples, not taken from a dataset. Every sign in them is one of the 250 signs our recognizer will know.)*

**Explanation:**
A gloss is like writing down the signs word by word, without fixing the grammar. It's similar to a word-by-word translation from Bangla to English that sounds strange, like "I rice eat". The meaning is there, but it isn't proper English. Our NLP model must learn to add the missing small words (*to, the, is*), fix the verb forms (*go → is going*), and sometimes change the word order. So this is really a translation problem from "gloss language" to English, which is why it belongs in an NLP course.

---

## 2. Why is this important?

- **More than 70 million deaf people** live worldwide, and **more than 80% of them live in developing countries** like Bangladesh. *(UN)*
- There are **more than 300 different sign languages** worldwide. *(UN)*
- The WHO estimates about **430 million people** have hearing loss of some degree. *(WHO estimate, cited by WFD)*
- Human sign language interpreters are few and expensive, and they aren't available in everyday places like shops, clinics or offices.
- Most hearing people don't know any sign language, so a deaf person often depends on writing notes or on a family member to communicate.
- A tool that turns signs into spoken or written sentences can help in everyday situations where no interpreter is available.

**Explanation:**
The 70 million figure counts deaf people who use sign language as their main way of communicating. The 430 million figure is bigger because it includes anyone with any hearing loss, including people who don't sign. The key point for us is that **most deaf people live in developing countries**, where interpreters are even harder to find and to afford. Writing notes doesn't always work either, because many deaf people learn sign language as their first language and the written language as a second one. So a cheap tool that runs on a laptop could make a real difference in daily life.

---

## 3. Status of current techniques: Does this already exist?

**Partly. The building blocks exist, but there are clear open problems.**

- **Two common designs** for sign language translation:
  - *End-to-end:* video goes straight to a sentence.
  - *Cascaded (two steps):* video → glosses → sentence. In a well-known study, the cascaded design scored much higher than end-to-end (**18.13 vs 9.58 BLEU**). *(Camgoz et al., CVPR 2018, as reported by Zhang & Duh 2021)*
- **Gloss → sentence** (our focus) has been studied with Transformer models and, more recently, with large **pretrained language models**:
  - Chen & Wang (2026, *IEEE Access*), our **base paper**, showed that a pretrained model (mBART) improves gloss-to-text by **+9.47 BLEU** on the ASL benchmark ASLG-PC12 over a small Transformer trained from scratch.
- **Full ASL video → sentence** is still very hard: even with **984 hours** of training video, the best reported How2Sign score was only **12.39 BLEU**. *(YouTube-ASL, NeurIPS 2023)*

**Explanation:**
There are two ways to build such a system. The **end-to-end** way trains one big model to go from video straight to a sentence. It sounds simpler, but it needs an enormous amount of video data. The **cascaded** way splits the job into two smaller jobs: first recognize the signs, then translate them. Splitting the job worked much better in the well-known study above, and it's the design we follow.

**BLEU** is the standard score for translation: it measures how many words in the model's sentence match a correct reference sentence, from 0 to 100, where higher is better. The YouTube-ASL result shows why full video-to-sentence is still so hard: even with almost 1,000 hours of video, the score was only about 12 out of 100. That's why we use the two-step design with a fixed vocabulary of signs, which is realistic for one semester.

A **pretrained language model** is a model that has already read huge amounts of normal text before we train it on our task, so it already "knows" English grammar. Our base paper showed that starting from such a model gives much better sentences than training a model from zero.

### Open problems we target (the "gap")

1. **Robustness to recognition mistakes.** In a real system, the sign recognizer sometimes gets a sign wrong. Our base paper found that its pretrained model **lost more quality** than a simple model when the glosses came from a real recognizer (**−1.01 BLEU vs −0.36 BLEU**). The authors write that *"future work should focus on robustness-oriented fine-tuning strategies"*. That is our gap.
2. **Domain mismatch.** The standard ASL benchmark (ASLG-PC12) was created by **rules from formal written English text**, not from everyday conversation. A model trained on it may struggle with everyday sentences like *"I want water."*

**Explanation:**
**Problem 1:** most research tests the language model with *perfect* glosses, typed by humans. In a real system, the glosses come from the sign recognizer, which sometimes makes mistakes, for example recognizing WATER as WAIT. The base paper tested this and found that its strong pretrained model was actually **more** sensitive to these mistakes than a simple model. The authors themselves say this should be fixed in future work, so we are directly continuing their work. "Robust" means the model still gives a sensible sentence even when some input signs are wrong.

**Problem 2:** a model learns the style of the data it's trained on. ASLG-PC12 was made from formal written text, but a deaf person at a shop or a clinic uses short, simple, everyday sentences. This difference between the training data and the real use is called a **domain mismatch**, and we will measure it and try to reduce it.

---

## 4. Techniques tried in earlier work (overview)

*(High level only. Our own method will be presented later.)*

| Technique | What it does | Source |
|---|---|---|
| Transformer models | Standard neural translation model for glosses → text | Yin & Read, COLING 2020 |
| Pretrained language models (mBART, mT5) | Start from a model that already knows the language, then fine-tune | Chen & Wang, IEEE Access 2026 |
| Rule-based data augmentation | Create extra gloss–sentence pairs from normal English with grammar rules; gained up to **+3.14 BLEU** for ASL → English | Moryossef et al., 2021 |
| Low-resource translation tricks | Back-translation, tuning model settings for small data | Zhang & Duh, 2021 |
| Keypoint-based sign recognition | Track hand and body points with MediaPipe, then classify the sign | PopSign ASL, NeurIPS 2023 |

**Explanation:**
- **Transformer:** the model architecture behind modern translation tools. It uses "attention" to decide which input words matter most for each output word.
- **Fine-tuning:** taking a model that is already trained on general text and training it a little more on our specific task, like a person who already knows English and then learns a new job.
- **Data augmentation:** sign language data is small, so researchers create extra training examples automatically. For example, they take a normal English sentence and turn it into a gloss with simple rules (remove *the, is, to*, use base word forms). The model then has more examples to learn from.
- **Back-translation:** using a model that translates in the opposite direction (English → gloss) to create extra training pairs.
- **Keypoints:** instead of the full video, the system only keeps the positions of important points on the hands, face and body. This is much lighter, so it can run on a normal laptop.

---

## 5. Datasets

All datasets are public and free to download for research.

### Dataset 1: ASLG-PC12 (gloss ↔ English sentences)
- **87,710** pairs of ASL glosses and English sentences.
- Glosses were **generated by rules** from English text, not written by signers.
- Used to train the **gloss → sentence** NLP model.
- License: CC BY-NC 4.0 (non-commercial use).
- Example from the dataset: `WRITE STATEMENT AND DESC-ORAL QUESTION TABLE SEE MINUTE` → *"written statements and oral questions tabling see minutes"*.

**Explanation:**
Each example in this dataset is a pair: a gloss and the correct English sentence. The model learns from these pairs, the same way a student learns translation from many example translations. The example above shows the formal, written style of this dataset, which is exactly why we worry about everyday language (Problem 2).

### Dataset 2: Google ASL Signs / PopSign ASL (sign recognition)
- **250** everyday ASL signs, recorded on **smartphone selfie cameras**.
- The full PopSign collection has over **210,000 examples** from **47 consenting Deaf adult signers** whose primary language is ASL.
- The Kaggle version we use has **94,481** sign recordings with hand and body **keypoints already extracted** (MediaPipe).
- Used to train the **sign recognizer** (camera → gloss).

**Explanation:**
This dataset teaches the system what each of the 250 signs looks like. It was recorded on phone selfie cameras, which is similar to a laptop webcam or a phone camera. Our own cameras and rooms will still differ from the recordings, so we will test the system on our own videos instead of assuming it works. The signers were Deaf people who use ASL as their main language and gave consent, which is important ethically. The hand and body points are already tracked, so we don't need to process the raw videos ourselves.

### Dataset 3: Everyday test set (we build it)
- Simple everyday English sentences (from the open **Tatoeba** sentence collection) that use only the 250 sign words.
- Converted into glosses with grammar rules, then **checked by hand** by our team.
- Used to test how well the system handles **everyday language**.

**Explanation:**
No existing dataset tests everyday gloss-to-English translation with this vocabulary, so we create a small one. Tatoeba is a free, open collection of simple sentences written by volunteers. We keep only the sentences whose words match our 250 signs, turn them into glosses, and check them by hand.

---

## 6. Evaluation metrics

We will judge everything by **measured numbers**, not by a few examples that look right.

### For the NLP part (gloss → sentence)
| Metric | What it measures (plain words) |
|---|---|
| **BLEU-1 to BLEU-4** | How many words and word groups (1 to 4 words long) match the correct sentence |
| **chrF** | Matching at the character level; fairer when word endings differ (*drink* vs *drinks*) |
| **ROUGE-L** | The longest shared word sequence; checks sentence structure |
| **METEOR** | Matching that also accepts word stems and synonyms |

**Explanation with an example:**
Correct sentence: *"I want to drink water."* Model output: *"I want drink water."*
- **BLEU-1** checks single words: 4 of the 4 output words appear in the correct sentence, so it scores high.
- **BLEU-4** checks groups of 4 words in a row: "I want to drink" is missing from the output, so it scores lower. This is how BLEU catches missing words and wrong order.
- **chrF** compares letters instead of whole words, so *drinks* vs *drink* still gets partial credit.
- **ROUGE-L** finds the longest sequence of words that appears in both sentences in the same order ("I want … drink water"), which shows whether the overall structure is right.
- **METEOR** also gives credit for synonyms and different word forms, so it is closer to how a human would judge.

We use several metrics because each one sees a different kind of error. If a model is better on all of them, we can trust the improvement.

### For the sign recognizer
| Metric | What it measures |
|---|---|
| **Accuracy** | % of signs recognized correctly |
| **Macro F1-score** | Accuracy that treats rare and common signs equally |
| **Confusion matrix** | Which signs get mixed up with which |

**Explanation:**
Accuracy alone can be misleading. If some signs appear much more often than others, a model could do well on common signs and badly on rare ones and still get a high accuracy. **Macro F1** gives every sign the same weight, so it catches this. The **confusion matrix** is a table that shows, for every sign, which other signs it was mistaken for. We'll also use it later to create realistic mistakes when testing robustness.

### For robustness
- **Score drop:** how much BLEU and chrF fall when the glosses contain recognition mistakes, compared with perfect glosses. A smaller drop means a more robust model.

**Fair testing:** the recognizer is tested on **signers it never saw in training**, and every model is trained several times with different random seeds so one lucky run can't fool us.

**Explanation:**
Testing on new signers matters because everyone signs a little differently. If we tested on the same people the model trained on, the score would look better than it really is. Training several times with different random starting points shows whether an improvement is real or just luck.

---

## 7. How this project connects to NLP (CSE4465 topics)

| Course topic | Where it appears in our project |
|---|---|
| Regular expressions, tokenization | Cleaning gloss text; subword tokenization of the language model |
| Text preprocessing and parsing | Lemmatization, part-of-speech tagging and parsing to create glosses from English |
| Probability and language models | An n-gram language model that picks the most likely sign sequence |
| Text classification, machine learning | The sign recognizer is a 250-class classifier |
| Sequence learning, deep learning | Transformer sequence-to-sequence translation with attention |
| Large language models | Fine-tuning a pretrained language model; comparing with a small LLM |
| Vision-language models | The full pipeline joins computer vision (camera) and language (sentence) |
| Speech processing | Text-to-speech output of the final sentence |
| Ethics in NLP | Consent, bias, limits of glosses, safe use (see section 10) |

**Explanation of the less obvious ones:**
- **Tokenization:** splitting text into pieces the model can read. Modern models split rare words into smaller parts (subwords), for example "toothbrush" → "tooth" + "brush".
- **Lemmatization and POS tagging:** finding the base form of a word (*drinking → drink*) and its type (noun, verb, adjective). We use these to turn English sentences into glosses.
- **n-gram language model:** a probability model that knows which words usually follow each other. If the recognizer is unsure whether a sign was WATER or WAIT, the language model knows "DRINK WATER" is much more likely than "DRINK WAIT" and picks the right one.
- **Sequence-to-sequence:** a model that reads one sequence (the glosses) and writes another sequence (the sentence).
- **Vision-language:** any system that connects images or video with language, like ours.

---

## 8. Use-case scenarios

1. **At a clinic or pharmacy:** a deaf patient signs *"HEAD OWIE"* (OWIE, a child's word for "it hurts", is one of the 250 signs), and the screen shows and speaks *"My head hurts."* to the staff.
2. **At a shop:** a deaf customer signs what they want, and the shopkeeper sees a clear sentence instead of guessing from gestures.
3. **At home and school:** **95% of deaf children are born to hearing parents** *(Moores 2000, cited in the PopSign paper)*. The PopSign signs were chosen from early-childhood vocabulary to help families learn signs, so the tool can support everyday family communication.
4. **For learners:** hearing people learning ASL can sign and check whether the system understood them.

**Explanation:**
All of these are short, everyday situations where an interpreter is usually not there, which is exactly what our system is designed for. It isn't meant for long conversations or legal and medical decisions. The family use case is especially meaningful: since almost all deaf children have hearing parents, many families struggle to communicate, and the 250 signs in our dataset were chosen from the first words children learn.

---

## 9. Benefit to society

- **Independence:** deaf people can communicate in everyday places without waiting for an interpreter or a family member.
- **Inclusion:** it lowers the barrier between deaf and hearing people in shops, clinics, schools and offices.
- **Low cost:** the system runs on a **normal laptop with a webcam**, inside the web browser, with no expensive hardware, which matters because most deaf people live in developing countries.
- **Reusable for other sign languages:** the same pipeline could later be applied to **Bangla Sign Language** once suitable sentence-level data becomes available.

**Explanation:**
The biggest benefit is independence: a deaf person can handle a simple everyday task alone. Because it only needs a laptop and a webcam, it's affordable in countries like Bangladesh. And the method isn't tied to ASL. Once enough Bangla Sign Language sentence data exists, the same three-step pipeline can be retrained for our own community.

---

## 10. Ethics and limitations (honest)

- **Not a replacement for human interpreters:** it's a helper for short everyday messages.
- **Small vocabulary:** only 250 signs, mostly one-handed (the dataset focuses on one-handed signs), so sentences will be simple. There is no sign for *I* or *you* among them, and a sign outside the 250 will always be mistaken for one of them.
- **Signs one at a time:** the user pauses between signs; natural, flowing signing is out of scope.
- **Glosses ≠ real sign language:** glosses lose facial expressions and other parts of signing.
- **Test sentences checked by our team, not by Deaf signers.** We will say this clearly in the report.
- **Data consent:** we use PopSign, which was recorded by consenting Deaf signers, and we respect the non-commercial licenses.
- **Risk of over-trust:** a wrong translation could cause misunderstandings, so the screen shows the recognized signs as well as the sentence.

**Explanation:**
Being honest about limits is part of using AI responsibly, which is the topic of the Ethics lecture. In real sign language, facial expressions and body movement also carry meaning, for example raised eyebrows can turn a sentence into a question, and a gloss loses that information. Showing the recognized signs next to the sentence lets the user see when the system got something wrong, instead of blindly trusting it.

---

## 11. Conclusion

- We propose a **sign → gloss → sentence** system for ASL, with the main contribution on the **NLP side**.
- We target two open problems:
  1. making gloss-to-text translation **robust to recognition mistakes**, an open problem stated by our base paper (Chen & Wang, IEEE Access 2026), and
  2. making it work on **everyday language**, not just formal text.
- We will use **public datasets** (ASLG-PC12, Google ASL Signs / PopSign) and **standard NLP metrics** (BLEU, chrF, ROUGE-L, METEOR).
- The final demo: a person signs in front of a laptop camera, and the system shows and speaks an English sentence. We plan to publish it as a free web page that runs entirely in the browser, so no video ever leaves the user's device.

**Explanation:**
In one sentence: we're building a system that turns everyday ASL signs into correct English sentences, and we're improving the language part where a recent published paper says more work is needed. Everything is measured with standard numbers, and the result is shown in a live demo.

---

## References

1. S. Chen and Y. Wang, "Improving Sign Language-Gloss Translations With Pretrained Models," *IEEE Access*, vol. 14, pp. 39461–39470, 2026. DOI: 10.1109/ACCESS.2026.3665295 **(base paper)**
2. A. Núñez-Marcos, O. Perez-de-Viñaspre, and G. Labaka, "A survey on Sign Language machine translation," *Expert Systems with Applications*, vol. 213, 2023.
3. K. Yin and J. Read, "Better Sign Language Translation with STMC-Transformer," *COLING*, 2020.
4. A. Moryossef, K. Yin, G. Neubig, and Y. Goldberg, "Data Augmentation for Sign Language Gloss Translation," *AT4SSL Workshop*, 2021.
5. X. Zhang and K. Duh, "Approaching Sign Language Gloss Translation as a Low-Resource Machine Translation Task," *AT4SSL Workshop*, 2021.
6. N. C. Camgoz, S. Hadfield, O. Koller, H. Ney, and R. Bowden, "Neural Sign Language Translation," *CVPR*, 2018.
7. A. Othman and M. Jemni, "English-ASL Gloss Parallel Corpus 2012: ASLG-PC12," *LREC Workshop on Sign Languages*, 2012.
8. T. Starner et al., "PopSign ASL v1.0: An Isolated American Sign Language Dataset Collected via Smartphones," *NeurIPS Datasets and Benchmarks*, 2023.
9. D. Uthus, G. Tanzer, and M. Georg, "YouTube-ASL: A Large-Scale, Open-Domain American Sign Language-English Parallel Corpus," *NeurIPS Datasets and Benchmarks*, 2023.
10. United Nations, "International Day of Sign Languages." https://www.un.org/observances/sign-languages-day
11. World Federation of the Deaf, "Frequently Asked Questions." https://wfdeaf.org/contact/faqs/
