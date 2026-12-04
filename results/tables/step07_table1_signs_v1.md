| Measure | Value |
|---|---|
| Recognizer (release rec_s1) test top-1 / top-5, all clips | 65.69 / 82.89 (Step 6 reported 65.69; reproduced: True) |
| Everyday test lattices (270 sentences × 3 draws, test signers) | 810 |
| Correct sign within top-1 / 3 / 5 / 10 | 64.36 / 78.91 / 81.84 / 85.81 % |
| LM chosen on dev (validation signers) | 2-gram, k = 10, λ = 1.0 (dev SER 37.35 → 27.432) |
| **Sign error rate, test: top-1 → LM** | **35.65 → 25.1 %** |
| Sentences with every sign right: top-1 → LM | 23.46 → 36.05 % |
| Signs fixed / broken by the LM (sum of draws) | 361 / 37 |
| Noisy training pool: sign error rate (validation signers) | 39.46 % |
