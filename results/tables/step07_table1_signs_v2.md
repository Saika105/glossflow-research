| Measure | Value |
|---|---|
| Recognizer (release rec_s1) test top-1 / top-5 | 65.69 / 82.89 (Step 6: 65.69; reproduced: True) |
| Correct sign within top-1 / 3 / 5 / 10 (test lattices) | 64.36 / 78.91 / 81.84 / 85.81 % |
| LM chosen on dev | 2-gram, D = ney, k = 10, λ = 1.0 (dev SER 37.35 → 27.335) |
| Best on dev with D = 0.75 | 2-gram, k = 10, λ = 1.0: dev SER 27.432 |
| Best on dev with D = ney | 2-gram, k = 10, λ = 1.0: dev SER 27.335 |
| **Sign error rate, test: top-1 → LM** | **35.65 → 24.9 %** |
| Sentences with every sign right: top-1 → LM | 23.46 → 36.3 % |
| Signs fixed / broken by the LM (3 draws) | 370 / 40 |
