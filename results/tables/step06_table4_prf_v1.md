# Step 6, Table 4: precision, recall and F1 on the 3 unseen test signers (v1)

Computed from the saved test confusion matrices (`results/step06/rec_s*_test_confusion_v1.npy`). **Macro** = every sign counts equally; **weighted** = signs weighted by their number of test clips (weighted recall = accuracy).

| Run | Clips | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 | Top-1 accuracy |
|---|---|---|---|---|---|---|---|---|
| rec_s0 | 13088 | 65.36 | 63.36 | 62.91 | 65.88 | 63.68 | 63.33 | 63.68 |
| rec_s1 (release) | 13088 | 66.56 | 65.34 | 65.02 | 67.14 | 65.69 | 65.48 | 65.69 |
| rec_s2 | 13088 | 65.27 | 63.28 | 62.86 | 65.67 | 63.63 | 63.22 | 63.63 |
| **mean ± std** | | **65.73 ± 0.72** | **63.99 ± 1.17** | **63.60 ± 1.23** | **66.23 ± 0.79** | **64.33 ± 1.17** | **64.01 ± 1.28** | **64.33 ± 1.17** |
