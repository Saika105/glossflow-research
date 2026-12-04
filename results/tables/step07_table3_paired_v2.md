| Comparison (test) | Seed | Δ BLEU-4 | p | Δ chrF | p |
|---|---|---|---|---|---|
| BART all clean (Step 5) + Top-k + n-gram LM vs BART all clean (Step 5) + Recognizer top-1 | 0 | +8.64 | 0.000 | +7.87 | 0.000 |
| BART all clean (Step 5) + Top-k + n-gram LM vs BART all clean (Step 5) + Recognizer top-1 | 1 | +9.80 | 0.000 | +8.62 | 0.000 |
| BART all clean (Step 5) + Top-k + n-gram LM vs BART all clean (Step 5) + Recognizer top-1 | 2 | +9.39 | 0.000 | +8.49 | 0.000 |
| BART all noisy (Step 7 v1) + Recognizer top-1 vs BART all clean (Step 5) + Recognizer top-1 | 0 | +4.06 | 0.000 | +0.51 | 0.248 |
| BART all noisy (Step 7 v1) + Recognizer top-1 vs BART all clean (Step 5) + Recognizer top-1 | 1 | +3.33 | 0.000 | -0.36 | 0.665 |
| BART all noisy (Step 7 v1) + Recognizer top-1 vs BART all clean (Step 5) + Recognizer top-1 | 2 | +2.13 | 0.021 | -0.66 | 0.798 |
| BART clean + noisy (v2) + Recognizer top-1 vs BART all clean (Step 5) + Recognizer top-1 | 0 | +3.45 | 0.000 | +1.03 | 0.060 |
| BART clean + noisy (v2) + Recognizer top-1 vs BART all clean (Step 5) + Recognizer top-1 | 1 | +2.12 | 0.004 | -0.68 | 0.815 |
| BART clean + noisy (v2) + Recognizer top-1 vs BART all clean (Step 5) + Recognizer top-1 | 2 | +2.34 | 0.008 | -0.31 | 0.667 |
| BART all noisy (Step 7 v1) + Top-k + n-gram LM vs BART all clean (Step 5) + Top-k + n-gram LM | 0 | +2.29 | 0.010 | -0.58 | 0.784 |
| BART all noisy (Step 7 v1) + Top-k + n-gram LM vs BART all clean (Step 5) + Top-k + n-gram LM | 1 | +0.52 | 0.293 | -2.52 | 1.000 |
| BART all noisy (Step 7 v1) + Top-k + n-gram LM vs BART all clean (Step 5) + Top-k + n-gram LM | 2 | -0.22 | 0.609 | -2.32 | 1.000 |
| BART clean + noisy (v2) + Top-k + n-gram LM vs BART all clean (Step 5) + Top-k + n-gram LM | 0 | +2.40 | 0.000 | +0.24 | 0.368 |
| BART clean + noisy (v2) + Top-k + n-gram LM vs BART all clean (Step 5) + Top-k + n-gram LM | 1 | +0.21 | 0.400 | -2.05 | 0.999 |
| BART clean + noisy (v2) + Top-k + n-gram LM vs BART all clean (Step 5) + Top-k + n-gram LM | 2 | +0.33 | 0.343 | -1.75 | 0.993 |
| BART all noisy (Step 7 v1) + Correct signs (oracle) vs BART all clean (Step 5) + Correct signs (oracle) | 0 | -3.24 | 0.948 | -5.98 | 1.000 |
| BART all noisy (Step 7 v1) + Correct signs (oracle) vs BART all clean (Step 5) + Correct signs (oracle) | 1 | -5.00 | 0.991 | -7.17 | 1.000 |
| BART all noisy (Step 7 v1) + Correct signs (oracle) vs BART all clean (Step 5) + Correct signs (oracle) | 2 | -6.64 | 0.998 | -7.61 | 1.000 |
| BART clean + noisy (v2) + Correct signs (oracle) vs BART all clean (Step 5) + Correct signs (oracle) | 0 | +0.92 | 0.312 | -1.42 | 0.846 |
| BART clean + noisy (v2) + Correct signs (oracle) vs BART all clean (Step 5) + Correct signs (oracle) | 1 | -4.62 | 0.993 | -5.13 | 1.000 |
| BART clean + noisy (v2) + Correct signs (oracle) vs BART all clean (Step 5) + Correct signs (oracle) | 2 | -4.03 | 0.990 | -5.07 | 1.000 |
