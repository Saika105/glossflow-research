| System | Test set | Seeds | BLEU-1 | BLEU-4 | chrF | ROUGE-L | METEOR |
|---|---|---|---|---|---|---|---|
| bart_base | aslg_test (3001) | 3 | 95.31 ± 0.17 | 89.00 ± 0.27 | 95.63 ± 0.07 | 95.31 ± 0.08 | 96.98 ± 0.06 |
| bart_base | everyday_test (270) | 3 | 40.71 ± 1.66 | 17.39 ± 0.68 | 50.46 ± 0.45 | 61.26 ± 0.18 | 41.90 ± 0.66 |
| bart_base | everyday_test_no_trap_patterns (227) | 3 | 40.90 ± 1.19 | 17.16 ± 0.88 | 50.55 ± 0.50 | 62.09 ± 0.30 | 41.65 ± 0.54 |
| transformer_scratch | aslg_test (3001) | 3 | 91.79 ± 0.78 | 80.16 ± 1.38 | 92.01 ± 0.58 | 91.48 ± 0.56 | 94.90 ± 0.48 |
| transformer_scratch | everyday_test (270) | 3 | 35.28 ± 0.98 | 12.57 ± 0.28 | 45.67 ± 0.81 | 55.70 ± 0.84 | 38.11 ± 0.32 |
| transformer_scratch | everyday_test_no_trap_patterns (227) | 3 | 35.52 ± 0.67 | 12.35 ± 0.32 | 45.65 ± 0.81 | 56.81 ± 0.83 | 37.69 ± 0.30 |
| llm_fewshot | aslg_test (3001) | 1 | 79.30 | 58.27 | 81.67 | 81.47 | 84.10 |
| llm_fewshot | everyday_test (270) | 1 | 58.19 | 28.19 | 54.64 | 64.58 | 53.18 |
| llm_fewshot | everyday_test_no_trap_patterns (227) | 1 | 59.09 | 29.02 | 54.25 | 65.02 | 52.63 |
