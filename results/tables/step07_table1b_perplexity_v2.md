| Language model | Perplexity train | dev | test |
|---|---|---|---|
| 1-gram, D=0.75 | 54.99 | 57.64 | 62.78 |
| 2-gram, D=0.75 | 20.88 | 32.63 | 32.29 |
| 3-gram, D=0.75 | 10.88 | 30.64 | 30.96 |
| 1-gram, D=ney | 54.97 | 57.7 | 62.76 |
| 2-gram, D=ney | 20.09 | 32.76 | 32.2 |
| 3-gram, D=ney | 11.17 | 30.64 | 30.81 |
| uniform (no LM) | 251 | 251 | 251 |

Discounts estimated from our counts, D = n1/(n1+2·n2) (Ney, Essen & Kneser 1994):

- 1-gram: {'order 1': 0.4194}
- 2-gram: {'order 1': 0.4, 'order 2': 0.6486}
- 3-gram: {'order 1': 0.4, 'order 2': 0.689, 'order 3': 0.783}
