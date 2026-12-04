| Decoder | Correct signs BLEU-4 / chrF | Recognizer top-1 | Top-k + LM |
|---|---|---|---|
| Step 7 (PyTorch, 4 beams) | 53.77 / 74.18 | 22.34 / 39.47 | 36.6 / 51.23 |
| PyTorch 4 beams (rerun) | 53.77 / 74.18 | 22.34 / 39.47 | 36.6 / 51.23 |
| PyTorch greedy | 53.92 / 74.41 | 22.03 / 39.97 | 36.87 / 51.44 |
| Browser lib, greedy, full precision | 53.92 / 74.41 | 22.03 / 39.97 | 36.87 / 51.44 |
| Browser lib, greedy, 8-bit | 50.53 / 70.83 | 16.9 / 40.81 | 30.64 / 47.8 |
| Browser lib, greedy, 8-bit encoder + full decoder | 55.96 / 75.29 | 22.7 / 40.86 | 36.58 / 51.9 |

| Variant vs base | Input | Δ BLEU-4 | p | Δ chrF | p |
|---|---|---|---|---|---|
| PyTorch greedy vs PyTorch 4 beams (rerun) | oracle | +0.15 | 0.336 | +0.23 | 0.336 |
| PyTorch greedy vs PyTorch 4 beams (rerun) | top1 | -0.32 | 0.580 | +0.50 | 0.013 |
| PyTorch greedy vs PyTorch 4 beams (rerun) | lm | +0.27 | 0.289 | +0.21 | 0.274 |
| Browser lib, greedy, full precision vs PyTorch 4 beams (rerun) | oracle | +0.15 | 0.336 | +0.23 | 0.336 |
| Browser lib, greedy, full precision vs PyTorch 4 beams (rerun) | top1 | -0.32 | 0.580 | +0.50 | 0.013 |
| Browser lib, greedy, full precision vs PyTorch 4 beams (rerun) | lm | +0.27 | 0.289 | +0.21 | 0.274 |
| Browser lib, greedy, 8-bit vs PyTorch 4 beams (rerun) | oracle | -3.24 | 0.766 | -3.35 | 0.788 |
| Browser lib, greedy, 8-bit vs PyTorch 4 beams (rerun) | top1 | -5.45 | 0.886 | +1.34 | 0.350 |
| Browser lib, greedy, 8-bit vs PyTorch 4 beams (rerun) | lm | -5.96 | 0.932 | -3.42 | 0.885 |
| Browser lib, greedy, 8-bit encoder + full decoder vs PyTorch 4 beams (rerun) | oracle | +2.19 | 0.327 | +1.11 | 0.357 |
| Browser lib, greedy, 8-bit encoder + full decoder vs PyTorch 4 beams (rerun) | top1 | +0.36 | 0.218 | +1.39 | 0.008 |
| Browser lib, greedy, 8-bit encoder + full decoder vs PyTorch 4 beams (rerun) | lm | -0.01 | 0.600 | +0.67 | 0.107 |
| Browser lib, greedy, 8-bit vs Browser lib, greedy, full precision | oracle | -3.39 | 0.779 | -3.59 | 0.811 |
| Browser lib, greedy, 8-bit vs Browser lib, greedy, full precision | top1 | -5.13 | 0.882 | +0.85 | 0.392 |
| Browser lib, greedy, 8-bit vs Browser lib, greedy, full precision | lm | -6.23 | 0.952 | -3.63 | 0.888 |
| Browser lib, greedy, 8-bit encoder + full decoder vs Browser lib, greedy, full precision | oracle | +2.04 | 0.347 | +0.87 | 0.379 |
| Browser lib, greedy, 8-bit encoder + full decoder vs Browser lib, greedy, full precision | top1 | +0.68 | 0.234 | +0.89 | 0.076 |
| Browser lib, greedy, 8-bit encoder + full decoder vs Browser lib, greedy, full precision | lm | -0.28 | 0.861 | +0.46 | 0.147 |
