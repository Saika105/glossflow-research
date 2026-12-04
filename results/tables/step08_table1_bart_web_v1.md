| Decoder | Correct signs BLEU-4 / chrF | Recognizer top-1 | Top-k + LM |
|---|---|---|---|
| Step 7 (PyTorch, 4 beams) | 55.53 / 73.01 | 20.67 / 40.9 | 29.31 / 48.77 |
| PyTorch 4 beams (rerun) | 55.41 / 72.95 | 20.67 / 40.9 | 29.27 / 48.75 |
| PyTorch greedy | 54.03 / 71.71 | 20.21 / 40.72 | 28.86 / 48.55 |
| Browser lib, greedy, full precision | 54.03 / 71.71 | 20.21 / 40.72 | 28.86 / 48.55 |
| Browser lib, greedy, 8-bit | 55.48 / 72.45 | 20.22 / 40.32 | 29.1 / 48.34 |
| Browser lib, greedy, 8-bit encoder + full decoder | 55.41 / 71.96 | 21.28 / 40.75 | 29.77 / 48.62 |

| Variant vs base | Input | Δ BLEU-4 | p | Δ chrF | p |
|---|---|---|---|---|---|
| PyTorch greedy vs PyTorch 4 beams (rerun) | oracle | -1.38 | 0.960 | -1.23 | 0.990 |
| PyTorch greedy vs PyTorch 4 beams (rerun) | top1 | -0.46 | 0.839 | -0.18 | 0.732 |
| PyTorch greedy vs PyTorch 4 beams (rerun) | lm | -0.42 | 0.868 | -0.20 | 0.769 |
| Browser lib, greedy, full precision vs PyTorch 4 beams (rerun) | oracle | -1.38 | 0.960 | -1.23 | 0.990 |
| Browser lib, greedy, full precision vs PyTorch 4 beams (rerun) | top1 | -0.46 | 0.839 | -0.18 | 0.732 |
| Browser lib, greedy, full precision vs PyTorch 4 beams (rerun) | lm | -0.42 | 0.868 | -0.20 | 0.769 |
| Browser lib, greedy, 8-bit vs PyTorch 4 beams (rerun) | oracle | +0.06 | 0.483 | -0.50 | 0.753 |
| Browser lib, greedy, 8-bit vs PyTorch 4 beams (rerun) | top1 | -0.45 | 0.780 | -0.58 | 0.928 |
| Browser lib, greedy, 8-bit vs PyTorch 4 beams (rerun) | lm | -0.17 | 0.648 | -0.41 | 0.844 |
| Browser lib, greedy, 8-bit encoder + full decoder vs PyTorch 4 beams (rerun) | oracle | -0.01 | 0.487 | -0.99 | 0.908 |
| Browser lib, greedy, 8-bit encoder + full decoder vs PyTorch 4 beams (rerun) | top1 | +0.61 | 0.105 | -0.15 | 0.663 |
| Browser lib, greedy, 8-bit encoder + full decoder vs PyTorch 4 beams (rerun) | lm | +0.50 | 0.169 | -0.13 | 0.659 |
| Browser lib, greedy, 8-bit vs Browser lib, greedy, full precision | oracle | +1.45 | 0.129 | +0.74 | 0.158 |
| Browser lib, greedy, 8-bit vs Browser lib, greedy, full precision | top1 | +0.00 | 0.498 | -0.40 | 0.858 |
| Browser lib, greedy, 8-bit vs Browser lib, greedy, full precision | lm | +0.24 | 0.357 | -0.20 | 0.718 |
| Browser lib, greedy, 8-bit encoder + full decoder vs Browser lib, greedy, full precision | oracle | +1.38 | 0.055 | +0.24 | 0.330 |
| Browser lib, greedy, 8-bit encoder + full decoder vs Browser lib, greedy, full precision | top1 | +1.07 | 0.002 | +0.03 | 0.454 |
| Browser lib, greedy, 8-bit encoder + full decoder vs Browser lib, greedy, full precision | lm | +0.91 | 0.012 | +0.07 | 0.435 |
