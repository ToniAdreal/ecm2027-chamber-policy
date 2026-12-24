# ECM 2027 policy — M26 noise sweep extension to sigma = 2 cm

Submission config (phase_advance_cap=4, lookahead 2) vs uncapped baseline, alpha 0.3 / 0.5, Gaussian observation noise sigma 1 cm / 2 cm, seed 20261114, averaged over 12 demos. The 1 cm rows are an anchor: same seed and demo set as the M24 robust sweep, so they must reproduce its numbers exactly. Errors use the TRUE robot pose; noise touches only the observed EE positions. Deterministic, no GPU, no simulator, no competition score claimed.

| config | alpha | noise sigma (m) | demos | mean pos err (m) | mean ori err (deg) | mean phase lag | stalled demos | mean gripper agree |
|---|---|---|---|---|---|---|---|---|
| baseline w250 | 0.3 | 0.01 | 12 | 0.5697 | 57.87 | -823 | 0 | 62.4% |
| baseline w250 | 0.3 | 0.02 | 12 | 0.7439 | 77.75 | -1572 | 0 | 47.4% |
| baseline w250 | 0.5 | 0.01 | 12 | 0.7235 | 75.30 | -1408 | 0 | 50.4% |
| baseline w250 | 0.5 | 0.02 | 12 | 0.7418 | 85.02 | -1888 | 0 | 38.3% |
| cap4 w250 (submission) | 0.3 | 0.01 | 12 | 0.3995 | 38.23 | -139 | 0 | 68.5% |
| cap4 w250 (submission) | 0.3 | 0.02 | 12 | 0.5564 | 56.53 | -702 | 0 | 62.3% |
| cap4 w250 (submission) | 0.5 | 0.01 | 12 | 0.6135 | 60.70 | -832 | 0 | 54.5% |
| cap4 w250 (submission) | 0.5 | 0.02 | 12 | 0.6773 | 67.54 | -1137 | 0 | 51.4% |

Anchor check (sigma = 1 cm vs M24):

- baseline w250 alpha 0.3: 0.5697 m (reproduces M24)
- baseline w250 alpha 0.5: 0.7235 m (reproduces M24)
- cap4 w250 (submission) alpha 0.3: 0.3995 m (reproduces M24)
- cap4 w250 (submission) alpha 0.5: 0.6135 m (reproduces M24)
