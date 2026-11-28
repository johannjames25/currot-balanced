# Results

Mean ± std over seeds. Passed = got through the wall, success = also reached the goal, both measured on 100 target tasks (50 per gate). Averages are over all 41 evaluations.

| Method | Final passed | Avg passed | Final success | Avg success | Both gates ≥ 0.9 by epoch | Gap between gates (epochs) | Drops after mastering |
|---|---|---|---|---|---|---|---|
| Default | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | never | n/a | n/a |
| Random | 0.30 ± 0.19 | 0.31 ± 0.02 | 0.13 ± 0.10 | 0.11 ± 0.08 | never | n/a | n/a |
| SPRL | 0.49 ± 0.01 | 0.43 ± 0.01 | 0.49 ± 0.01 | 0.42 ± 0.01 | never | n/a | n/a |
| CURROT (paper) | 0.98 ± 0.02 | 0.50 ± 0.04 | 0.44 ± 0.20 | 0.20 ± 0.11 | 127 ± 3 | 30 ± 13 | 0.0 ± 0.0 |
| CURROT (authors' improved) | 0.96 ± 0.03 | 0.75 ± 0.00 | 0.96 ± 0.03 | 0.64 ± 0.03 | 73 ± 15 | 25 ± 22 | 0.0 ± 0.0 |
| CURROT, balanced (mine) | 0.98 ± 0.03 | 0.77 ± 0.02 | 0.98 ± 0.03 | 0.72 ± 0.00 | 53 ± 3 | 7 ± 8 | 0.0 ± 0.0 |

## Per seed (final passed / avg success / both gates by epoch)

* Default: 0.00 / 0.00 / never · 0.00 / 0.00 / never · 0.00 / 0.00 / never
* Random: 0.48 / 0.08 / never · 0.10 / 0.20 / never · 0.32 / 0.04 / never
* SPRL: 0.49 / 0.42 / never · 0.49 / 0.42 / never · 0.50 / 0.40 / never
* CURROT (paper): 1.00 / 0.30 / 125 · 0.98 / 0.08 / 130 · 0.97 / 0.21 / 125
* CURROT (authors' improved): 0.98 / 0.66 / 90 · 0.93 / 0.61 / 60 · 0.98 / 0.66 / 70
* CURROT, balanced (mine): 1.00 / 0.73 / 50 · 0.95 / 0.72 / 55 · 0.98 / 0.72 / 55

## Against the authors' CURROT: clear = the seed ranges do not overlap

* Default: avg passed clearly worse; avg success clearly worse
* Random: avg passed clearly worse; avg success clearly worse
* SPRL: avg passed clearly worse; avg success clearly worse
* CURROT (paper): avg passed clearly worse; avg success clearly worse; both gates by epoch clearly worse
* CURROT, balanced (mine): avg passed within seed noise; avg success clearly better; both gates by epoch clearly better
