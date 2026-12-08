# ACT ablation results

Each cell shows successes and completed simulations with a two-sided Wilson 95% confidence interval. Seven trials per seed provide the 21-trial comparison. The promotion gate applies to 20 per seed. Each seed uses the same perturbation IDs.

| Variant | 42 | 43 | 44 | Across seeds | Closed-loop gate | Transfer gate |
|---|---|---|---|---|---|---|
| baseline | 0/20 (0%, 0%–16%) | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0% (0%–41%, n=7/seed) | Fail | Fail |
| mask-jaw | 0/11 (0%, 0%–26%) | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0% (0%–41%, n=7/seed) | Fail | Fail |
| imagenet | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0% (0%–41%, n=7/seed) | Fail | Fail |
| raw-rgb8 | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0% (0%–41%, n=7/seed) | Fail | Fail |
| trim-still | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0% (0%–41%, n=7/seed) | Fail | Fail |
| ensemble | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0/7 (0%, 0%–35%) | 0% (0%–41%, n=7/seed) | Fail | Fail |

## Held-out raw recordings and contact checks

| Variant and seed | Program jaw MAE (pulses, 009 / 010) | First close from descent end (s, 009 / 010) | Early measured closure / tested | Early command / tested | No cube contact / tested | Camera gap |
|---|---|---|---|---|---|---|
| baseline 42 | 84.8 / 84.4 | -0.41 / -0.42 | 20/20 | 20/20 | 20/20 | Fail |
| baseline 43 | 79.2 / 79.3 | -1.08 / -1.09 | 7/7 | 7/7 | 7/7 | Fail |
| baseline 44 | 82.2 / 81.7 | -0.75 / -0.75 | 7/7 | 7/7 | 7/7 | Fail |
| mask-jaw 42 | 89.0 / 89.1 | -0.75 / -0.75 | 11/11 | 11/11 | 11/11 | Fail |
| mask-jaw 43 | 80.4 / 80.2 | -1.08 / -1.09 | 7/7 | 7/7 | 7/7 | Fail |
| mask-jaw 44 | 85.4 / 82.5 | -0.75 / -0.75 | 7/7 | 7/7 | 7/7 | Fail |
| imagenet 42 | 83.2 / 82.0 | -1.08 / -1.09 | 0/7 | 0/7 | 7/7 | Fail |
| imagenet 43 | 80.9 / 79.8 | -1.08 / -1.09 | 0/7 | 0/7 | 7/7 | Fail |
| imagenet 44 | 85.2 / 86.0 | -0.08 / -0.42 | 1/7 | 2/7 | 7/7 | Fail |
| raw-rgb8 42 | 85.2 / 84.7 | -0.65 / -0.65 | 7/7 | 7/7 | 7/7 | Fail |
| raw-rgb8 43 | 81.4 / 81.4 | -1.08 / -1.09 | 7/7 | 7/7 | 7/7 | Fail |
| raw-rgb8 44 | 80.5 / 80.3 | -1.08 / -1.09 | 7/7 | 7/7 | 7/7 | Fail |
| trim-still 42 | 85.9 / 85.4 | -0.75 / -0.75 | 0/7 | 0/7 | 7/7 | Fail |
| trim-still 43 | 80.8 / 80.7 | -1.08 / -1.09 | 1/7 | 1/7 | 7/7 | Fail |
| trim-still 44 | 80.3 / 80.5 | -1.08 / -1.09 | 7/7 | 7/7 | 7/7 | Fail |
| ensemble 42 | 85.4 / 85.1 | +0.42 / +0.35 | 7/7 | 7/7 | 6/7 | Fail |
| ensemble 43 | 79.6 / 79.9 | -0.41 / -0.42 | 7/7 | 7/7 | 7/7 | Fail |
| ensemble 44 | 81.8 / 81.0 | -0.08 / -0.08 | 7/7 | 7/7 | 7/7 | Fail |

The across-seed interval uses perturbation IDs as clusters and conditions on the three seeds. All-zero or all-one outcomes use an exact cluster boundary bound.
A gate can fail early when a timing violation occurs, a measured camera gap exceeds the limit, or too few trials remain to reach the required success count.
The two recorded trials share one estimated jaw-label source. Their individual values are shown.
A missed camera gate limits the rollout claim to Isaac.
