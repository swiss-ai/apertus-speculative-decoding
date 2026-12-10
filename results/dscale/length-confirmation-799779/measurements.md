## Prediction on all eligible steps

Each interval is a paired, workload-stratified 95% prompt-bootstrap interval. Exact accuracy uses rounded expected length. MAE is in draft tokens. Brier averages the squared reach-probability error across 15 depths.

| Model | Method | Exact accuracy (%) | MAE | Brier |
|---|---|---|---|---|
| 4B | Empirical | 6.0 [5.3, 6.7] | 4.02 [3.90, 4.15] | 0.1797 [0.1736, 0.1862] |
| 4B | D-cut confidence | 24.3 [23.0, 25.7] | 1.81 [1.75, 1.88] | 0.0789 [0.0760, 0.0823] |
| 4B | Calibrated confidence | 23.1 [21.8, 24.5] | 1.83 [1.77, 1.90] | 0.0787 [0.0758, 0.0820] |
| 4B | Archived DScale | 22.4 [21.0, 23.7] | 2.20 [2.12, 2.29] | 0.1123 [0.1078, 0.1170] |
| 4B | MLP | 23.3 [22.0, 24.6] | 2.11 [2.04, 2.19] | 0.1066 [0.1028, 0.1106] |
| 4B | MLP + statistics | 25.5 [24.3, 26.7] | 1.98 [1.91, 2.06] | 0.1006 [0.0966, 0.1050] |
| 4B | GRU | 24.4 [23.1, 25.7] | 1.85 [1.78, 1.92] | 0.0862 [0.0828, 0.0900] |
| 4B | GRU + statistics | 25.2 [23.9, 26.5] | 1.82 [1.76, 1.90] | 0.0852 [0.0821, 0.0888] |
| 4B | Hindsight oracle | 100.0 [100.0, 100.0] | 0.00 [0.00, 0.00] | 0.0000 [0.0000, 0.0000] |
| 8B | Empirical | 5.3 [4.6, 6.1] | 4.23 [4.14, 4.31] | 0.1785 [0.1733, 0.1842] |
| 8B | D-cut confidence | 24.1 [22.9, 25.3] | 1.86 [1.79, 1.93] | 0.0826 [0.0793, 0.0863] |
| 8B | Calibrated confidence | 21.3 [20.1, 22.7] | 1.85 [1.78, 1.91] | 0.0778 [0.0750, 0.0810] |
| 8B | Archived DScale | 22.8 [21.5, 24.0] | 2.12 [2.04, 2.20] | 0.1074 [0.1031, 0.1122] |
| 8B | MLP | 23.9 [22.5, 25.4] | 2.05 [1.98, 2.14] | 0.1033 [0.0988, 0.1082] |
| 8B | MLP + statistics | 25.3 [23.8, 26.9] | 1.91 [1.83, 1.99] | 0.0962 [0.0919, 0.1011] |
| 8B | GRU | 24.0 [22.5, 25.4] | 1.82 [1.76, 1.90] | 0.0853 [0.0818, 0.0891] |
| 8B | GRU + statistics | 25.6 [24.1, 27.1] | 1.76 [1.69, 1.84] | 0.0826 [0.0790, 0.0867] |
| 8B | Hindsight oracle | 100.0 [100.0, 100.0] | 0.00 [0.00, 0.00] | 0.0000 [0.0000, 0.0000] |

### Architecture and input statistics

Paired differences compare both architectures at each feature setting and both feature settings within each architecture. Lower MAE and Brier are better. Intervals spanning zero are inconclusive.

| Model | Comparison | Exact accuracy (pp) | MAE difference | Brier difference |
|---|---|---|---|---|
| 4B | GRU − MLP | 1.1 [-0.2, 2.4] | -0.26 [-0.30, -0.21] | -0.0203 [-0.0227, -0.0178] |
| 4B | GRU + statistics − MLP + statistics | -0.3 [-1.7, 1.0] | -0.16 [-0.20, -0.12] | -0.0154 [-0.0175, -0.0131] |
| 4B | MLP + statistics − MLP | 2.2 [1.1, 3.2] | -0.12 [-0.16, -0.09] | -0.0060 [-0.0078, -0.0042] |
| 4B | GRU + statistics − GRU | 0.8 [-0.2, 1.7] | -0.03 [-0.05, -0.00] | -0.0010 [-0.0022, 0.0003] |
| 8B | GRU − MLP | 0.1 [-1.3, 1.5] | -0.23 [-0.27, -0.19] | -0.0180 [-0.0208, -0.0154] |
| 8B | GRU + statistics − MLP + statistics | 0.4 [-0.9, 1.6] | -0.15 [-0.19, -0.11] | -0.0136 [-0.0160, -0.0112] |
| 8B | MLP + statistics − MLP | 1.4 [0.4, 2.4] | -0.14 [-0.17, -0.11] | -0.0071 [-0.0087, -0.0055] |
| 8B | GRU + statistics − GRU | 1.6 [0.7, 2.6] | -0.06 [-0.09, -0.04] | -0.0027 [-0.0042, -0.0012] |

## Development-selected predictor and budget

Gain compares committed tokens per request-step, including the anchor, with D-cut at budget eight. The matching budget is the smallest integer budget meeting D-cut’s eight-slot progress in that evaluation slice. The final column evaluates the budget chosen on development.

| Model | Subset | Workload | Steps | Selected predictor | Exact accuracy (%) | Eight-slot gain (%) | Matching budget | Frozen budget | Gain at frozen budget (%) |
|---|---|---|---|---|---|---|---|---|---|
| 4B | All | GSM8K | 1783 | D-cut confidence | 20.5 [18.5, 22.5] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | All | HumanEval | 2904 | D-cut confidence | 26.7 [25.0, 28.4] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | All | Pooled | 4687 | D-cut confidence | 24.3 [23.0, 25.7] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | Stable | GSM8K | 1681 | D-cut confidence | 20.3 [18.3, 22.4] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | Stable | HumanEval | 2620 | D-cut confidence | 27.1 [25.4, 28.8] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | Stable | Pooled | 4301 | D-cut confidence | 24.5 [23.1, 25.9] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 8B | All | GSM8K | 1969 | Calibrated confidence | 17.8 [16.1, 19.6] | 0.04 [-0.10, 0.17] | 8 | 9 | 2.96 [2.51, 3.41] |
| 8B | All | HumanEval | 2830 | Calibrated confidence | 23.8 [22.0, 25.8] | 0.01 [-0.13, 0.13] | 8 | 9 | 4.45 [3.97, 4.94] |
| 8B | All | Pooled | 4799 | Calibrated confidence | 21.3 [20.1, 22.7] | 0.02 [-0.08, 0.11] | 8 | 9 | 3.88 [3.55, 4.24] |
| 8B | Stable | GSM8K | 1831 | Calibrated confidence | 18.1 [16.1, 20.1] | -0.02 [-0.13, 0.08] | 9 | 9 | 2.99 [2.51, 3.47] |
| 8B | Stable | HumanEval | 2565 | Calibrated confidence | 23.9 [21.9, 25.9] | 0.02 [-0.09, 0.13] | 8 | 9 | 5.15 [4.57, 5.79] |
| 8B | Stable | Pooled | 4396 | Calibrated confidence | 21.5 [20.1, 22.9] | 0.00 [-0.08, 0.08] | 8 | 9 | 4.32 [3.93, 4.75] |

### Pooled policies at eight slots

| Model | Policy | Accepted drafts kept / available | Committed per step | Gain over D-cut (%) | Matching budget |
|---|---|---|---|---|---|
| 4B | Empirical | 18,403 / 25,537 | 4.926 | -17.12 [-19.00, -15.14] | 13 |
| 4B | D-cut confidence | 23,171 / 25,537 | 5.944 | 0.00 [0.00, 0.00] | 8 |
| 4B | Calibrated confidence | 23,161 / 25,537 | 5.942 | -0.04 [-0.11, 0.04] | 9 |
| 4B | Archived DScale | 22,288 / 25,537 | 5.755 | -3.17 [-3.87, -2.45] | 9 |
| 4B | MLP | 22,483 / 25,537 | 5.797 | -2.47 [-3.12, -1.81] | 9 |
| 4B | MLP + statistics | 22,647 / 25,537 | 5.832 | -1.88 [-2.55, -1.20] | 9 |
| 4B | GRU | 22,872 / 25,537 | 5.880 | -1.07 [-1.67, -0.54] | 9 |
| 4B | GRU + statistics | 22,848 / 25,537 | 5.875 | -1.16 [-1.76, -0.61] | 9 |
| 4B | Hindsight oracle | 24,371 / 25,537 | 6.200 | 4.31 [2.83, 5.82] | 8 |
| 4B | Published DScale rule | 22,280 / 25,537 | 5.754 | -3.20 [-3.90, -2.49] | 9 |
| 4B | Uniform | 18,403 / 25,537 | 4.926 | -17.12 [-19.00, -15.14] | 13 |
| 8B | Empirical | 18,844 / 26,033 | 4.927 | -16.69 [-18.51, -14.90] | 13 |
| 8B | D-cut confidence | 23,580 / 26,033 | 5.914 | 0.00 [0.00, 0.00] | 8 |
| 8B | Calibrated confidence | 23,586 / 26,033 | 5.915 | 0.02 [-0.08, 0.11] | 8 |
| 8B | Archived DScale | 22,873 / 26,033 | 5.766 | -2.49 [-3.25, -1.74] | 9 |
| 8B | MLP | 23,048 / 26,033 | 5.803 | -1.87 [-2.57, -1.16] | 9 |
| 8B | MLP + statistics | 23,209 / 26,033 | 5.836 | -1.31 [-1.89, -0.69] | 9 |
| 8B | GRU | 23,350 / 26,033 | 5.866 | -0.81 [-1.52, -0.07] | 9 |
| 8B | GRU + statistics | 23,435 / 26,033 | 5.883 | -0.51 [-1.15, 0.09] | 9 |
| 8B | Hindsight oracle | 24,872 / 26,033 | 6.183 | 4.55 [3.18, 5.81] | 8 |
| 8B | Published DScale rule | 22,873 / 26,033 | 5.766 | -2.49 [-3.26, -1.73] | 9 |
| 8B | Uniform | 18,844 / 26,033 | 4.927 | -16.69 [-18.51, -14.90] | 13 |

### Sensitivity to cohort membership

| Model | Subset | Workload | Omissions | Selected predictor eight-slot gain range (%) |
|---|---|---|---|---|
| 4B | all | GSM8K | 48 | 0.00 to 0.00 |
| 4B | all | HumanEval | 48 | 0.00 to 0.00 |
| 4B | all | Pooled | 96 | 0.00 to 0.00 |
| 4B | reference_stable | GSM8K | 48 | 0.00 to 0.00 |
| 4B | reference_stable | HumanEval | 48 | 0.00 to 0.00 |
| 4B | reference_stable | Pooled | 96 | 0.00 to 0.00 |
| 8B | all | GSM8K | 48 | -0.07 to 0.09 |
| 8B | all | HumanEval | 48 | -0.06 to 0.05 |
| 8B | all | Pooled | 96 | -0.03 to 0.05 |
| 8B | reference_stable | GSM8K | 48 | -0.07 to 0.12 |
| 8B | reference_stable | HumanEval | 48 | -0.10 to 0.09 |
| 8B | reference_stable | Pooled | 96 | -0.07 to 0.06 |
