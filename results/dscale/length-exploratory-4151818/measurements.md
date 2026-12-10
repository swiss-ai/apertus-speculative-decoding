## Prediction on all eligible steps

Each interval is a paired, workload-stratified 95% prompt-bootstrap interval. Exact accuracy uses rounded expected length. MAE is in draft tokens. Brier averages the squared reach-probability error across 15 depths.

| Model | Method | Exact accuracy (%) | MAE | Brier |
|---|---|---|---|---|
| 4B | Empirical | 5.7 [4.3, 7.1] | 4.10 [3.92, 4.30] | 0.1832 [0.1737, 0.1940] |
| 4B | D-cut confidence | 23.4 [21.2, 25.7] | 1.81 [1.71, 1.92] | 0.0768 [0.0721, 0.0815] |
| 4B | Calibrated confidence | 23.3 [21.0, 25.7] | 1.83 [1.72, 1.93] | 0.0771 [0.0725, 0.0818] |
| 4B | Archived DScale | 23.5 [21.0, 26.0] | 2.22 [2.07, 2.37] | 0.1139 [0.1058, 0.1228] |
| 4B | MLP | 22.5 [19.8, 25.1] | 2.20 [2.05, 2.34] | 0.1108 [0.1032, 0.1189] |
| 4B | MLP + statistics | 23.7 [21.0, 26.4] | 2.08 [1.93, 2.22] | 0.1044 [0.0969, 0.1124] |
| 4B | GRU | 20.7 [17.9, 23.4] | 2.07 [1.93, 2.22] | 0.0943 [0.0877, 0.1010] |
| 4B | GRU + statistics | 22.3 [19.7, 25.1] | 1.96 [1.81, 2.10] | 0.0891 [0.0829, 0.0952] |
| 4B | Hindsight oracle | 100.0 [100.0, 100.0] | 0.00 [0.00, 0.00] | 0.0000 [0.0000, 0.0000] |
| 8B | Empirical | 7.4 [6.2, 8.9] | 4.18 [3.98, 4.38] | 0.1875 [0.1779, 0.1974] |
| 8B | D-cut confidence | 25.1 [22.4, 27.8] | 1.84 [1.69, 2.01] | 0.0810 [0.0738, 0.0889] |
| 8B | Calibrated confidence | 20.4 [18.1, 23.0] | 1.87 [1.73, 2.02] | 0.0780 [0.0714, 0.0851] |
| 8B | Archived DScale | 21.2 [18.8, 23.6] | 2.20 [2.05, 2.37] | 0.1096 [0.1007, 0.1190] |
| 8B | MLP | 21.9 [19.2, 24.8] | 2.22 [2.06, 2.38] | 0.1085 [0.1000, 0.1176] |
| 8B | MLP + statistics | 22.3 [19.7, 24.8] | 2.06 [1.91, 2.22] | 0.1002 [0.0923, 0.1087] |
| 8B | GRU | 21.1 [19.1, 23.1] | 2.03 [1.86, 2.21] | 0.0933 [0.0848, 0.1026] |
| 8B | GRU + statistics | 22.2 [20.1, 24.4] | 1.94 [1.79, 2.10] | 0.0892 [0.0816, 0.0974] |
| 8B | Hindsight oracle | 100.0 [100.0, 100.0] | 0.00 [0.00, 0.00] | 0.0000 [0.0000, 0.0000] |

### Architecture and input statistics

Paired differences compare both architectures at each feature setting and both feature settings within each architecture. Lower MAE and Brier are better. Intervals spanning zero are inconclusive.

| Model | Comparison | Exact accuracy (pp) | MAE difference | Brier difference |
|---|---|---|---|---|
| 4B | GRU − MLP | -1.8 [-4.6, 1.0] | -0.12 [-0.21, -0.03] | -0.0165 [-0.0228, -0.0106] |
| 4B | GRU + statistics − MLP + statistics | -1.4 [-3.8, 1.1] | -0.12 [-0.22, -0.02] | -0.0153 [-0.0206, -0.0104] |
| 4B | MLP + statistics − MLP | 1.2 [-0.2, 2.6] | -0.12 [-0.17, -0.07] | -0.0065 [-0.0090, -0.0040] |
| 4B | GRU + statistics − GRU | 1.6 [-0.0, 3.2] | -0.12 [-0.16, -0.08] | -0.0052 [-0.0077, -0.0028] |
| 8B | GRU − MLP | -0.8 [-3.1, 1.3] | -0.18 [-0.31, -0.06] | -0.0152 [-0.0219, -0.0085] |
| 8B | GRU + statistics − MLP + statistics | -0.1 [-2.1, 1.9] | -0.12 [-0.20, -0.03] | -0.0109 [-0.0159, -0.0060] |
| 8B | MLP + statistics − MLP | 0.4 [-1.5, 2.1] | -0.16 [-0.20, -0.11] | -0.0083 [-0.0109, -0.0059] |
| 8B | GRU + statistics − GRU | 1.1 [-0.4, 2.8] | -0.09 [-0.13, -0.05] | -0.0041 [-0.0062, -0.0020] |

## Development-selected predictor and budget

Gain compares committed tokens per request-step, including the anchor, with D-cut at budget eight. The matching budget is the smallest integer budget meeting D-cut’s eight-slot progress in that evaluation slice. The final column evaluates the budget chosen on development.

| Model | Subset | Workload | Steps | Selected predictor | Exact accuracy (%) | Eight-slot gain (%) | Matching budget | Frozen budget | Gain at frozen budget (%) |
|---|---|---|---|---|---|---|---|---|---|
| 4B | All | GSM8K | 535 | D-cut confidence | 18.7 [15.9, 21.1] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | All | HumanEval | 677 | D-cut confidence | 27.2 [23.6, 31.0] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | All | Pooled | 1212 | D-cut confidence | 23.4 [21.2, 25.7] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | Stable | GSM8K | 512 | D-cut confidence | 18.8 [15.9, 21.2] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | Stable | HumanEval | 622 | D-cut confidence | 27.3 [23.4, 31.6] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 4B | Stable | Pooled | 1134 | D-cut confidence | 23.5 [21.1, 25.8] | 0.00 [0.00, 0.00] | 8 | 8 | 0.00 [0.00, 0.00] |
| 8B | All | GSM8K | 584 | Calibrated confidence | 15.4 [13.3, 17.6] | 0.17 [-0.18, 0.55] | 8 | 9 | 5.18 [4.01, 6.32] |
| 8B | All | HumanEval | 739 | Calibrated confidence | 24.4 [20.8, 28.1] | 0.09 [-0.18, 0.41] | 8 | 9 | 4.55 [3.87, 5.25] |
| 8B | All | Pooled | 1323 | Calibrated confidence | 20.4 [18.1, 23.0] | 0.13 [-0.10, 0.36] | 8 | 9 | 4.82 [4.19, 5.49] |
| 8B | Stable | GSM8K | 564 | Calibrated confidence | 15.8 [13.8, 18.0] | 0.12 [-0.22, 0.44] | 8 | 9 | 4.46 [3.32, 5.58] |
| 8B | Stable | HumanEval | 683 | Calibrated confidence | 23.1 [19.2, 27.2] | -0.05 [-0.32, 0.23] | 9 | 9 | 4.95 [4.05, 5.93] |
| 8B | Stable | Pooled | 1247 | Calibrated confidence | 19.8 [17.4, 22.4] | 0.03 [-0.18, 0.23] | 8 | 9 | 4.73 [4.04, 5.48] |

### Pooled policies at eight slots

| Model | Policy | Accepted drafts kept / available | Committed per step | Gain over D-cut (%) | Matching budget |
|---|---|---|---|---|---|
| 4B | Empirical | 4,908 / 6,870 | 5.050 | -16.52 [-19.68, -13.36] | 12 |
| 4B | D-cut confidence | 6,119 / 6,870 | 6.049 | 0.00 [0.00, 0.00] | 8 |
| 4B | Calibrated confidence | 6,126 / 6,870 | 6.054 | 0.10 [-0.20, 0.37] | 8 |
| 4B | Archived DScale | 5,887 / 6,870 | 5.857 | -3.16 [-4.68, -1.55] | 9 |
| 4B | MLP | 5,912 / 6,870 | 5.878 | -2.82 [-4.46, -1.15] | 9 |
| 4B | MLP + statistics | 5,996 / 6,870 | 5.947 | -1.68 [-2.91, -0.45] | 9 |
| 4B | GRU | 5,992 / 6,870 | 5.944 | -1.73 [-3.10, -0.31] | 9 |
| 4B | GRU + statistics | 6,034 / 6,870 | 5.979 | -1.16 [-2.43, 0.19] | 9 |
| 4B | Hindsight oracle | 6,434 / 6,870 | 6.309 | 4.30 [0.70, 7.62] | 8 |
| 4B | Published DScale rule | 5,886 / 6,870 | 5.856 | -3.18 [-4.71, -1.54] | 9 |
| 4B | Uniform | 4,908 / 6,870 | 5.050 | -16.52 [-19.68, -13.36] | 12 |
| 8B | Empirical | 5,339 / 7,585 | 5.036 | -16.13 [-19.09, -12.94] | 12 |
| 8B | D-cut confidence | 6,620 / 7,585 | 6.004 | 0.00 [0.00, 0.00] | 8 |
| 8B | Calibrated confidence | 6,630 / 7,585 | 6.011 | 0.13 [-0.10, 0.36] | 8 |
| 8B | Archived DScale | 6,462 / 7,585 | 5.884 | -1.99 [-3.28, -0.63] | 9 |
| 8B | MLP | 6,439 / 7,585 | 5.867 | -2.28 [-3.52, -1.00] | 9 |
| 8B | MLP + statistics | 6,523 / 7,585 | 5.930 | -1.22 [-2.53, 0.04] | 9 |
| 8B | GRU | 6,500 / 7,585 | 5.913 | -1.51 [-2.75, -0.33] | 9 |
| 8B | GRU + statistics | 6,573 / 7,585 | 5.968 | -0.59 [-1.95, 0.61] | 9 |
| 8B | Hindsight oracle | 6,968 / 7,585 | 6.267 | 4.38 [0.69, 8.26] | 8 |
| 8B | Published DScale rule | 6,455 / 7,585 | 5.879 | -2.08 [-3.34, -0.71] | 9 |
| 8B | Uniform | 5,339 / 7,585 | 5.036 | -16.13 [-19.09, -12.94] | 12 |

### Sensitivity to cohort membership

| Model | Subset | Workload | Omissions | Selected predictor eight-slot gain range (%) |
|---|---|---|---|---|
| 4B | all | GSM8K | 16 | 0.00 to 0.00 |
| 4B | all | HumanEval | 16 | 0.00 to 0.00 |
| 4B | all | Pooled | 32 | 0.00 to 0.00 |
| 4B | reference_stable | GSM8K | 16 | 0.00 to 0.00 |
| 4B | reference_stable | HumanEval | 16 | 0.00 to 0.00 |
| 4B | reference_stable | Pooled | 32 | 0.00 to 0.00 |
| 8B | all | GSM8K | 16 | -0.18 to 0.16 |
| 8B | all | HumanEval | 16 | -0.12 to 0.22 |
| 8B | all | Pooled | 32 | -0.03 to 0.20 |
| 8B | reference_stable | GSM8K | 16 | -0.09 to 0.16 |
| 8B | reference_stable | HumanEval | 16 | -0.25 to 0.08 |
| 8B | reference_stable | Pooled | 32 | -0.08 to 0.10 |

