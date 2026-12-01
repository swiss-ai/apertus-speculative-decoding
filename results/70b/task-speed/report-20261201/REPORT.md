# 70B DSpark e10: per-task speedups on Clariden (GH200, TP4)

Drafter: 10-epoch Beverin run `opb-thinkoff-16n-alps-10epoch-20261107T134658Z` (epoch 10, global step 81,795, validation eal 5.13). Target Apertus-v1.5-70B, TP4 on one node, one arm per job. Speedup = DSpark output tokens/s ÷ plain output tokens/s on the same prompts. 8 prompts per task-speed slice (the first 8 of the 8B run's 32), C=1 one pass, C=32 four passes; greedy, thinking off. Acceptance length = 1 + accepted/drafts, pooled over C=1 and C=32. One deployment per arm, so no confidence intervals.

Sources: plain `dspark-10ep-task-speed-plain-20261201T091314Z`, k3 `dspark-10ep-task-speed-k3-20261201T091427Z`, k7 `dspark-10ep-task-speed-k7-20261201T091431Z`.

## By class (geometric mean over slices)

| Class | C=1 k=3 | C=1 k=7 | C=32 k=3 | C=32 k=7 | Acc. length k=3 | Acc. length k=7 |
|---|---|---|---|---|---|---|
| id (5) | 2.81x | 4.11x | 2.13x | 2.40x | 3.32 | 5.26 |
| near-id (6) | 2.57x | 3.42x | 1.80x | 1.79x | 3.14 | 4.54 |
| ood-task (5) | 1.71x | 1.77x | 1.23x | 1.10x | 2.17 | 2.39 |
| ood-language (12) | 1.37x | 1.39x | 1.23x | 1.00x | 1.60 | 1.66 |
| all (28) | 1.85x | 2.13x | 1.47x | 1.35x | 2.34 | 3.05 |

## By slice

| Slice | Class | Acc. k=3 | Acc. k=7 | C=1 k=3 | C=1 k=7 | C=32 k=3 | C=32 k=7 |
|---|---|---|---|---|---|---|---|
| opb | id | 2.83 | 3.67 | 2.42x | 3.06x | 1.81x | 1.87x |
| math-gsm8k | id | 3.64 | 6.18 | 3.12x | 5.21x | 2.45x | 3.01x |
| probe-math | id | 3.68 | 6.53 | 3.16x | 5.24x | 2.33x | 2.82x |
| probe-humaneval | id | 3.70 | 6.57 | 3.10x | 5.11x | 2.34x | 2.95x |
| multi-turn | id | 2.77 | 3.37 | 2.36x | 2.75x | 1.80x | 1.70x |
| code-multi | near-id | 3.43 | 5.32 | 2.91x | 4.48x | 2.09x | 2.21x |
| json-schema | near-id | 3.91 | 7.32 | 3.04x | 4.99x | 1.94x | 2.32x |
| tool-call | near-id | 3.23 | 4.44 | 2.49x | 3.12x | 1.45x | 1.47x |
| lang-eng | near-id | 2.65 | 3.13 | 2.25x | 2.64x | 1.91x | 1.77x |
| arena-hard-clean | near-id | 2.85 | 3.65 | 2.43x | 3.04x | 1.76x | 1.61x |
| arena-hard-contaminated | near-id | 2.74 | 3.34 | 2.39x | 2.84x | 1.72x | 1.53x |
| chat | ood-task | 1.80 | 1.91 | 1.54x | 1.59x | 0.95x | 0.81x |
| summarization | ood-task | 1.80 | 1.84 | 1.48x | 1.49x | 1.14x | 1.03x |
| long-context | ood-task | 2.44 | 2.71 | 1.67x | 1.57x | 1.24x | 1.11x |
| translate-to-en | ood-task | 2.96 | 3.59 | 2.45x | 2.85x | 1.71x | 1.66x |
| translate-from-en | ood-task | 1.86 | 1.93 | 1.58x | 1.61x | 1.22x | 1.04x |
| lang-deu | ood-language | 1.58 | 1.62 | 1.36x | 1.34x | 1.13x | 0.96x |
| lang-fra | ood-language | 1.81 | 1.87 | 1.56x | 1.57x | 1.31x | 1.04x |
| lang-ita | ood-language | 1.68 | 1.76 | 1.45x | 1.50x | 1.26x | 1.11x |
| lang-spa | ood-language | 1.92 | 2.04 | 1.67x | 1.71x | 1.45x | 1.26x |
| lang-roh | ood-language | 1.58 | 1.67 | 1.38x | 1.46x | 1.46x | 1.20x |
| lang-zho | ood-language | 1.71 | 1.76 | 1.46x | 1.49x | 1.23x | 0.92x |
| lang-jpn | ood-language | 1.53 | 1.57 | 1.32x | 1.33x | 1.25x | 0.98x |
| lang-hin | ood-language | 1.53 | 1.57 | 1.33x | 1.35x | 1.13x | 0.86x |
| lang-ara | ood-language | 1.39 | 1.43 | 1.23x | 1.21x | 1.09x | 0.94x |
| lang-swa | ood-language | 1.28 | 1.30 | 1.10x | 1.10x | 1.04x | 0.86x |
| lang-yor | ood-language | 1.66 | 1.72 | 1.30x | 1.40x | 1.43x | 1.28x |
| lang-amh | ood-language | 1.56 | 1.56 | 1.36x | 1.32x | 1.10x | 0.79x |

## Latency at C=1 (p50, ms) and output tokens/s

| Slice | TTFT plain | TTFT k=3 | TTFT k=7 | TPOT plain | TPOT k=3 | TPOT k=7 | tok/s plain | tok/s k=3 | tok/s k=7 |
|---|---|---|---|---|---|---|---|---|---|
| opb | 41 | 49 | 48 | 14.2 | 5.6 | 4.4 | 70 | 169 | 214 |
| math-gsm8k | 35 | 38 | 38 | 14.2 | 4.5 | 2.6 | 70 | 219 | 365 |
| probe-math | 34 | 38 | 37 | 14.2 | 4.3 | 2.5 | 70 | 221 | 368 |
| probe-humaneval | 38 | 38 | 38 | 14.2 | 4.3 | 2.5 | 70 | 216 | 356 |
| multi-turn | 59 | 68 | 58 | 14.2 | 5.9 | 5.1 | 70 | 165 | 192 |
| code-multi | 36 | 40 | 38 | 14.2 | 4.7 | 3.0 | 70 | 205 | 314 |
| json-schema | 41 | 44 | 43 | 14.2 | 4.3 | 2.5 | 69 | 209 | 342 |
| tool-call | 205 | 208 | 206 | 14.3 | 5.0 | 3.5 | 66 | 164 | 206 |
| lang-eng | 35 | 39 | 37 | 14.2 | 6.1 | 4.9 | 70 | 158 | 186 |
| arena-hard-clean | 37 | 41 | 39 | 14.2 | 5.6 | 4.5 | 70 | 171 | 214 |
| arena-hard-contaminated | 28 | 34 | 37 | 14.2 | 5.8 | 5.0 | 70 | 168 | 200 |
| chat | 33 | 40 | 39 | 14.2 | 8.6 | 8.9 | 69 | 107 | 110 |
| summarization | 226 | 229 | 225 | 14.3 | 9.4 | 9.3 | 66 | 98 | 98 |
| long-context | 968 | 986 | 972 | 14.6 | 7.1 | 6.5 | 46 | 76 | 72 |
| translate-to-en | 37 | 39 | 40 | 14.2 | 5.6 | 4.8 | 69 | 170 | 197 |
| translate-from-en | 36 | 39 | 39 | 14.2 | 8.9 | 8.8 | 70 | 110 | 112 |
| lang-deu | 35 | 39 | 38 | 14.2 | 10.4 | 10.8 | 70 | 95 | 94 |
| lang-fra | 39 | 40 | 39 | 14.2 | 9.1 | 8.8 | 70 | 110 | 110 |
| lang-ita | 36 | 39 | 39 | 14.2 | 9.6 | 9.4 | 70 | 102 | 105 |
| lang-spa | 34 | 37 | 39 | 14.2 | 8.3 | 8.1 | 70 | 117 | 120 |
| lang-roh | 34 | 38 | 39 | 14.2 | 11.6 | 11.6 | 70 | 97 | 102 |
| lang-zho | 34 | 38 | 39 | 14.2 | 9.5 | 9.5 | 70 | 103 | 105 |
| lang-jpn | 37 | 38 | 38 | 14.2 | 10.9 | 10.8 | 70 | 92 | 93 |
| lang-hin | 30 | 34 | 39 | 14.2 | 10.8 | 10.8 | 70 | 94 | 95 |
| lang-ara | 34 | 37 | 39 | 14.2 | 12.4 | 12.5 | 70 | 86 | 85 |
| lang-swa | 33 | 37 | 39 | 14.2 | 12.9 | 13.0 | 70 | 77 | 77 |
| lang-yor | 35 | 38 | 40 | 14.2 | 9.4 | 9.6 | 68 | 88 | 95 |
| lang-amh | 55 | 59 | 61 | 14.1 | 10.4 | 10.8 | 70 | 96 | 93 |

**Problems (0):**

