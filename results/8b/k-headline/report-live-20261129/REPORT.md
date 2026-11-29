# Live k=3/5/7 check of the deployed DSpark e10 pod

## Windows

| Window | Variant | Status | Pod UID | Node | Start | End |
|---|---|---|---|---|---|---|
| P-direct | plain | incomplete | c4cda77c-d9a0-4537-8aaf-646ca7949216 | nid006597 | 2026-11-29T15:24:01.058893+00:00 | 2026-11-29T15:45:57.415821+00:00 |
| K3-direct | dspark | incomplete | 5bd78e35-1f09-470e-b784-180bf83c7201 | nid006597 | 2026-11-29T15:02:20.890681+00:00 | 2026-11-29T15:16:10.631609+00:00 |
| K5-direct | dspark-k5 | incomplete | c8ce7c26-e6e5-4fda-aab8-f3848d98e9e3 | nid006597 | 2026-11-29T15:51:42.079407+00:00 | 2026-11-29T16:05:29.609678+00:00 |
| K7-direct | dspark-k7 | incomplete | a15b7908-a5d6-4b31-ae0d-9ec0407223bd | nid006597 | 2026-11-29T16:13:39.212590+00:00 | 2026-11-29T16:27:28.857932+00:00 |

K3: 60 paired cells, 0 missing, 0 rejected.

K5: 60 paired cells, 0 missing, 0 rejected.

K7: 60 paired cells, 0 missing, 0 rejected.

## Live vs controlled, by group (speedup over same-day live plain)

Live x (controlled x) [live ÷ controlled]; L = live acceptance length.

| Group | k | C=1 | C=8 | C=32 | C=128 | L live (ctrl) |
|---|---|---|---|---|---|---|
| all | 3 | 1.78x (1.79x) [0.99] | 1.73x (1.76x) [0.99] | 1.51x (1.51x) [1.00] | 1.06x (1.05x) [1.01] | 2.55 (2.55) |
| all | 5 | 2.00x (2.04x) [0.98] | 1.83x (1.85x) [0.99] | 1.45x (1.49x) [0.98] | 0.93x (0.93x) [1.00] | 3.12 (3.12) |
| all | 7 | 2.16x (2.18x) [0.99] | 1.96x (1.96x) [1.00] | 1.46x (1.48x) [0.99] | 0.83x (0.83x) [1.00] | 3.55 (3.55) |
| id | 3 | 2.51x (2.55x) [0.99] | 2.45x (2.52x) [0.97] | 2.11x (2.08x) [1.01] | 1.39x (1.37x) [1.02] | 3.42 (3.43) |
| id | 5 | 3.23x (3.28x) [0.99] | 2.91x (2.92x) [1.00] | 2.22x (2.30x) [0.97] | 1.34x (1.35x) [0.99] | 4.57 (4.58) |
| id | 7 | 3.77x (3.81x) [0.99] | 3.36x (3.37x) [1.00] | 2.40x (2.41x) [1.00] | 1.27x (1.29x) [0.99] | 5.49 (5.49) |
| near-id | 3 | 2.43x (2.47x) [0.99] | 2.26x (2.37x) [0.95] | 1.96x (1.95x) [1.00] | 1.29x (1.28x) [1.01] | 3.41 (3.40) |
| near-id | 5 | 3.05x (3.12x) [0.98] | 2.65x (2.75x) [0.96] | 2.13x (2.10x) [1.02] | 1.23x (1.23x) [1.00] | 4.54 (4.53) |
| near-id | 7 | 3.50x (3.57x) [0.98] | 3.04x (3.11x) [0.98] | 2.14x (2.17x) [0.98] | 1.15x (1.17x) [0.99] | 5.36 (5.35) |
| ood-task | 3 | 1.42x (1.43x) [0.99] | 1.33x (1.32x) [1.01] | 1.14x (1.15x) [0.99] | 0.92x (0.91x) [1.02] | 1.92 (1.92) |
| ood-task | 5 | 1.46x (1.47x) [0.99] | 1.28x (1.30x) [0.99] | 1.06x (1.07x) [0.99] | 0.79x (0.80x) [0.99] | 2.02 (2.02) |
| ood-task | 7 | 1.46x (1.48x) [0.99] | 1.32x (1.32x) [1.00] | 1.00x (1.00x) [1.00] | 0.70x (0.71x) [0.99] | 2.05 (2.05) |
| ood-language | 3 | 1.28x (1.29x) [0.99] | 1.31x (1.31x) [1.00] | 1.17x (1.19x) [0.98] | 0.83x (0.82x) [1.02] | 1.72 (1.71) |
| ood-language | 5 | 1.29x (1.31x) [0.98] | 1.25x (1.25x) [1.00] | 0.99x (1.04x) [0.95] | 0.64x (0.64x) [1.01] | 1.77 (1.78) |
| ood-language | 7 | 1.30x (1.32x) [0.99] | 1.25x (1.23x) [1.02] | 0.98x (1.01x) [0.98] | 0.53x (0.52x) [1.01] | 1.81 (1.81) |

## Best k per load (runner-up within 3% = tie)

| Group | C=1 live / controlled | C=8 live / controlled | C=32 live / controlled | C=128 live / controlled |
|---|---|---|---|---|
| all | k7 / k7 | k7 / k7 | k3≈k7 / k3≈k5 | k3 / k3 |
| id | k7 / k7 | k7 / k7 | k7 / k7 | k3 / k3≈k5 |
| near-id | k7 / k7 | k7 / k7 | k7≈k5 / k7 | k3 / k3 |
| ood-task | k7≈k5 / k7≈k5 | k3≈k7 / k7≈k3 | k3 / k3 | k3 / k3 |
| ood-language | k7≈k5 / k7≈k5 | k3 / k3 | k3 / k3 | k3 / k3 |

## Cells within ±7% of controlled

| k | Cells | Within | Median | Range |
|---|---|---|---|---|
| 3 | 60 | 58 | 1.00 | 0.87–1.06 |
| 5 | 60 | 54 | 0.99 | 0.88–1.07 |
| 7 | 60 | 58 | 0.99 | 0.88–1.13 |

## Anchors against the 2026-11-05 live campaign (gateway route)

| Group | C | K3 now | K3 Nov 5 | ratio | plain tok/s now | Nov 5 | ratio |
|---|---|---|---|---|---|---|---|
| all | 1 | 1.78x | 1.77x | 1.00 | 171 | 167 | 1.03 |
| all | 8 | 1.73x | 1.69x | 1.03 | 1022 | 1000 | 1.02 |
| all | 32 | 1.51x | 1.45x | 1.04 | 2691 | 2643 | 1.02 |
| all | 128 | 1.06x | 1.05x | 1.01 | 6453 | 6314 | 1.02 |
| id | 1 | 2.51x | 2.53x | 0.99 | 172 | 168 | 1.02 |
| id | 8 | 2.45x | 2.41x | 1.02 | 1092 | 1083 | 1.01 |
| id | 32 | 2.11x | 2.07x | 1.02 | 3090 | 3056 | 1.01 |
| id | 128 | 1.39x | 1.39x | 0.99 | 7408 | 7346 | 1.01 |
| near-id | 1 | 2.43x | 2.32x | 1.05 | 171 | 166 | 1.03 |
| near-id | 8 | 2.26x | 2.03x | 1.11 | 982 | 970 | 1.01 |
| near-id | 32 | 1.96x | 1.58x | 1.24 | 2650 | 2647 | 1.00 |
| near-id | 128 | 1.29x | 1.22x | 1.06 | 6455 | 6436 | 1.00 |
| ood-task | 1 | 1.42x | 1.43x | 1.00 | 167 | 164 | 1.02 |
| ood-task | 8 | 1.33x | 1.32x | 1.01 | 971 | 966 | 1.01 |
| ood-task | 32 | 1.14x | 1.18x | 0.97 | 2287 | 2206 | 1.04 |
| ood-task | 128 | 0.92x | 0.94x | 0.99 | 4110 | 4058 | 1.01 |
| ood-language | 1 | 1.28x | 1.29x | 0.99 | 172 | 167 | 1.03 |
| ood-language | 8 | 1.31x | 1.32x | 1.00 | 1023 | 975 | 1.05 |
| ood-language | 32 | 1.17x | 1.16x | 1.00 | 2681 | 2621 | 1.02 |
| ood-language | 128 | 0.83x | 0.83x | 1.00 | 7572 | 7210 | 1.05 |

## Per slice

| Slice | Class | C | k3 live (ctrl) | k5 live (ctrl) | k7 live (ctrl) |
|---|---|---|---|---|---|
| math-gsm8k | id | 1 | 2.77x (2.81x) | 3.83x (3.89x) | 4.74x (4.80x) |
| math-gsm8k | id | 8 | 2.76x (2.75x) | 3.52x (3.61x) | 4.30x (4.40x) |
| math-gsm8k | id | 32 | 2.38x (2.38x) | 2.68x (2.87x) | 3.08x (3.10x) |
| math-gsm8k | id | 128 | 1.44x (1.42x) | 1.44x (1.45x) | 1.41x (1.43x) |
| multi-turn | id | 1 | 2.15x (2.20x) | 2.50x (2.56x) | 2.76x (2.79x) |
| multi-turn | id | 8 | 2.12x (2.18x) | 2.16x (2.22x) | 2.34x (2.35x) |
| multi-turn | id | 32 | 1.79x (1.79x) | 1.64x (1.80x) | 1.77x (1.79x) |
| multi-turn | id | 128 | 1.23x (1.22x) | 1.14x (1.14x) | 1.03x (1.04x) |
| opb | id | 1 | 2.46x (2.48x) | 3.09x (3.11x) | 3.46x (3.49x) |
| opb | id | 8 | 2.34x (2.50x) | 2.96x (2.76x) | 3.22x (3.07x) |
| opb | id | 32 | 2.08x (2.02x) | 2.24x (2.19x) | 2.27x (2.25x) |
| opb | id | 128 | 1.43x (1.45x) | 1.40x (1.41x) | 1.31x (1.33x) |
| probe-humaneval | id | 1 | 2.70x (2.75x) | 3.66x (3.71x) | 4.45x (4.52x) |
| probe-humaneval | id | 8 | 2.64x (2.70x) | 3.18x (3.27x) | 3.92x (4.05x) |
| probe-humaneval | id | 32 | 2.23x (2.19x) | 2.48x (2.47x) | 2.69x (2.68x) |
| probe-humaneval | id | 128 | 1.45x (1.40x) | 1.42x (1.43x) | 1.39x (1.40x) |
| arena-hard-clean | near-id | 1 | 2.22x (2.23x) | 2.60x (2.63x) | 2.79x (2.82x) |
| arena-hard-clean | near-id | 8 | 2.19x (2.25x) | 2.43x (2.48x) | 2.65x (2.69x) |
| arena-hard-clean | near-id | 32 | 1.95x (1.98x) | 2.05x (2.03x) | 1.96x (2.03x) |
| arena-hard-clean | near-id | 128 | 1.33x (1.29x) | 1.15x (1.16x) | 1.01x (1.01x) |
| code-multi | near-id | 1 | 2.59x (2.62x) | 3.37x (3.40x) | 3.93x (3.98x) |
| code-multi | near-id | 8 | 2.43x (2.66x) | 2.91x (3.15x) | 3.63x (3.75x) |
| code-multi | near-id | 32 | 2.19x (2.15x) | 2.46x (2.36x) | 2.44x (2.50x) |
| code-multi | near-id | 128 | 1.40x (1.39x) | 1.39x (1.37x) | 1.30x (1.32x) |
| json-schema | near-id | 1 | 2.50x (2.57x) | 3.24x (3.39x) | 3.90x (4.04x) |
| json-schema | near-id | 8 | 2.17x (2.22x) | 2.62x (2.65x) | 2.91x (2.98x) |
| json-schema | near-id | 32 | 1.76x (1.75x) | 1.92x (1.93x) | 2.04x (2.02x) |
| json-schema | near-id | 128 | 1.15x (1.16x) | 1.17x (1.18x) | 1.16x (1.18x) |
| lang-ara | ood-language | 1 | 1.08x (1.07x) | 1.04x (1.10x) | 1.10x (1.11x) |
| lang-ara | ood-language | 8 | 1.13x (1.11x) | 1.02x (1.10x) | 1.13x (1.14x) |
| lang-ara | ood-language | 32 | 1.02x (1.18x) | 0.88x (1.00x) | 0.90x (1.03x) |
| lang-ara | ood-language | 128 | 0.76x (0.81x) | 0.62x (0.61x) | 0.52x (0.51x) |
| lang-deu | ood-language | 1 | 1.21x (1.22x) | 1.22x (1.22x) | 1.20x (1.21x) |
| lang-deu | ood-language | 8 | 1.19x (1.14x) | 1.19x (1.14x) | 1.13x (1.12x) |
| lang-deu | ood-language | 32 | 1.11x (1.06x) | 0.86x (0.91x) | 0.86x (0.86x) |
| lang-deu | ood-language | 128 | 0.79x (0.74x) | 0.59x (0.57x) | 0.49x (0.48x) |
| lang-hin | ood-language | 1 | 1.21x (1.24x) | 1.22x (1.23x) | 1.26x (1.28x) |
| lang-hin | ood-language | 8 | 1.23x (1.25x) | 1.13x (1.21x) | 1.09x (1.12x) |
| lang-hin | ood-language | 32 | 1.10x (1.11x) | 1.00x (0.96x) | 0.91x (0.92x) |
| lang-hin | ood-language | 128 | 0.80x (0.77x) | 0.61x (0.60x) | 0.50x (0.49x) |
| lang-spa | ood-language | 1 | 1.47x (1.49x) | 1.52x (1.54x) | 1.52x (1.54x) |
| lang-spa | ood-language | 8 | 1.65x (1.63x) | 1.61x (1.50x) | 1.59x (1.41x) |
| lang-spa | ood-language | 32 | 1.35x (1.33x) | 1.20x (1.21x) | 1.19x (1.15x) |
| lang-spa | ood-language | 128 | 0.94x (0.93x) | 0.76x (0.74x) | 0.62x (0.62x) |
| lang-zho | ood-language | 1 | 1.45x (1.46x) | 1.49x (1.50x) | 1.49x (1.51x) |
| lang-zho | ood-language | 8 | 1.42x (1.47x) | 1.37x (1.35x) | 1.39x (1.38x) |
| lang-zho | ood-language | 32 | 1.28x (1.30x) | 1.07x (1.15x) | 1.11x (1.10x) |
| lang-zho | ood-language | 128 | 0.88x (0.85x) | 0.64x (0.67x) | 0.53x (0.54x) |
| chat | ood-task | 1 | 1.54x (1.55x) | 1.66x (1.66x) | 1.66x (1.67x) |
| chat | ood-task | 8 | 1.27x (1.26x) | 1.21x (1.24x) | 1.32x (1.31x) |
| chat | ood-task | 32 | 1.05x (1.06x) | 0.98x (1.00x) | 0.95x (0.94x) |
| chat | ood-task | 128 | 0.91x (0.91x) | 0.78x (0.79x) | 0.70x (0.71x) |
| summarization | ood-task | 1 | 1.44x (1.45x) | 1.46x (1.48x) | 1.47x (1.48x) |
| summarization | ood-task | 8 | 1.39x (1.36x) | 1.35x (1.36x) | 1.35x (1.36x) |
| summarization | ood-task | 32 | 1.20x (1.20x) | 1.15x (1.16x) | 1.10x (1.11x) |
| summarization | ood-task | 128 | 1.03x (1.02x) | 0.94x (0.96x) | 0.87x (0.89x) |
| translate-from-en | ood-task | 1 | 1.29x (1.30x) | 1.29x (1.30x) | 1.29x (1.31x) |
| translate-from-en | ood-task | 8 | 1.33x (1.33x) | 1.28x (1.29x) | 1.28x (1.29x) |
| translate-from-en | ood-task | 32 | 1.19x (1.19x) | 1.05x (1.06x) | 0.96x (0.96x) |
| translate-from-en | ood-task | 128 | 0.83x (0.81x) | 0.67x (0.67x) | 0.57x (0.56x) |
