# Apertus 1.5 70B thinking-off DSpark card launcher at TP4

The first plain and DSpark deployments in Clariden job **4083439**
completed on one four-GPU GH200 node. The job reached its 45-minute time
limit while the second plain deployment was starting. Neither planned
second-deployment capture was collected. The job used 3.020 allocated
GPU-hours. [Slurm accounting](slurm-accounting.psv) ·
[Launch receipt](70b-card-20261201T175201Z.provenance.txt.gz) ·
[Frozen model and workload identities](70b-card-20261201T175201Z/identities.json)

The DSpark server used the card entry point with the frozen epoch-10 head
and the pinned Swiss AI vLLM container at TP4, k=3 and 131,072 context
tokens. The two probes set thinking off, concurrency 8, temperature 0
and a 384-token cap. All 32 requests across the two plain cells and two
DSpark cells completed. Positive draft and acceptance counters
confirmed that the launcher used the configured head. [Resolved arms and
raw probe cells](70b-card-20261201T175201Z/a/)

| Probe | Plain completion tokens/s | DSpark completion tokens/s | DSpark accepted proposals / draft steps | Accepted length |
| --- | ---: | ---: | ---: | ---: |
| HumanEval | 315.07 | 903.21 | 860 / 318 | 3.704 |
| Math | 432.33 | 1,188.07 | 1,800 / 670 | 3.687 |

Pooled across both DSpark cells, 2,660 of 2,964 proposals were accepted
over 988 draft steps. Accepted length was 3.692, including the target
token. These two eight-request probes verify operation of the
command. The [28-slice benchmark](https://github.com/swiss-ai/apertus-speculative-decoding/blob/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/report-20261201/REPORT.md)
provides the performance estimates across workloads and loads.

The first deployment generated six greedy smoke cases twice per arm:
one case each from math, HumanEval, English, German, multi-turn and
JSON-schema. Both repeats matched 6/6 within the plain arm and 6/6
within the DSpark arm. Each plain-versus-DSpark pair matched 3/6.
The worst common-prefix fraction was 0.1332, the largest normalized edit
distance was 0.6087 and the largest absolute length difference was 128
output tokens. These comparisons establish greedy output differences
against repeated plain controls. The across-restart calibration has an
incomplete control set because of the timeout.
[Greedy comparisons](same-deployment-correctness/)

The mirror retains the measured requests with decoded output removed
and the completion hash preserved. The original captures, input
records and serving logs remain on Clariden. The
[original checksums](cluster-originals.sha256) cover those files and
the source measurements. The shareable archive SHA256 was
`33e069c9bfaf5d8439904cc6e7d99d47bbe3c1a9ad624046424f354cfb2bfe26`.
Verify this mirror with `sha256sum -c SHA256SUMS`.
