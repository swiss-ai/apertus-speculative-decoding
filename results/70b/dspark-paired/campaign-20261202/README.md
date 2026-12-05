# Apertus-v1.5-70B TP4 paired DSpark campaign

The study compares the epoch-10 thinking-off head with independently served plain Apertus-v1.5-70B. It uses the same four-GH200 node within each allocation. The decision requires at least 1.10× throughput on thinking-on reasoning traffic, a deployment-level 95% interval excluding parity, passing calibrated greedy correctness, and p95 TTFT and TPOT within 10% of plain. A five-point quality or final-answer completion drop triggers review. The planned measurements and operating rules are in the [campaign harness](../../../../experiments/system-70b/dspark-paired/README.md).

## Native-template smoke

The plain and k=3 endpoints both rendered two distinct 83-token prompt sequences with the pinned native template. Each endpoint's synthetic arithmetic probe produced 147 output tokens with thinking off and 419 with thinking on. The requests stopped naturally, returned the expected answer, and reported exact token usage. The thinking-on results contained a reasoning segment. [Native admission record](admitted-smoke.json)

| Job | Stage | Account | Node | State | Allocated GPU-hours |
|---|---|---|---|---|---:|
| 4088643 | Native smoke, first attempt | d_research_serving | nid007651 | Failed at k=3 startup | 1.070 |
| 4088841 | Native smoke retry | d_research_serving | nid007653 | Passed | 1.480 |

Two plain TP worker processes retained GPU allocations after the plain API exited in 4088643. The k=3 launch found 17.86 GiB free on each affected GPU against a 76 GiB startup budget. The retry checked GPU memory after each engine and tracked processes from the deployment for cleanup. The plain and k=3 drains took 13.8 and 20.1 seconds respectively and passed with 2–3 MiB in use per GPU. Both attempts used the pinned DSpark runtime and 0.8 GPU memory utilization. The retry passed its target, head, and image digest recheck.

The first smoke ran `d198fda1ca7fe5989c3830519a5d522bf8dab7da`. The retry runs `f9db7c0e155fa794c0b1b764983a6ed32b4953b5`. Timed-stage code is `b704f9f975212bb99e4c6219063f61985d0918ca`, which integrates shared client and analysis source `12e86cbdb85c146795f20791c548d28f9e136337`. The frozen six-slice corpus SHA-256 is `31d85972fe923b464c846ecc8ca01ee7d3722e9adcd9de8a1ba6a10a50809e0b`.

The smoke stage used 2.550 allocated GPU-hours across both attempts. The earlier k-grid jobs 4083894–4083897 and 4083971 are historical comparisons.

## Screen

The controller admitted timing after 4088841 passed both native mode checks, both GPU drains, and its runtime recheck. It submitted screen blocks 1 and 2 as jobs 4089101 and 4089103 on the normal partition under `d_research_serving`. Each has an exclusive four-GH200 allocation and a 12-hour wall limit. Both were pending at the first queue check after submission.

The original account reached its group node limit. At 12:12 CET, Slurm test-only submissions of the same job script estimated starts of 22:29 under `d_research_serving` and 18:42 under `infra01`. The previous 70B plain restart 4083971 used `infra01`. The scheduler accepted changing both pending screen jobs to `infra01` and retained their job IDs. Each launch receipt records the account change command and the active scheduler account.

On December 3, the normal partition's 350-node group limit was holding both allocations. Test-only submissions at 12 and 8 hours gave the same normal-queue estimate at 10:26 CET. A full-cap projection based on December 1 step rates for the same six slices gave 7.69 hours before engine startup and calibration. It includes timed and warmup requests in both modes and models one generated token per speculative step. The current jobs request 12 hours. [December 1 measurements](../../task-speed/report-20261201/REPORT.md)

At 10:27 CET, identical 12-hour test-only submissions projected starts at 22:44 on normal and 16:46 on preemptable. Slurm accepted combined `normal,preemptable` eligibility on both pending IDs. The jobs charge `infra01` and have scheduler requeue disabled. The original launch receipts record the exact update, and their sibling scheduler records preserve the before and after fields.

Both original screen jobs started on preemptable and were interrupted during engine startup. The preserved outputs contain zero timed cell summaries. The controller preserved both interrupted attempts and submitted complete replacements on normal, including the plain timing arm and calibration restart.

| Block | Original job | Node | Elapsed seconds | Allocated GPU-hours | Replacement job |
|---|---:|---|---:|---:|---:|
| 1 | 4089101 | nid007547 | 175 | 0.194 | 4097099 |
| 2 | 4089103 | nid006993 | 172 | 0.191 | 4097100 |

The two preemptions used 0.386 GPU-hours combined. The replacement jobs charge `infra01` on normal and request 12 hours. Their pinned source is `58a2be4eaa782851d94614b8648539ab776c64fc`. Both were pending at the first confirmation of their launch receipts. The interrupted result and launch directories have job-specific paths, and their bytes and accounting enter the final archive.

The live result root is `/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b/results-20261202-paired`. The controller log is the sibling file `results-20261202-paired.preempt-controller.out`.

## Confirmation

All five jobs completed. The thinking-off-trained reference sped up thinking-on GSM8K and HumanEval by 4.77× at C=1 and 2.34× at C=32. Both configurations failed the calibrated greedy gate. The confirmation report includes the decision, complete paired measurements, visual and reproducibility records. [Confirmation report](confirm/README.md)
