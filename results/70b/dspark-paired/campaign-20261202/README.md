# Apertus-v1.5-70B TP4 paired DSpark campaign

The study compares the epoch-10 thinking-off head with independently served plain Apertus-v1.5-70B. It uses the same four-GH200 node within each allocation. The decision requires at least 1.10× throughput on thinking-on reasoning traffic, a deployment-level 95% interval excluding parity, passing calibrated greedy correctness, and p95 TTFT and TPOT within 10% of plain. A five-point quality or final-answer completion drop triggers review. The planned measurements and operating rules are in the [campaign harness](../../../../experiments/system-70b/dspark-paired/README.md).

## Native-template smoke

The initial allocation proved that the plain endpoint rendered two distinct 83-token prompt sequences with the pinned native template. The synthetic arithmetic probe produced 147 output tokens with thinking off and 419 with thinking on. Both requests stopped naturally, returned the expected answer, and reported exact token usage. The thinking-on result contained a reasoning segment. These are smoke observations.

| Job | Stage | Account | Node | State | Allocated GPU-hours |
|---|---|---|---|---|---:|
| 4088643 | Native smoke, first attempt | d_research_serving | nid007651 | Failed at k=3 startup | 1.070 |
| 4088841 | Native smoke retry | d_research_serving | Pending at submission | Submitted | Pending |

Two plain TP worker processes retained GPU allocations after the plain API exited in 4088643. The k=3 launch found only 17.86 GiB free on each affected GPU against a 76 GiB startup budget. The retry uses a bounded GPU memory drain check between engines and cleans up surviving processes from that deployment. The memory utilization settings and DSpark runtime pins carry over.

The first smoke ran `d198fda1ca7fe5989c3830519a5d522bf8dab7da`. The retry runs `f9db7c0e155fa794c0b1b764983a6ed32b4953b5`. Timed-stage code is `b704f9f975212bb99e4c6219063f61985d0918ca`, which integrates shared client and analysis source `12e86cbdb85c146795f20791c548d28f9e136337`. The frozen six-slice corpus SHA-256 is `31d85972fe923b464c846ecc8ca01ee7d3722e9adcd9de8a1ba6a10a50809e0b`.

The controller admits timing after the retry completes both native mode checks, both GPU drain checks, and the runtime recheck. On Clariden, the controller log and preserved smoke attempts are under `/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark-paired-70b`. The first attempt contributed zero timed cells. Its accounting covers 963 elapsed seconds on four allocated GPUs. The earlier k-grid jobs 4083894–4083897 and 4083971 belong to the historical comparison.
