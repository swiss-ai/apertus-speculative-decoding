# Thinking-disabled tool use on Apertus 1.5 8B

We expect little benefit from a second epoch-10 drafter. Short structured calls
could change this. Test plain twice and both training modes at k=3 and k=7 on
one GH200 per server with BF16, TP1 and thinking explicitly disabled. Keep
each paired block on one GPU. Use the December paired manifest (d0d41af),
the updated template and final PR 22 parsers. Run the earlier parsers on
plain separately. Supplementary probes never enter BFCL scores.

Screen on two reversed blocks of independent synthetic tool tasks. Pick each
head's k by C32 correct calls/s, preferring k=3 within 5% of the faster rate.
Freeze selections and pilot projections before eight independently restarted
blocks on all 2,501 BFCL single-turn reference tasks at C1 and C32. Include
failures in elapsed time. Only complete checker-passing call sets earn credit.
Compare matched and independently selected lengths. Separately evaluate all
4,441 BFCL v3 cases at both loads on all six deployments (0.001 requested,
0.01 effective). Group related scenarios in paired stratified resampling.

Require a selected C32 specialist gain of at least 10% with the two-sided 95%
interval excluding parity. Require one-sided 95% accuracy bounds above −2 pp
versus both plain and competitor, at most 10% p95 TTFT, TPOT and E2E
regression, ≥99% transport, full token accounting, valid counters and the
paired calibrated greedy gate including a restarted plain control. Hold for
unexplained correctness failures. Favor one general head only if it passes
and the specialist's upper bound is below 10%. Otherwise report inconclusive.

Prioritize ongoing speculative decoding research. Check Slurm before submitting,
use reduced job priority and fresh attempt paths. Keep all decoded captures,
logs, BFCL inputs and tool results on Clariden. No model or Slack publication.
