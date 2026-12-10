# Fresh development selections frozen December 10, 2026

All 32 additional prompts in each workload contributed on both targets. Four-fold prompt-grouped validation selected **draft confidence on 4B** and **calibrated confidence on 8B**. These choices match the earlier exploratory selections. The development freeze completed at 18:46 CET, before either target was evaluated on the fresh confirmation split.

| Target | Out-of-fold request-steps | Selected predictor | Mean depth Brier | Drafts kept at width 8 | D-cut at width 8 | Smallest matching development budget |
|---|---:|---|---:|---:|---:|---:|
| Qwen3-4B | 3,283 | D-cut confidence | 0.07710 | 15,615 | 15,615 | 8 |
| Qwen3-8B | 3,006 | Calibrated confidence | 0.07931 | 15,183 | 15,190 | 9 |

Calibration on 8B fell seven accepted drafts short of D-cut at width eight. The next integer budget kept 16,006 drafts. This rule compares committed tokens per step by adding the same anchor count to both policies. Each out-of-fold sample was scored by a fit that excluded its prompt. [Fit summaries and provenance](../predictor-independent-4152382/README.md) · [Frozen task membership and eligibility](../length-replay-20261210/README.md)

The freeze binds the task manifest, scorer checkpoints, fold files and fit-summary digests for both targets. Clariden job 4152383 consumed 664 allocated CPU-seconds and zero GPU-hours. The protected per-workload cohort files for all and reference-stable steps are in `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/dscale-length-report/runs/4152383/freeze`. The archive manifest SHA256 is `51a2454a995a65d00e8179b64b38acf97fe0ef1232c9ecbe6f5b35d18b54796d`. [Freeze receipt](freeze.json) · [Submission](submit-command.txt) · [Accounting](accounting.psv) · [Archive manifest](archive-files.sha256)
