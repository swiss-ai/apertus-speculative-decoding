# Chonk v0.2 five- and seven-token draft experiment

Does compact replay let Chonk start more requests and finish a group sooner at five and seven draft tokens? Does either length beat compact replay at three, the current reference? We expect the capacity gain over snapshots to grow with draft length. Batch time also depends on how many proposed tokens are accepted and the time to verify and recover their state.

## Configurations and controls

Run compact replay at three tokens and both snapshots and compact replay at five and seven. Use one four-GH200 node per comparison block, a 16 GiB cache limit per GPU, the same Chonk v0.2 target and matched full-set DSpark drafter, and the same matched KDA implementation. Keep TP1 × DP4 × EP4, FP8 target KV, BF16 weights, prefix caching disabled and a 16,384-token context. Use T=1, top-p=1, the archived 120-token mask, and the existing request seeds and prompt order. Record the cache geometry, actual token limits, deployment order, and rank routing alongside each comparison.

## Validation and measurement

1. Verify that each configuration selects the intended state and draft length. Compare the reconstructed recurrent state, convolution history and next-token scores with a serial calculation for every accepted draft length from zero to the configured maximum. Include short terminal windows and mixed accepted lengths. Check that model-serving counters record full-depth proposals and that the mask canary suppresses a known token. Record serial greedy self-repeats and compare first score divergences across methods.
2. Offer 64 requests to each GPU. Use only the first ten seconds of scrapes in which all 64 requests are accounted for on each rank. Report running and queued counts per rank, and configured cache capacity. Time fixed work at 1 and 16 requests per GPU with the same 121-token prompt, 256 generated tokens per request and matching sampling settings. Check that all ranks reach the intended load, then report elapsed time, tokens per second and draft acceptance.
3. Measure complete 256-answer batches using the existing request routing on development groups 6, 0, 2 and 4. Run the five configurations on group 6 twice and reverse the deployment order on the second repeat. Run each of the other groups once per configuration, for 25 complete batches and 6,400 responses. The primary metric starts at release of the client barrier and ends at the last completed answer. Check all request IDs, successes and mask counts. Report output length, accepted draft positions, preemptions, and the queueing and generation times for the last finisher. Record node IDs and startup order. Reserve groups 8–15 for the prior held-out policy evaluation.
4. Score all responses on Clariden with the pinned training-recipe grader. Compare paired score differences, resampling whole prompts for 95% intervals. Treat repeated samples from a prompt as one cluster. Include answer-cap rates and retain restricted text in private storage.

## Decision rules

At each new length report the per-rank change in initial admission and the paired percent reduction in batch time versus same-length snapshots. A capacity gain requires more initially running requests on each rank. Use the fixed-work timing to interpret gains and losses in full-batch timing.

Recommend five or seven over three only after correctness checks pass and all timing and score cells are available. Require a win in each of the two slow-group repeats and a mean proportional speed gain larger than the range between those two gains. Require a win in at least two of the three other groups and a lower summed time across all three. For the pooled answer-score comparison, require the lower end of its 95% interval to be at least −3 percentage points versus compact replay at three. This is an engineering acceptance margin for this experiment. If no longer length meets the criteria, retain three as the speed reference and report any same-length capacity gain.

## Provenance and reporting

Use the experiment branch and a fresh deployment directory for each job. Archive the source revision and overlay hashes, full commands, image digest, checkpoint and corpus digests, runtime settings, raw requests and scheduler metrics, logs and allocation accounting. Store restricted inputs and outputs in the private Clariden project store. Tabulate all successful, failed and retried cells and charge their full allocated GPU time. Prepare the Slack headline, chart and details for Faruk's review once the write-up and artifact receipts are ready.
