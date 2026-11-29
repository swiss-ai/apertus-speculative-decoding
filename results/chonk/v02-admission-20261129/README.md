# Longer Chonk draft windows admit fewer simultaneous rollouts

On the v0.2 target, each GH200 admitted 64 requests with plain decoding and 54, 43, 37 or 27 with snapshot DSpark at draft lengths 3, 4, 5 or 7. All four engines agreed on every full-offer observation in the first ten seconds. This closely reproduces the shape of Yu's earlier v0.1 measurement, which admitted 64, 53, 43, 36 and 27 under its own cache and routing settings.

![Requests running per GPU during the initial full-offer window](admission.png)

| Draft length | Initial running / queued per GPU | Running per node | Configured KV tokens per engine | Attention page length |
|---|---:|---:|---:|---:|
| Plain | 64 / 0 | 256 | 701,062 | 1,072 |
| 3 | 54 / 10 | 216 | 319,580 | 1,104 |
| 4 | 43 / 21 | 172 | 292,010 | 1,120 |
| 5 | 37 / 27 | 148 | 272,165 | 1,120 |
| 7 | 27 / 37 | 108 | 233,016 | 1,152 |

Job 4065643 deployed all five variants consecutively on nid005397, four GH200s at TP1 × DP4 × EP4. Each had an explicit 17,179,869,184-byte cache budget per GPU, FP8 KV, BF16 weights, prefix caching off and a 16,384-token context. We used Yu's original ten-file overlay and the full-set v0.2 drafter for each speculative deployment. Each run used development round 6 at T=1, including all 120 forbidden token IDs. Each engine received 64 requests via explicit rank headers. The sampling client retained the original generation limit, observed the first 35 seconds and closed the streams. HTTP and mask canaries passed in all five arms. These probes measure initial admission. The full-round deployments measure time to the last response.

We retained only scrapes which ended within ten seconds of dispatch and showed 64 running plus waiting per engine. There were 14, 16, 12, 11 and 16 simultaneous full-offer observations across all four ranks. Running counts were constant across all these observations. The startup logs reported up to 6.45% layer padding for plain and up to 12.90% and 36.36% for two groups in the speculative configurations. The exported scheduler block counts have different accounting from the handover's physical-block table. The measured running and waiting counts give the direct admission comparison. [Per-rank readings and cache configurations](summary.json) · [Historical allocator study](../../../docs/chonk-admission.md)

The five deployments used 1.738 GPU-hours (four GPUs for 1,564 s). The associated CPU archive used no GPUs. Two one-core checks of recurrent commit metadata also used this allocation, on CPU. The 35-second windows overlap no other GPU work on this node. The executed source is `5ace0a7ea3674e86c4137759bc85bcd6aeb606e9`. Each run retains the launch command, checkpoint hashes, image, source overlay and input hashes. The private Clariden project archive is at `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-admission-20261129/job-4065643`. Its manifest SHA-256 is `68055ffaa3454b5abb6800b08376c3bac72547bdfe3a36570d9a07b3aa48b77a`. [Checksums](remote-manifest.sha256) · [Slurm accounting](accounting.psv)
