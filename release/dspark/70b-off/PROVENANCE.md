# Apertus 1.5 70B DSpark training and serving provenance

This thinking-off head is the 10-epoch export from Beverin run
`opb-thinkoff-16n-alps-10epoch-20261107T134658Z` at global step 81,795.
[Export provenance](https://github.com/swiss-ai/apertus-speculative-decoding/tree/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/export-e10)

| Artifact | Contents |
|---|---|
| [`config.json`](config.json) and [`checkpoint_sha256.txt`](checkpoint_sha256.txt) | The original inference configuration and hashes of both inference files |
| [`training_state.json`](training_state.json), [`verified-finite.json`](verified-finite.json) and [`export-report.json`](export-report.json) | The final training step, finiteness record and export job |
| [`val_metrics.json`](val_metrics.json) | Trainer validation after epoch 10, including expected acceptance length of 5.126 tokens per step |
| [`run-provenance/`](run-provenance/) | Training configuration, command, patch, rollback ledger and deployment records |
| [`run-provenance/deployment-767699/`](run-provenance/deployment-767699/) and [`run-provenance/deployment-768426/`](run-provenance/deployment-768426/) | Final training and validation allocations, including their dataset metadata hashes and Speculators vLLM hidden-state extraction command, target weights hashes and patch record from node 0 |

The trainer used 16 MI300 nodes with two extraction GPUs and two FSDP
trainer ranks per node. The ten-epoch run used 24,191 allocated GPU-hours
across 46 allocations. [Trainer implementation](https://github.com/swiss-ai/apertus-speculative-decoding/tree/b7939dd9e42bc353be54e8dac04218b147502dbb/methods/dspark/beverin)

## Serving evaluation

The measured target was `swiss-ai/Apertus-v1.5-70B` at revision
`aeba489e0809b4d72f8fc69701af66cd545f7ec3` with tensor parallelism 4.
The three arms ran on Clariden GH200 nodes with Swiss AI vLLM
`0.23.1rc1.dev1029+ga601a9d99` and container digest
`f5fc017ff794fa8d80b73dd9a788028a1872dbfc2e21c0de043fb7738c11a0b5`.
The DSpark arms used checkpoint manifest digest
`b3107c84eb21490e4435bac198dedce545ae026b9738da6238dede9652c7a297`,
computed from the ordered config and weight file hashes. All three arms used
the workload SHA-256
`4ae355cea0e11184927ccf70c6742a342f01c5ff88ff52817d90ac7a402d3e3b`.
[Sweep specification and reproduction code](https://github.com/swiss-ai/apertus-speculative-decoding/tree/75657ba6d18a23c052b1713b208f8fff5561642a/experiments/system-70b/dspark-10ep-task-speed)

- Applied patches in recorded order.
  [Image token](https://github.com/swiss-ai/apertus-speculative-decoding/blob/98c84e38cf1073455d39af30a40f6f90db62d6e4/serving/patches/vllm-apertus-image-token.patch),
  [auxiliary layers](https://github.com/swiss-ai/apertus-speculative-decoding/blob/98c84e38cf1073455d39af30a40f6f90db62d6e4/serving/patches/vllm-apertus-eagle3-aux-layers.patch),
  [EAGLE model wrapper](https://github.com/swiss-ai/apertus-speculative-decoding/blob/98c84e38cf1073455d39af30a40f6f90db62d6e4/serving/patches/vllm-apertus-eagle-mrv2-inner.patch),
  [DSpark model wrapper](https://github.com/swiss-ai/apertus-speculative-decoding/blob/98c84e38cf1073455d39af30a40f6f90db62d6e4/serving/patches/vllm-apertus-dspark-mrv2-inner.patch),
  [DSpark anchor layout](https://github.com/swiss-ai/apertus-speculative-decoding/blob/98c84e38cf1073455d39af30a40f6f90db62d6e4/serving/patches/vllm-apertus-dspark-anchor-layout.patch)
- Resolved launch commands, cell metadata and summaries.
  [Plain](https://github.com/swiss-ai/apertus-speculative-decoding/tree/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/sweeps/dspark-10ep-task-speed-plain-20261201T091314Z),
  [DSpark k=3](https://github.com/swiss-ai/apertus-speculative-decoding/tree/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/sweeps/dspark-10ep-task-speed-k3-20261201T091427Z),
  [DSpark k=7](https://github.com/swiss-ai/apertus-speculative-decoding/tree/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/sweeps/dspark-10ep-task-speed-k7-20261201T091431Z)
- Summary for all 28 slices and the matched-prompt comparison with the 8B head.
  [70B report](https://github.com/swiss-ai/apertus-speculative-decoding/blob/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/report-20261201/REPORT.md),
  [70B results JSON](https://github.com/swiss-ai/apertus-speculative-decoding/blob/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/report-20261201/results.json),
  [matched comparison](https://github.com/swiss-ai/apertus-speculative-decoding/blob/5620595510bd2c9398c391bdd491ef8a05a1dd31/results/70b/task-speed/report-20261201/70b-vs-8b-same-prompts.md)

The [downloadable raw measurements](benchmark/shareable-metrics.tar.gz) retain 3,612 request timing records, the before/after Prometheus snapshots and the metric time series for all 174 cells, including the prewarm cells. File contents match the project archive byte for byte. Each request's completion is represented by its SHA-256 and token count. Source prompts and response text stay in project storage. Match each path to its cell metadata and summary at the three pinned sweep links above. Archive SHA-256 is `309c586ed398eb11fa28ac3c9061376460c57d026c4dba53356ea93c36577eb7`. [Original archive checksum](https://github.com/swiss-ai/apertus-speculative-decoding/blob/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/dspark-10ep-task-speed-20261201-raw.tar.gz.sha256)
