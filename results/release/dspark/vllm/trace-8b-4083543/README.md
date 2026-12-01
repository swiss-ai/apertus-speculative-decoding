# First divergent token on Apertus 1.5 8B thinking-off at k=7

Clariden job **4083543** reran the first six frozen thinking-off
cases from [job 4083376](../reference-8b-4083376/README.md) with the same
engine, model snapshots, sampling flags and GPU assignments. It
completed in 341 seconds on one four-GPU GH200 node
(`nid006279`, 0.379 allocated GPU-hours). Each prompt was run with and
without top-5 log probability reporting. Both modes used identical
prompt token IDs across arms and produced identical completions within
each arm. The analysis retained only prompt ordinals, divergence
positions, relative ranks, scores and reference-match flags.
[Trace results](8b-off-k7-trace-20261201T180437Z/first-divergence.json) ·
[Server arguments](8b-off-k7-trace-20261201T180437Z/servers.json)

| Prompt ordinal | First difference, zero-based | Plain selected minus alternative | DSpark selected minus alternative |
| --- | ---: | ---: | ---: |
| 2 | 82 | 0.000 | 0.125 |
| 4 | 333 | 0.250 | 0.000 |
| 5 | 152 | 0.000 | 0.125 |
| 6 | 291 | 0.000 | 0.125 |

For all four differences, each server ranked the other server's
selected token second, and one server reported an exact tie. The
DSpark outputs matched all six original deployment-A hashes. The
plain outputs matched two of the six original hashes and changed on
the four cases shown. This establishes that the first choices were
near or at ties in these captures, and that the plain choices can
shift across this restart. The trace does not identify a specific
kernel or calculate verifier logits in higher precision.

The shareable archive SHA256 was
`6c674887b6883f51eea7aeaa002df9712ec0b1ee80a0c98ad9ccd1aadfe87d3b`.
The [original checksums](cluster-engine-logs.sha256) identify the engine
logs retained on Clariden. Verify this mirror with
`sha256sum -c SHA256SUMS`.
