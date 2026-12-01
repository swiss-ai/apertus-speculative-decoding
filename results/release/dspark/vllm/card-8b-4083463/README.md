# Apertus 1.5 8B DSpark card launcher smoke

Clariden job **4083463** completed successfully in 354 s on one four-GPU GH200
node (`nid006059`, 0.393 allocated GPU-hours). Both commands began at the
public `serve-dspark.sh` entrypoint, with the same vLLM source and four applied
patches as the Dockerfile. The Clariden squashfs was already present and the
drafter and target came from the frozen project model directories. The
portable Docker build and a private Hub redownload require separate
verification.
[Launch and allocation](8b-card-20261201T175352Z.provenance.txt.gz) ·
[Engine image digest](8b-card-20261201T175352Z.image.sha256) ·
[Launcher argv](8b-card-20261201T175352Z/a/) ·
[Frozen assets](8b-card-20261201T175352Z/identities.json)

| Profile | k | Matched probe | Accepted proposals | Draft steps | Accepted length |
| --- | ---: | --- | ---: | ---: | ---: |
| `8b-off` | 3 | 64/64, cap 384 | 13,706 | 4,981 | 3.752 |
| `8b-on` | 7 | 64/64, cap 1,024 | 40,077 | 8,443 | 5.747 |

Both probes used the same 64 math and HumanEval records, C=8, temperature 0
and an explicit thinking mode. Each arm had one deployment. The positive
draft and accepted-token deltas verified that running the card launcher uses
the configured DSpark head. The test collected acceptance with the matching
request mode and also archived the cross-mode probe. The separate
[calibrated greedy evidence](../reference-8b-4083376/README.md) covers the
output comparison to restarted plain controls.
[Acceptance summary](8b-card-20261201T175352Z/acceptance-summary.json)

The mirror retains the original no-text request records, metrics, and
provenance. Metrics snapshots and the allocation receipt are lossless gzip
files, with their original hashes in `8b-card-shareable-4083463.sha256`.
Verify the stored copies with `sha256sum -c SHA256SUMS`. The shareable
source archive SHA256 was
`7a0ff78615298b7c3348e6fee5d6324d86a06a58304c50034f1d52207614895e`.
