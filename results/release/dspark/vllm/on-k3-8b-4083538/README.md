# Apertus 1.5 8B thinking-on DSpark fallback at k=3

Clariden job **4083538** completed in 668 seconds on a four-GPU GH200
node (`nid006252`, 0.742 allocated GPU-hours). The calculation uses
the two restarted plain controls and the same six thinking-on
greedy smoke cases as the [k=7 test](../reference-8b-4083376/README.md).
Each arm served both greedy repeats at a 384-token cap in both
deployments. [Frozen identities](8b-on-k3-20261201T180217Z/identities.json) ·
[Launch receipt](8b-on-k3-20261201T180217Z.provenance.txt.gz)

All four k=3 comparisons to plain matched exactly on 1/6 cases, and both
calibrations failed on all four comparisons. Plain matched 6/6 within
and across deployments. DSpark matched 6/6 within each deployment and
0/6 across deployments. The worst prefix fraction was 0.0183, the
largest normalized edit distance was 0.6077, and all compared outputs
had the same token count. Reducing the thinking-on draft from seven
tokens to three did not resolve greedy divergence.
[Calibrated reports](8b-on-k3-20261201T180217Z/calibrated/) ·
[Greedy summary](8b-on-k3-20261201T180217Z/greedy-summary.json)

The matched math and HumanEval thinking-on probe completed 64/64 requests
at C=8 with a 1,024-token cap. It accepted 33,856 of 39,975 proposals
(84.69%) across 13,325 steps, for an accepted length of 3.541.
The pinned k=7 card command measured 5.747 in its matching probe.
Keep k=7 as the tested thinking-on performance setting and disclose
the greedy differences at both settings.
[Acceptance data](8b-on-k3-20261201T180217Z/acceptance-summary.json) ·
[k=7 card launch](../card-8b-4083463/README.md)

The [original checksums](cluster-originals.sha256) also cover the input
records, decoded captures and logs on Clariden. The shareable archive
SHA256 was
`297ee96c26714bb87ae2d77244423c47968e7fe551ff06d12bcc049853fdd043`.
Verify this mirror with `sha256sum -c SHA256SUMS`.
