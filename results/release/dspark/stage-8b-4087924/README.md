# Verified 8B upload payloads with trainer-reported compute

Both updated 8B candidates were staged at revision `151c74e752dfb150efd521f72fea735ca926507b`. The new card and provenance note on each include the trainer’s Daint accounting and export method. The 70B inventory remained byte-identical and its verified upload directory is recorded in the [December 1 receipt](../stage-4083977).

Clariden step `4087924.0` completed with exit code 0 in 175 seconds on December 2. It used one CPU and zero GPUs in an existing allocation while the transfer partition drained. The stager checked every file as it copied it. A second full read passed all 44 checks. The two checksum inventories also matched an independent reconstruction from the Git manifests. [Script](stage.sbatch) · [Step log](stage.log) · [Pinned manifests](https://github.com/swiss-ai/apertus-speculative-decoding/tree/151c74e752dfb150efd521f72fea735ca926507b/release/dspark)

| Directory | Payload files | SHA-256 of SHA256SUMS | File receipts |
|---|---:|---|---|
| 8b-off | 22 | `b8cec8ada5ed4c1f3636f5fe662b31bcd4664fc26dad8304ff10659825fb4393` | [8b-off.sha256](8b-off.sha256) · [Second read](8b-off.verified) |
| 8b-on | 22 | `d84c66b696dd94bf1a8804a5df8435774211694ce101308ec2329742888a318b` | [8b-on.sha256](8b-on.sha256) · [Second read](8b-on.verified) |

The current 8B upload directories are `8b-off` and `8b-on` under `/iopsstor/scratch/cscs/faruk_zahiragic/dspark-release-20261202/stage-151c74e752dfb150efd521f72fea735ca926507b-job4087924/`. Each directory includes its own `SHA256SUMS`. [Private upload and independent Hub verification](../../../../docs/release/dspark/hub.md)
