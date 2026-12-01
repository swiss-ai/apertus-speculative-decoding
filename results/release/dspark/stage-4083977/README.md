# Verified DSpark upload payloads on Clariden

Job `4083977` on the CPU transfer partition finished in 393 seconds. It staged the three candidates from source revision `f3dea9cfa7b3de273b8424249bb162cd1a676960`. Each manifest entry passed a checksum during the copy and a second full read after staging. The three resulting checksum inventories also match an independent reconstruction from the Git manifests. [Staging script](stage.sbatch) · [Job log](stage.log) · [Pinned manifests](https://github.com/swiss-ai/apertus-speculative-decoding/tree/f3dea9cfa7b3de273b8424249bb162cd1a676960/release/dspark)

| Directory | Verified payload files | SHA-256 of SHA256SUMS | File receipts |
|---|---:|---|---|
| 8b-off | 22 | `e7007d30c159935f730b5e36c2671f6bc42d163faa3248c9376da872d7550ffc` | [SHA256SUMS](8b-off.sha256) · [second read](8b-off.verified) |
| 8b-on | 22 | `1d5c1fcb3ffa626b8a46e2ef0525c60b5c57d630685072a0d1fec4ad5e803eba` | [SHA256SUMS](8b-on.sha256) · [second read](8b-on.verified) |
| 70b-off | 53 | `172ad5cdc04bd53de14348d4010047971beaeae01b0b771581388a056eb0895f` | [SHA256SUMS](70b-off.sha256) · [second read](70b-off.verified) |

The three directories are under `/iopsstor/scratch/cscs/faruk_zahiragic/dspark-release-20261201/stage-f3dea9cfa7b3de273b8424249bb162cd1a676960/`. They contain the upload files and each repository’s `SHA256SUMS`. The linked checksums and Slurm receipts apply to project storage. Hugging Face upload and download receipts will identify the corresponding Hub commits. [Staging and release procedure](../../../../docs/release/dspark/hub.md)
