# Apertus 1.5 8B native vLLM DSpark check

The comparison uses the November 30 ARM64 vLLM nightly (`94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1`, `0.34.1rc1.dev353+g94e09ea83`) with Transformers `5.24.1`, the pinned Apertus wrapper from Swiss AI PR #22 and the original thinking-off epoch-10 drafter. Both arms use the same model snapshots, the same GPU and a synthetic thinking-off request with three draft proposals per step. The treatment applies the DSpark wrapper and vocabulary loader patch. The control is expected to fail in the loader, and the treatment must generate tokens with positive draft and accepted-token counters. See the [source, commands and launch requirements](../../../../../serving/release/upstream/README.md).

## Image and launch attempts

The tested image is `docker.io/vllm/vllm-openai@sha256:2ddc8e63cf5702e9d991c1e7f672d09eab99e667be19a0647f2b04586049d83a`. The [registry manifest](pack-4083935/manifest.json) and [config](pack-4083935/config.json) correspond to config digest `sha256:f9fa1bfd95653ecb695c5d9c8172aac01aef05160fdf4e41cc413ff61722f630`.

| Job | Result | Allocated compute |
| --- | --- | --- |
| 4083935 | Verified and downloaded the ARM64 archive and flattened its filesystem. Squashfs packing exceeded the transfer job's time limit. | Six CPU cores for 55 min 29 s, zero GPUs |
| 4083957 | The `afterok` dependency on 4083935 failed, so Slurm did not allocate resources. | Zero GPUs |
| 4084119 | Podman loaded the image and reported the verified config ID without a `sha256:` prefix. The verification guard expected the prefix and exited before either arm ran. | Four GPUs for 2 min 57 s, 0.197 allocated GPU-hours |

The [Slurm accounting](failed-attempts-slurm.psv) records the submission commands and allocation. The raw OCI archive and extracted image stay in project scratch. SHA-256 checksums cover the archived receipts and logs.
