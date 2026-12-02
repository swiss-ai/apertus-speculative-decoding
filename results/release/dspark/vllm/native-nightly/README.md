# Apertus 1.5 8B native vLLM DSpark check

The DSpark loader patch restores native text drafting for Apertus 1.5 8B on the November 30 vLLM nightly. Both patched launches accepted proposals. The first launch exceeded the calibrated greedy divergence limit on one synthetic Python prompt, while the restart passed. The full multimodal launch hit a vision checkpoint naming mismatch. The tested configuration was the ARM64 nightly `0.34.1rc1.dev353+g94e09ea83` (`94e09ea83c2bc6fcdf169fe80694dfb9b97f14c1`), Transformers `5.24.1`, the pinned wrapper from Swiss AI PR #22 and the original thinking-off epoch-10 drafter. The [upstream integration guide](../../../../../serving/release/upstream/README.md) has the source and launch commands.

## Image and launch attempts

The tested image is `docker.io/vllm/vllm-openai@sha256:2ddc8e63cf5702e9d991c1e7f672d09eab99e667be19a0647f2b04586049d83a`. The [registry manifest](pack-4083935/manifest.json) and [config](pack-4083935/config.json) correspond to config digest `sha256:f9fa1bfd95653ecb695c5d9c8172aac01aef05160fdf4e41cc413ff61722f630`.

| Job | Result | Allocated compute |
| --- | --- | --- |
| 4083935 | Verified and downloaded the ARM64 archive and flattened its filesystem. Squashfs packing exceeded the transfer job's time limit. | Six CPU cores for 55 min 29 s, zero GPUs |
| 4083957 | The `afterok` dependency on 4083935 failed, so Slurm did not allocate resources. | Zero GPUs |
| 4084119 | Podman loaded the image and reported the verified config ID without a `sha256:` prefix. The verification guard expected the prefix and exited before either arm ran. | Four GPUs for 2 min 57 s, 0.197 allocated GPU-hours |
| 4087872 | Both arms reached the native GPU target loader. Both exited at the same vision encoder weight-name mismatch before the DSpark loader ran. | Four GPUs for 5 min 18 s, 0.353 allocated GPU-hours |
| 4087924 | Native text-only loader regression, two patched launches and two plain launches completed. | Four GPUs for 9 min 57 s, 0.663 allocated GPU-hours |

The three GPU jobs used 1.213 allocated GPU-hours in total. Each native check used one GPU within the exclusive node allocation. The text-only job was submitted to `normal`, then made eligible for `debug` with `scontrol update JobId=4087924 Partition=debug,normal`. It started on `debug` at `nid006119`. The raw OCI archive and extracted image stay in project scratch. The [initial accounting](failed-attempts-slurm.psv), [multimodal accounting](oci-4087872/slurm-accounting.psv) and [text-only accounting](oci-4087924/slurm-accounting.psv) preserve the allocations and submissions.

## Multimodal target blocker

The `model-pr` and `loader-patch` arms each reported vLLM `0.34.1rc1.dev353+g94e09ea83`, Transformers `5.24.1`, a GH200 GPU and the native `Apertus1p5ForConditionalGeneration` architecture. The frozen target's vision checkpoint has keys under `model.vision_tokenizer.encoder.down.*`. After the wrapper's prefix mapping, the loader looks for `vision_tower.encoder.down`, while Transformers 5.24.1 supplies `vision_tower.encoder.stages.*`. Both arms raise the same `ValueError` during target loading. The [control log](oci-4087872/model-pr.log.gz) and [patched log](oci-4087872/loader-patch.log.gz) preserve the original failure.

The text-only follow-up uses `language_model_only=True` to skip the image and audio towers while keeping the same checkpoint, native decoder, output head and chat template. This removes the vision-weight blocker from the text smoke without changing the release assets.

## Native text decoding

On the same GH200, the unpatched model-PR arm loaded the frozen target, then `load_dspark_model` raised `AttributeError: 'ApertusModel' object has no attribute 'model'`. The loader patch accepts the inner decoder and uses the 131,072-token output vocabulary for output-head sharing and drafter remapping. The input embedding still addresses 266,752 IDs, including the drafter's mask ID of 266,440. Both patched launches logged the expected auxiliary layers `(1, 8, 15, 22, 29)` from the checkpoint. The checkpoint sets `sample_from_anchor: true`. Both launches recorded positive acceptance at each of the three draft positions. [Unpatched log](oci-4087924/model-pr.log.gz) · [Patched log](oci-4087924/loader-patch.log.gz) · [Patched restart log](oci-4087924/loader-patch-restart.log.gz)

Each successful launch processed three synthetic prompts twice at temperature 0 and a 256-token cap, with target thinking disabled. The acceptance length includes the verifier token. [Raw counters](oci-4087924/acceptance-summary.json)

| Patched launch | Requests | Generated tokens | Draft steps | Proposed | Accepted | Accepted by position | Acceptance length |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| First | 6 | 1,198 | 334 | 1,002 | 868 | 306 / 286 / 276 | 3.60 |
| Restart | 6 | 1,198 | 336 | 1,008 | 866 | 306 / 286 / 274 | 3.58 |
| Pooled | 12 | 2,396 | 670 | 2,010 | 1,734 | 612 / 572 / 550 | 3.59 |

The two within-deployment plain control pairs and one cross-deployment plain pair matched all nine compared token sequences. The first patched launch matched two of three prompts on each repeat. Its Python prompt diverged after 209 shared tokens and 936 shared characters. The fenced Python code had an identical AST. The minimum shared-prefix fraction was 85.79% against the 95% allowance. Maximum normalized edit distance was 1.46% against a 5% allowance, and completion lengths matched. The patched restart matched all three plain outputs on both repeats. [First launch gate](oci-4087924/greedy-gate-1.json), [first launch repeat](oci-4087924/greedy-gate-2.json), [restart gate](oci-4087924/greedy-gate-3.json), [restart repeat](oci-4087924/greedy-gate-4.json), [token comparisons](oci-4087924/token-comparisons.json) and [Python continuation](oci-4087924/python-continuation.json)

The GPU results establish the loader regression and successful native drafting for 8B thinking-off at k=3. The first patched deployment failed the plain-calibrated greedy criterion. These runs exercised greedy text generation on three synthetic prompts. The [pinned Swiss AI card runtime](../../../../../docs/release/vllm-dspark.md) has separate release measurements. The original captures stay in project scratch under the text-only run directory recorded in [Slurm accounting](oci-4087924/slurm-accounting.psv), with [capture checksums](oci-4087924/cluster-captures.sha256) and [archived receipt checksums](SHA256SUMS).
