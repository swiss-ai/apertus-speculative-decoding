# ARM64 build from the staged DSpark model snapshot

Clariden job 4083959 built the release Dockerfile directly from the staged 8B thinking-off directory. All three model snapshots bundle the same Dockerfile, build context filters, launcher and four applied patches. The rootless Podman 5.8.9 build used the pinned ARM64 base image on a GH200 node. It produced image ID `sha256:fa3879c78b5201a314958b207d9480a7821231e157415c556507dee7a7150add`. The run verified the executable launcher, its checksum, the patch checksums and the application of all four patches in the installed vLLM tree. [Build log](cluster/build.log) · [In-container checksums](cluster/verify.txt)

The job exited successfully after 168 seconds with four allocated GPUs (0.187 allocated GPU-hours). It exercised the OCI build and started a shell in the resulting container to inspect its contents. The inference checks used the same launcher in the pinned CSCS serving image and the project-store heads. A private Hub reader download and inference from that download are separate release steps. [8B serving checks](../vllm/card-8b-4083463) · [70B serving checks](../vllm/card-70b-4083439)

## Reproduce on Clariden

From payload revision `53355b4b5afee015e913be4a6bed210a2f75b0f0`, stage the 8B thinking-off head. Set `BUILD_CONTEXT` to that staged directory and `BUILD_OUT` to a new scratch directory. The build uses temporary node-local container storage. [Staging instructions](../../../../docs/release/dspark/hub.md) · [Job script](cluster/build.sbatch)

```bash
mkdir "$BUILD_OUT"
sbatch -A infra01 -p debug -N1 -n1 --cpus-per-task=12 --mem=100G --time=00:30:00 \
  --job-name=dspark-card-build --output="$BUILD_OUT/slurm-%j.out" \
  --export=ALL,BUILD_CONTEXT="$BUILD_CONTEXT",BUILD_OUT="$BUILD_OUT" \
  results/release/dspark/portable-build-4083959/cluster/build.sbatch
```
