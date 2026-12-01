# 70B DSpark e10: k = 3, 5, 7 in the 8B k-headline design (Clariden)

Served speedup of the final 10-epoch 70B DSpark drafter (Beverin run
`opb-thinkoff-16n-alps-10epoch-20261107T134658Z`, epoch 10 = `checkpoints/epochs/epoch-9`,
global step 81,795; head `apertus-dspark70b/heads/dspark-70b-opb-thinkoff-16n-alps-10epoch-e10`,
`model.safetensors` sha256 `a7ce2555…e04e`) on Apertus-v1.5-70B, measured exactly as the
8B k-headline run (`results/8b/k-headline/controlled-20261122T172956Z`,
`results/8b/k-headline/report-20261122`). Approved 2026-12-01.

## Design (the 8B run's, with the 70B at TP4)

- 4 blocks; one block = one Slurm job on one 4-GPU GH200 node. In a block, plain,
  DSpark k=3, k=5 and k=7 run one after the other on the same node, each a fresh TP4
  engine on all four GPUs. Arm order is the 8B run's Latin square (block b starts at
  arm b-1 of plain, k3, k5, k7): block 1 plain→k3→k5→k7, block 2 k3→k5→k7→plain,
  block 3 k5→k7→plain→k3, block 4 k7→plain→k3→k5. The blocks run as 4 parallel jobs.
- Workload: the 28 task-speed slices × 32 prompts of `experiments/task-speed/suite.yaml`;
  `run-block.py prepare` builds the corpus from the frozen inputs and refuses it unless
  it is byte-identical to the 8B run's (`corpus_sha256` `7d8e60ef…833d`). C=1/8/32/128,
  whole passes per level (32/32/64/256 requests), a pre-warm pass first. Greedy,
  thinking off, natural EOS at each source's output cap.
- Engine (`spec.json`, built by `task_speed.controlled_spec` as for the 8B, then TP4):
  max-model-len 32768, gpu-memory-utilization 0.8, max-num-batched-tokens 16384,
  max-num-seqs 256, no prefix caching, bf16, `--no-enable-log-requests`, the
  production chat template (the model's own plus `enable_thinking = false`; sha256
  `7c5a2b5a…1eec`), `--enable-auto-tool-choice --tool-call-parser apertus`,
  `--compilation-config.pass_config.fuse_allreduce_rms false` (required for 70B TP>1).
  The 70B shares the 8B tokenizer and template, and the longest request of the corpus
  needs 24,198 tokens (prompt + output cap, from the 8B run's requests), so 32768 fits.
- Runtime: image `vllm_apertus_1.5_release-arm64.sqsh` (sha256 `f5fc017f…a0b5`) and the
  four DSpark overlays of the production 8B pod, copied from its pilot and mounted at
  `/workspace/vllm/...` (`llm_base_proposer.py` `0e58aca3…`, `interfaces.py` `aa19923f…`,
  `dspark/utils.py` `cc8caf15…`, `algos.py` `debc64af…`); each block checks the served
  files inside the container. Server entry point `python3 -m vllm.entrypoints.openai.api_server`.
- Provenance per block: `provenance.json` (branch, revision, job, node, GPU inventory,
  arm order, mounted overlays, drafter checkpoint sha256), `block-status.json`, each arm's
  `status.json` (exact serve argv, engine start), per-cell `metadata.json` /
  `summary.json` / `requests.jsonl` / metrics snapshots, `runtime-recheck.json` (image,
  target and drafter rehashed after timing against `preflight.json`) and
  `artifact-manifest.json`; `launch/block-N/` keeps `job.sh`, `launch.txt`, `slurm.txt`,
  `job.out` and `gpu.csv`.

## Steps (Clariden login node, from a clean checkout on /iopsstor)

```bash
PY=~/venvs/apertus-bench/bin/python
INPUTS=/iopsstor/scratch/cscs/faruk_zahiragic/k-headline/code/workloads/8b/task-speed-input
# Smoke: plain + k3, 2 slices x 2 prompts, C=1/8, debug; also hashes the runtime.
$PY experiments/system-70b/dspark-kgrid/run-block.py prepare --campaign results/70b/k-headline/smoke-STAMP \
  --inputs $INPUTS --suite experiments/system-70b/dspark-kgrid/smoke-suite.yaml --ks 3
KGRID_PREFLIGHT=1 KGRID_PARTITION=debug KGRID_TIME=01:30:00 \
  experiments/system-70b/dspark-kgrid/submit-block.sh results/70b/k-headline/smoke-STAMP 1
# Campaign: reuse the smoke's preflight, then the 4 blocks in parallel (normal, 12 h).
$PY experiments/system-70b/dspark-kgrid/run-block.py prepare --campaign results/70b/k-headline/controlled-STAMP \
  --inputs $INPUTS --preflight results/70b/k-headline/smoke-STAMP/preflight.json
for b in 1 2 3 4; do experiments/system-70b/dspark-kgrid/submit-block.sh results/70b/k-headline/controlled-STAMP $b; done
# Report (8B tables + 70B vs 8B):
PYTHONPATH=src $PY experiments/system-70b/dspark-kgrid/report.py \
  --run results/70b/k-headline/controlled-STAMP --output results/70b/k-headline/report-STAMP
```

## Time limit

From the 2026-12-01 reduced run (8 prompts; engine start 786-857 s; C=1 cells 1,040 s
plain, 564 s k3, 524 s k7) scaled to 32 prompts (the first 8 prompts carry 0.99× a
quarter of the 32-prompt output tokens in the 8B run), with the 8B run's per-arm ratio
of total arm time to its C=1 time (plain 2.07, k3 2.47, k5 2.66, k7 2.80): plain ≈ 2.6 h,
each DSpark arm ≈ 1.8 h, a block ≈ 8.1 h plus the runtime recheck. Limit 12 h (the
normal partition's maximum).

## Runs (2026-12-01)

Cluster checkouts are archives of this branch (`REVISION`, `SOURCE_MANIFEST`) under
`/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/`.

- Smoke: `code-10667c78/results/70b/k-headline/smoke-20261201T173940Z`, job 4083534
  (debug, nid006130, 18:07-18:44 UTC): preflight passed (15 files), plain and k=3 ok,
  6/6 valid cells each, overlays served as pinned, drafter checkpoint sha256
  `b3107c84…a297`, runtime recheck passed; engine start 1,302 s (first, cold) and 656 s.
- Campaign: `code-d0541178/results/70b/k-headline/controlled-20261201T185718Z`
  (preflight from the smoke), blocks 1-4 = jobs 4083894-4083897 (normal, 12 h).

Report when the four jobs have finished (Clariden login node):

```bash
cd /iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-kgrid/code-d0541178
PYTHONPATH=src ~/venvs/apertus-bench/bin/python experiments/system-70b/dspark-kgrid/report.py \
  --run results/70b/k-headline/controlled-20261201T185718Z \
  --output results/70b/k-headline/report-controlled-20261201T185718Z
```
