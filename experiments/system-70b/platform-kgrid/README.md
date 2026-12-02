# 70B DSpark e10 at k = 3, 5, 7 on the Breithorn platform

Status 2026-12-01: harness, runbook and report ready; nothing has run on the platform.
Branch `eval/dspark-70b-platform-kgrid-20261201`. The only value still open is the
node pin (`platform.pin_node: TO-CONFIRM`, waiting for the platform team); `plan`,
`pod-window.sh` and the runner refuse to run until it is set.

This measures Apertus-v1.5-70B with the 10-epoch DSpark head on Breithorn the same
way the 8B k-headline run measured the 8B
(`results/8b/k-headline/report-20261122`, `docs/dspark-e10-k-headline.md`):

- 4 blocks; each block measures plain, k=3, k=5 and k=7 one after the other on one node;
- the 28 task-speed slices × 32 prompts (`experiments/task-speed/suite.yaml`, corpus
  sha256 `7d8e60ef…`, the 8B run's own corpus);
- C = 1/8/32/128, whole passes (32/32/64/256 requests per cell), greedy, thinking off;
- speedup = DSpark output tok/s ÷ plain output tok/s on the same prompts, within a block;
- groups = geometric means of their slices, with the exact bootstrap 95% interval over blocks;
- latency tables (TTFT/TPOT p50), acceptance length per slice and k, and a 70B ÷ 8B section.

The Clariden version of the same design runs on branch
`eval/dspark-70b-kgrid-clariden-20261201`. Both write the same cell layout
(`block-N/<arm>/<slice>/<slice>/c<C>/`, arms `plain`, `dspark-k3`, `dspark-k5`,
`dspark-k7`), and both reports call `experiments/k-headline/report-k-headline.py`.
The target and drafter files are identical on both platforms:
- target revision `aeba489e`: the Breithorn PVC is staged from Clariden's HF snapshot;
- `checkpoint_sha256` `b3107c84…`, as in the Clariden metadata.

## The deployment

Manifests: `breithorn-poc/rob-poc`, branch `serving/apertus-70b-dspark-e10-speed`
(commits 2272d43, bc46f3f, 5594f1c, a2d400d: same argv as the Clariden k-grid run), directory
`swissai-research-platform/models/vllm-apertus-1p5-70b-dspark-e10/`. Its README is
the reference for the toggle, staging and start time.

| | Value |
|---|---|
| Namespace, Deployment, `app` label, Service | `rob-poc`, `vllm-apertus-v1p5-70b-dspark-e10`, port 8080 |
| Container, image | `vllm`, `ghcr.io/swiss-ai/vllm_apertus_1.5_release@sha256:8eb36e28…` (vLLM a601a9d9, the Clariden sqsh's revision) |
| Mode switch | `SPEC_K` in the kustomize-generated ConfigMap `vllm-apertus-v1p5-70b-dspark-e10-mode-<hash>`: 0 = plain (no speculative config), 3/5/7 = DSpark k |
| Model IDs | `SwissAI-Research/swiss-ai/Apertus-v1.5-70B-plain-matched` or `…-70B-dspark-e10-k<K>`, plus the same without `SwissAI-Research/`; requests and metrics use the first |
| Drafter hashes | annotations `apertus.swissai/checkpoint-sha256` = `b3107c84…` (model.safetensors + config.json), `apertus.swissai/drafter-weights-sha256` = `a7ce2555…` (model.safetensors) |
| Engine | TP4, gpu-mem 0.8, max-model-len 32768, 16,384 batched tokens, 256 seqs, no prefix caching |
| Gateway | off: `MESH_REGISTER=0`, a dedicated measurement deployment with no users |
| Replicas | 0 at rest; 1 for the campaign; 0 again afterwards |

## What differs from the 8B controlled run

| | 8B k-headline (Clariden) | 70B platform k-grid (this) |
|---|---|---|
| Deployment per arm | fresh vLLM on one GPU | the dedicated Deployment, restarted with `SPEC_K=<k>` |
| Block | one GPU, 4 arms in a row | one node, 4 windows in a row (about 9.3 h) |
| Order in blocks | rotated by GPU (Latin square) | Williams square (below) |
| Client | same container step | in-cluster client pod on another (CPU) node, straight to the Service |
| Engine | 8B TP1 | 70B TP4, same limits |
| Other traffic | none | none expected (off the gateway); the traffic guard checks every cell anyway |

## Order within blocks: Williams square

| Block | Position 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 1 | plain | k3 | k7 | k5 |
| 2 | k3 | k5 | plain | k7 |
| 3 | k5 | k7 | k3 | plain |
| 4 | k7 | plain | k5 | k3 |

A platform block takes about 9.3 h, so the four windows in a block run at different
times of day, and their conditions can drift: shared network and storage, other
tenants on neighbouring nodes, thermals. A fixed order (plain first) would hand
every drift to the k arms, unevenly by position.
- **Position balance:** each mode runs once in every position. A drift that is
  linear within blocks therefore cancels in the geometric mean over the 4 blocks.
  The 8B Latin square had the same property.
- **Carry-over balance (Williams):** each mode directly follows every other mode
  exactly once. Any effect of the preceding window, such as the node's thermal
  state or page cache, is balanced too.
- **Toggles:** consecutive windows always differ in mode, across blocks as well.
  Every window starts on a pod freshly started by its own SPEC_K change, and no
  window needs an extra restart.

The campaign begins with the window-setup change (node pin, `replicas: 1`,
`SPEC_K=0`) and ends with `replicas: 0`. A replacement block repeats the order of
the block it replaces (`campaign.py plan --replace 5=2`).

## Duration

From the 70B Clariden cells of 2026-12-01
(`results/70b/sweeps/dspark-10ep-task-speed-*`; plain about 70 tok/s per user at C=1).
- C=1 and C=32 use those cells' output length and throughput, scaled to 32 prompts.
- C=8 and C=128 apply the 8B run's tok/s ratios (C=8 ÷ C=1 and C=128 ÷ C=32) per
  slice and mode.
- k5 is the geometric mean of k3 and k7.
- Each cell includes its warm-up cell (C requests) and 6 s of idle waits and scrapes.

Recompute with `campaign.py estimate`.

| Mode | C=1 | C=8 | C=32 | C=128 | Pre-warm | Window |
|---|---|---|---|---|---|---|
| plain | 74 min | 17 min | 17 min | 31 min | 2 min | 2.4 h |
| k3 | 42 min | 11 min | 13 min | 30 min | 1 min | 1.6 h |
| k5 | 40 min | 11 min | 13 min | 33 min | 1 min | 1.7 h |
| k7 | 39 min | 11 min | 14 min | 37 min | 1 min | 1.7 h |

**Campaign: 29.3 h of measuring plus 16 pod starts × 30 min (8.0 h) = 37.3 h, or
41.0 h with a 10% allowance for reruns.** One block is about 9.3 h, so a block
fits one night or one low-traffic period.

The 30 min per start is the rob-poc README's estimate of 25–35 min, not yet
measured: Argo sync, up to 2 min of termination, hashing ~160 GB of assets, then
13–16 min of vLLM load and graph capture. With 15 min per start the campaign is
33.3 h. Measure the first start (`toggles/*/rollout.txt`) and set
`window.restart_minutes` before re-planning a schedule.

Caveats on the estimate:
- C=8 and C=128 rest on the 8B load shape.
- The C=128 cells of long-context prompts depend on the 70B KV pool (about 0.45–0.5M tokens).

## Files

| File | Role |
|---|---|
| `campaign.yaml` | Frozen design: target, revision, TP, drafter hashes, engine, corpus, model IDs, platform names, window settings |
| `campaign.py` | `plan`, `status`, `next`, `estimate`, `reject-window`, `manifest`, `shell-env`, `adopt`, `refs`, `check-gates` |
| `run-window.py` | One window in the client pod (`src/apertus_bench/platform_window.py`) |
| `pod-window.sh` | Operator side: `stage`, `gates`, `start`, `status`, `fetch` (kubectl from the workstation) |
| `report.py` | Thin wrapper: the shared k-headline generator plus windows and the 8B comparison |
| `make-dry-run.py` | Synthetic campaign from the Clariden sweeps, to prove the report pipeline |

The client is the existing one: `apertus_bench.client.StreamingChatClient` and
`runner.run_cell`, with the window loop of `experiments/task-speed/run-live.py`
(separate warm-up cell, idle wait, `task_speed.traffic_guard`, `rejected/` and
retries). Library: `src/apertus_bench/platform_kgrid.py` (plan, identity, checks,
status, duration model). Tests: `tests/test_platform_kgrid*.py`.

## Before the first window (once)

1. **Node.** Set `platform.pin_node` in `campaign.yaml` to the node the platform
   team assigns: 4 free GPUs, no other GPU pod, kept for the whole campaign. Commit
   and push; `stage` refuses unpushed code, and the runner refuses any later change
   to `campaign.yaml`.
2. **Assets staged and pinned** per the rob-poc README ("Staging the assets"). Until
   then the launcher refuses to serve.
3. **Client pod** `task-speed-client` in `rob-poc`, built from the 8B template
   (rob-poc 15ddccf; `serving/kubernetes/prepare.py` `client_pod()`).
   - vLLM image (python3, httpx, prometheus_client, PyYAML), no GPU, no Kubernetes
     credentials.
   - Put it on a CPU node other than the model's, and keep it there for the whole campaign.
4. **Access.** You need kube access (`serving/kubernetes/ACCESS.md`, context
   `breithorn-oidc`) and `ssh clariden`. The corpus is streamed from there into the
   client pod and is never written locally.
5. **Plan and stage:**
   ```bash
   export PLATFORM_KGRID_ROOT=$PWD/results/70b/platform-kgrid/kgrid-<YYYYMMDD>
   PYTHONPATH=src python3 experiments/system-70b/platform-kgrid/campaign.py plan \
     --campaign-dir "$PLATFORM_KGRID_ROOT"
   experiments/system-70b/platform-kgrid/pod-window.sh stage
   ```

The pod has no users and is off the gateway, so nothing needs announcing.

## One window

`campaign.py next --campaign-dir "$PLATFORM_KGRID_ROOT"` prints these steps for
the next planned window.

1. **Toggle (rob-poc PR, merged to main).**
   - Window 1: pin the node in `deployment.yaml`, set `replicas: 1` and `SPEC_K=0`.
   - Every further window: change only `- SPEC_K=<k>` in `kustomization.yaml`.

   Then wait for Ready, up to 60 min (startup probe). Never `kubectl scale/patch`:
   Argo reverts it.
2. **Gates:** `pod-window.sh gates <block> <mode>`. It waits for the rollout, then
   collects into `toggles/b<B>-<mode>-<stamp>/`:
   - the Deployment;
   - the pod (`campaign.py refs` picks the live one and names its hash-suffixed
     ConfigMaps);
   - the mode and runtime ConfigMaps;
   - the GPU UUIDs (`nvidia-smi`);
   - the launcher's start record from `/logs/<pod-uid>/<start>/` (`mode.json`,
     `verification.json`, `identity.json`, `environment.json`, `command.json`,
     `gpu.csv`, `packages.txt`);
   - `/v1/models` and `/metrics` through the Service.

   `campaign.py check-gates` then checks:
   - one Ready pod on the pin node with zero restarts;
   - image `8eb36e28…`, both drafter annotations;
   - the ConfigMap the pod reads, with `SPEC_K` = k and `MESH_REGISTER=0`;
   - exactly the mode's two model IDs, max_model_len 32768;
   - prefix caching off and gpu-mem 0.8;
   - speculative metrics only in DSpark modes;
   - 4 GPUs;
   - `verification.json` passed, and `mode.json` shows the window's k and model ID.

   It writes `gates.json` and copies the pod, ConfigMap, GPU list and start record
   into the client pod.
3. **Start:** `pod-window.sh start <block> <mode>` runs `run-window.py` detached in
   the client pod.
4. **Watch:** `pod-window.sh status <block> <mode>` until `EXIT 0` (window ok),
   `EXIT 3` (incomplete) or `EXIT 2` (refused or stopped).
5. **Fetch:** `pod-window.sh fetch <block> <mode>`. Then run
   `campaign.py status --campaign-dir "$PLATFORM_KGRID_ROOT"`.

After window 16: a rob-poc PR with `replicas: 0`. Restore anything that gave up
the node. The PVC and its logs stay.

Copy-paste for window 1 (after its rob-poc PR is merged):
```bash
experiments/system-70b/platform-kgrid/pod-window.sh gates 1 plain
experiments/system-70b/platform-kgrid/pod-window.sh start 1 plain
experiments/system-70b/platform-kgrid/pod-window.sh status 1 plain
experiments/system-70b/platform-kgrid/pod-window.sh fetch 1 plain
```

Inside the client pod, `start` runs (by hand, the same):
```bash
cd /work && PYTHONPATH=/work/code/src python3 code/experiments/system-70b/platform-kgrid/run-window.py \
  --campaign-dir /work/live/dspark-70b-platform-kgrid --block 1 --mode plain \
  --corpus /work/corpus/corpus.jsonl --pod-json /work/gates/b1-plain-pod.json \
  --configmap-json /work/gates/b1-plain-configmap.json \
  --gpu-uuids-file /work/gates/b1-plain-gpu-uuids.txt --start-record /work/gates/b1-plain-start \
  --revision-file /work/code/REVISION --base-url http://vllm-apertus-v1p5-70b-dspark-e10.rob-poc.svc:8080
```

### What the runner checks by itself

It refuses to start (exit 2) on any of these:
- a `TO-CONFIRM` left in `campaign.yaml`;
- a corpus digest that differs from the manifest and the campaign;
- an earlier planned window that is not ok;
- changed campaign files;
- the pod not Running and Ready, on another node, with a GPU count other than 4, a
  different image digest, or a drafter annotation other than `b3107c84…` / `a7ce2555…`;
- a ConfigMap that is not the one the pod reads `SPEC_K` from, a `SPEC_K` other
  than the window's k, or `MESH_REGISTER` ≠ 0;
- a start record that failed verification or shows another mode or model ID;
- a pod other than the one that started this window;
- `/v1/models` not exactly the mode's two IDs, or max_model_len ≠ 32768;
- `/metrics` showing prefix caching on, gpu-mem ≠ 0.8, or speculation counters
  present when they should not be (or missing when they should be).

It then pre-warms every slice (28 prompts at C=1, then 56 at C=128); any failure
stops the window. After the pre-warm, the engine must report exactly k draft
positions (none in plain mode). Each cell then runs as:
- wait for an idle engine;
- a warm-up cell of C requests;
- wait for an idle engine;
- the measured cell, with `/metrics` before, after and every 5 s;
- the traffic guard.

The serving identity (cell key `source_revision`) is a sha256 over:
- the images, commands, env and resources;
- the volumes (the runtime ConfigMap's hashed name pins `launch.py` and the overlays);
- the `apertus.swissai/` annotations;
- the mode ConfigMap's keys other than `SPEC_K`, with that ConfigMap referred to by
  role rather than by its hashed name.

It is equal in all four modes. Any other change refuses pairing in the report.

## Invalid cells, abort and rerun rules

- **A cell is rejected** (moved to `block-N/<arm>/rejected/`, reason in its
  `guard.json`) and rerun at once, at most twice, if any of these hold:
  - the engine was busy at its start;
  - the finished-request counter advanced by anything but the requests sent (other
    requests are tolerated up to 2% of the cell's generated tokens, as in the 8B
    live run; none are expected here);
  - client success was below 99%;
  - a DSpark window showed no draft tokens, or a plain window showed speculation
    counters.
- **A window pauses** (exit 3, `incomplete`) after 6 rejected cells in a row,
  which points to other traffic, or at `--budget-minutes`. Run `start` again later
  on the same pod; it measures only the missing cells.
- **A window is aborted** (exit 2) if the engine process restarts
  (`process_start_time_seconds` changes, or counters go down) or the pod changes.
  Run `campaign.py reject-window --block N --mode M --reason '…'`, which moves the
  whole window to `block-N/rejected/<arm>-<stamp>`. Then start a fresh pod with the
  same `SPEC_K` (a rob-poc change that restarts the Deployment) and rerun the window
  from scratch. One window is always one pod lifetime.
- **Failed gates or pre-warm:** do not measure. Fix the deployment in rob-poc,
  then toggle again.
- **A block is abandoned** when it cannot finish on one node and one serving
  stack: the node is lost, or the image, runtime or mode ConfigMap changes beyond
  `SPEC_K`. The pairing keys `source_revision` and `node` make the report reject any
  pair across such a change. Keep the abandoned block's directory and add a
  replacement with `campaign.py plan --replace 5=<block>`. The report uses only
  complete blocks (`--include-incomplete` for a preview).
- **Stop and look after block 1.** Check its k3 and k7 all-slice speedups at C=1
  and C=32 against the Clariden 70B run (1.85x/2.13x at C=1, 1.47x/1.35x at C=32),
  which used the same target and drafter files. A difference above 10% means the
  platform path needs a look before more windows.

## Where results go

```
results/70b/platform-kgrid/<campaign>/
  campaign-plan.json campaign.yaml suite.yaml corpus-manifest.json windows.json
  artifact-manifest.json                        (campaign.py manifest, at the end)
  block-N/<arm>/                                arm = plain | dspark-k3 | dspark-k5 | dspark-k7
    identity-<run>.json window.json
    <slice>/<slice>/c<C>/                       metadata.json summary.json guard.json
                                                requests.jsonl metrics_before.prom
                                                metrics_after.prom metrics_timeseries.jsonl
    prewarm/ warmup/ rejected/
  block-N/rejected/<arm>-<stamp>/               whole rejected windows
  toggles/b<B>-<mode>-<stamp>/                  gate records per toggle, gates.json, start/
  pod-logs/
results/70b/platform-kgrid/report-<date>/       REPORT.md k-grid-results.json headline.csv comparison-8b.json
```

Every cell's `metadata.json` `extra` carries the provenance:
- `deployment_id` (`k8s-<pod uid>`), pod, `pod_uid`, node, `physical_gpu` (GPU UUIDs),
  `image_digest`, `served_model_name`;
- `source_revision` (the serving identity), `checkpoint_sha256` (`b3107c84…`),
  `model_safetensors_sha256` (`a7ce2555…`), `target_model`, `target_revision`,
  `target_tensor_parallel_size` (4), `engine`, `speculative_config`;
- `corpus_sha256`, `harness_revision` and branch;
- the campaign, block, position, mode and `spec_k`.

Each window's `identity-*.json` adds the mode ConfigMap name and the launcher's
start record. Record the rob-poc merge commit of each toggle with the window, as
the 8B campaign did.

`requests.jsonl` holds output hashes, never text. The corpus stays in the client pod
and on Clariden; `adopt` and `manifest` refuse a `corpus.jsonl`.

As in the 8B runs, Git keeps the per-cell `metadata.json`, `summary.json` and
`guard.json`, plus the window, identity, toggle and plan records. The raw files
(`requests.jsonl`, Prometheus snapshots, time series) go into a tarball under
`/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/`, with
its sha256 committed (`.gitignore` excludes them here):

```bash
PYTHONPATH=src python3 experiments/system-70b/platform-kgrid/campaign.py manifest --campaign-dir <campaign>
tar -C results/70b/platform-kgrid -czf <campaign>-raw.tar.gz <campaign>
sha256sum <campaign>-raw.tar.gz > results/70b/platform-kgrid/<campaign>-raw.tar.gz.sha256
```

## Report

```bash
PYTHONPATH=src python3 experiments/system-70b/platform-kgrid/report.py \
  --campaign-dir results/70b/platform-kgrid/<campaign> --output results/70b/platform-kgrid/report-<date>
python3 experiments/k-headline/plot-k-headline.py results/70b/platform-kgrid/report-<date>
```

The tables come from `experiments/k-headline/report-k-headline.py` unchanged:
- headline best k per load (3% tie rule);
- speedup by group, k and C with intervals;
- latency by group at each C;
- per-slice speedup;
- acceptance length per slice.

The wrapper swaps in the platform's engine paragraph and appends:
- the window record: pod, node, image, cells, and per-window tok/s at C=1 and
  C=128, to see drift;
- the 70B ÷ 8B comparison at the same k and C: speedup, best k, acceptance
  length, plain tok/s.

To use another shared generator, pass `--generator <path>`. It must provide
`analyse`, `render` and `write_headline`.

Dry run of the whole report path (synthetic: not a measurement, never under `results/`):
```bash
PYTHONPATH=src python3 experiments/system-70b/platform-kgrid/make-dry-run.py --output <scratch>/dry-run-campaign
PYTHONPATH=src python3 experiments/system-70b/platform-kgrid/report.py \
  --campaign-dir <scratch>/dry-run-campaign --output <scratch>/dry-run-report
```
It reshapes the Clariden plain/k3/k7 cells (C=1, C=32) into four blocks:
- k5 = geometric mean of k3 and k7;
- C=8 and C=128 scaled by the 8B load shape;
- ±2% block jitter.

At C=1 and C=32 the report reproduces the Clariden report's group speedups (all
slices: k3 1.85x/1.47x, k7 2.13x/1.35x). `tests/test_platform_kgrid_report.py`
checks this.

## Open questions

- **The node pin** (platform team): the only `TO-CONFIRM`.
- **Pod start time** on cephfs with full asset hashing is unmeasured (estimated
  25–35 min). Measure it at window 1. If hashing dominates, rob-poc open
  question 10 decides whether to keep full verification at every start.
