# 70B DSpark e10 at k = 3, 5, 7 on the live Breithorn platform

Status 2026-12-01: harness, runbook and report ready; nothing has run against the
platform. Branch `eval/dspark-70b-platform-kgrid-20261201`.

This measures the deployed Apertus-v1.5-70B pod with the 10-epoch DSpark head the
same way the 8B k-headline run measured the 8B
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
`dspark-k7`), so one report generator serves both.

## What differs from the 8B controlled run

| | 8B k-headline (Clariden) | 70B platform k-grid (this) |
|---|---|---|
| Deployment per arm | fresh vLLM on one GPU | the live Deployment, restarted with `SPEC_K=<k>` |
| Block | one GPU, 4 arms in a row | one node, 4 windows in a row (about 8.3 h) |
| Order in blocks | rotated by GPU (Latin square) | Williams square (below) |
| Client | same container step | in-cluster client pod, straight to the Service |
| Engine | 8B TP1 | 70B TP4; gpu-mem 0.8, 16,384 batched tokens, 256 seqs, max-model-len 32,768, no prefix caching |
| Other traffic | none | traffic guard per cell; foreign cells rejected and remeasured |

## Order within blocks: Williams square

| Block | Position 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 1 | plain | k3 | k7 | k5 |
| 2 | k3 | k5 | plain | k7 |
| 3 | k5 | k7 | k3 | plain |
| 4 | k7 | plain | k5 | k3 |

A platform block takes about 8.3 h, so the four windows in a block run at different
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
  window needs an extra restart. The sequence ends on k3, the production mode, so
  no restore toggle is needed. A replacement block repeats the order of the block
  it replaces (`campaign.py plan --replace 5=2`).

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

**Campaign: 29.3 h of measuring plus 16 pod restarts × 15 min (4.0 h) = 33.3 h,
or 36.6 h with a 10% allowance for reruns.** One block is about 8.3 h. Suggested
schedule: one block per night or low-traffic period, four in a row.

Caveats on the estimate:
- C=8 and C=128 rest on the 8B load shape.
- The C=128 cells of long-context prompts depend on the 70B KV pool (about 0.45–0.5M tokens).
- Windows with foreign traffic take longer (reruns).

## Files

| File | Role |
|---|---|
| `campaign.yaml` | Frozen design: target, revision, TP, checkpoint sha256, engine, corpus, platform names, window settings |
| `campaign.py` | `plan`, `status`, `next`, `estimate`, `reject-window`, `manifest`, `shell-env`, `adopt` |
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

1. **Fill every `TO-CONFIRM` in `campaign.yaml`** from the serving session's
   manifests: `served_model_name` (one ID, or a map mode → ID), namespace, `app`
   label, Deployment, ConfigMap, Service URL, client pod, pin node.
   - Confirm the target revision (`aeba489e…`, today's Clariden run) and the
     checkpoint annotation key.
   - Confirm `production_mode`.
   - Commit and push: `stage` refuses unpushed code, and the runner refuses
     placeholders and any later change to `campaign.yaml`.
2. **Client pod.** It needs the vLLM image (python3, httpx, prometheus_client,
   PyYAML), no GPU and no Kubernetes credentials, in the model's namespace. The 8B
   template is `serving/kubernetes/prepare.py` `client_pod()`.
   - Put it on another node than the model, so it does not compete for the
     server's CPUs, and keep it on that node for the whole campaign.
3. **Access.** You need kube access (`serving/kubernetes/ACCESS.md`, context
   `breithorn-oidc`) and `ssh clariden`. The corpus is streamed from there into
   the pod and is never written locally.
4. **Plan and stage:**
   ```bash
   export PLATFORM_KGRID_ROOT=$PWD/results/70b/platform-kgrid/kgrid-<YYYYMMDD>
   PYTHONPATH=src python3 experiments/system-70b/platform-kgrid/campaign.py plan \
     --campaign-dir "$PLATFORM_KGRID_ROOT" --current-mode <mode the pod serves now>
   experiments/system-70b/platform-kgrid/pod-window.sh stage
   ```
5. If the pod serves users, **ask the user** whether and when to announce the
   windows. Plain windows are slower for users; k5 and k7 windows are slower under load.

## One window

`campaign.py next --campaign-dir "$PLATFORM_KGRID_ROOT"` prints these steps for
the next planned window.

1. **Toggle:** set `SPEC_K=<k>` in the ConfigMap (0 = plain; the GitOps change
   prepared by the serving session) and wait for Ready.
2. **Gates:** `pod-window.sh gates <block> <mode>`. The script checks:
   - the rollout finishes (≤30 min) with one Ready pod, zero restarts, on the pin node;
   - the ConfigMap has `SPEC_K` = the window's k;
   - `/v1/models` lists the expected ID and its max_model_len;
   - `/metrics` has `vllm:spec_decode_*` series if and only if k > 0.

   It records the toggle under `toggles/b<B>-<mode>-<stamp>/` (rollout time,
   Deployment, ConfigMap, pod JSON, GPU UUIDs, model list, metrics) and copies the
   pod, ConfigMap and GPU files into the client pod.
3. **Start:** `pod-window.sh start <block> <mode>` runs `run-window.py` detached
   in the client pod.
4. **Watch:** `pod-window.sh status <block> <mode>` until `EXIT 0` (window ok),
   `EXIT 3` (incomplete) or `EXIT 2` (refused or stopped).
5. **Fetch:** `pod-window.sh fetch <block> <mode>`. Then run
   `campaign.py status --campaign-dir "$PLATFORM_KGRID_ROOT"`.

Copy-paste for window 1:
```bash
# set SPEC_K=0 and wait for Ready (GitOps)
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
  --gpu-uuids-file /work/gates/b1-plain-gpu-uuids.txt --revision-file /work/code/REVISION \
  --base-url <service_url>
```

### What the runner checks by itself

It refuses to start (exit 2) on any of these:
- placeholders left in `campaign.yaml`;
- a corpus digest that differs from the manifest and the campaign;
- an earlier planned window that is not ok;
- changed campaign files;
- the pod not Running and Ready, on another node, with a GPU count other than TP,
  or with a checkpoint annotation other than `a7ce2555…`;
- ConfigMap `SPEC_K` ≠ the window's k;
- a pod other than the one that started this window;
- `/v1/models` not exactly the served ID, or max_model_len ≠ 32768;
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

## Invalid cells, abort and rerun rules

- **A cell is rejected** (moved to `block-N/<arm>/rejected/`, reason in its
  `guard.json`) and rerun at once, at most twice, if any of these hold:
  - the engine was busy at its start;
  - the finished-request counter advanced by anything but the requests sent
    (other users' requests are tolerated up to 2% of the cell's generated tokens,
    as in the 8B live run);
  - client success was below 99%;
  - a DSpark window showed no draft tokens, or a plain window showed speculation
    counters.
- **A window pauses** (exit 3, `incomplete`) after 6 rejected cells in a row,
  which points to other traffic, or at `--budget-minutes`. Run `start` again later
  on the same pod; it measures only the missing cells.
- **A window is aborted** (exit 2) if the engine process restarts
  (`process_start_time_seconds` changes, or counters go down) or the pod changes.
  Run `campaign.py reject-window --block N --mode M --reason '…'`, which moves the
  whole window to `block-N/rejected/<arm>-<stamp>`. Then toggle again (a restart
  with the same SPEC_K) and rerun the window from scratch. One window is always
  one pod lifetime.
- **Failed gates or pre-warm:** do not measure. Hand the pod back to the serving
  session, then toggle again.
- **A block is abandoned** when it cannot finish on one node and one serving
  stack: the node is lost, or the image or ConfigMap changes beyond SPEC_K. The
  pairing key `source_revision` (the serving identity, a sha256 of the images and
  ConfigMap without SPEC_K) and `node` make the report reject any pair across such
  a change. Keep the abandoned block's directory and add a replacement with
  `campaign.py plan --replace 5=<block>`. The report uses only complete blocks
  (`--include-incomplete` for a preview).
- **Stop and look after block 1.** Check its k3 and k7 all-slice speedups at C=1
  and C=32 against the Clariden 70B run (1.85x/2.13x at C=1, 1.47x/1.35x at C=32).
  A difference above 10% means the platform path needs a look before more windows.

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
  toggles/b<B>-<mode>-<stamp>/                  gate records per toggle
  pod-logs/
results/70b/platform-kgrid/report-<date>/       REPORT.md k-grid-results.json headline.csv comparison-8b.json
```

Every cell's `metadata.json` `extra` carries the provenance:
- `deployment_id` (`k8s-<pod uid>`), pod, `pod_uid`, node, `physical_gpu` (GPU UUIDs),
  `image_digest`, `served_model_name`;
- `source_revision` (the serving identity), `checkpoint_sha256`, `target_model`,
  `target_revision`, `target_tensor_parallel_size` (4), `engine`, `speculative_config`;
- `corpus_sha256`, `harness_revision` and branch;
- the campaign, block, position, mode and `spec_k`.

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

To use the Clariden branch's shared generator instead, pass `--generator <path>`.
It must provide `analyse`, `render` and `write_headline`.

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

- The platform names: namespace, `app` label, Deployment, ConfigMap, Service,
  client pod, pin node and served model ID. Is the ID the same in every mode?
- Does `SPEC_K=0` remove the speculative config entirely, so that the plain
  baseline has the full KV cache, as in the 8B plain render? The runner requires
  no `spec_decode` metrics in plain mode.
- The platform's target revision: is it `aeba489e…`?
- Checkpoint sha256 `a7ce2555…` differs from the Clariden export's
  `b3107c84…`. Confirm it is the same epoch-10 head, packaged for the platform.
- Does the pod serve users during the campaign? If so: announcements, and
  low-traffic hours for the windows.
