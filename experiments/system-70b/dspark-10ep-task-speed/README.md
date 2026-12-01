# 70B DSpark e10: per-task speed on Clariden

Served per-task speedup and acceptance of the final 10-epoch 70B DSpark drafter
(Beverin run `opb-thinkoff-16n-alps-10epoch-20261107T134658Z`, epoch 10 =
`checkpoints/epochs/epoch-9`, global step 81,795, validation eal 5.13) on
Apertus-v1.5-70B, for comparison with the 8B k=3/5/7 run
(`results/8b/k-headline/report-20261122`).

Design (reduced to fit one debug job per arm, requested 2026-12-01):

- Slices: the 28 task-speed slices and classes of `experiments/task-speed/suite.yaml`,
  8 prompts each = the first 8 of the 32 the 8B run measured (`build-corpus.py`
  checks this). The corpus stays on scratch; its manifest is kept with the results.
- Arms: plain, DSpark k=3, DSpark k=7; TP4 on one GH200 node; engine limits of the
  70B epoch-1 Clariden eval (16,384 batched tokens, 256 sequences, max model length
  131,072, no prefix caching). One arm per job (`../dspark-10ep-task-speed-*.yaml`,
  written by `make-specs.py`), so arms run on different nodes one after the other.
- Load: C=1 (one pass, 8 requests per slice) and C=32 (four passes, 32 requests),
  after a pre-warm pass over one prompt per slice. Greedy, thinking off.

Steps on Clariden (checkout under `/iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-task-speed/code`):

```bash
sbatch -A d_research_serving -p xfer experiments/system-70b/dspark-10ep-task-speed/export-e10.sbatch
PYTHONPATH=src python3 experiments/system-70b/dspark-10ep-task-speed/build-corpus.py \
  --inputs /iopsstor/scratch/cscs/faruk_zahiragic/k-headline/code/workloads/8b/task-speed-input \
  --output /iopsstor/scratch/cscs/faruk_zahiragic/apertus-70b-task-speed/inputs/corpus-8
SWEEP_ACCOUNT=d_research_serving ./serving/node-sweep.sh experiments/system-70b/dspark-10ep-task-speed-plain.yaml
# then k3 and k7 (debug allows one running and two submitted jobs per user)
python3 experiments/system-70b/dspark-10ep-task-speed/report.py --plain ... --k3 ... --k7 ... --output ...
```

Limits: one deployment per arm (no repeats, no intervals); 8 prompts per slice
instead of 32; C=8 and C=128 not measured.
