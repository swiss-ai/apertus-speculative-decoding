# Final Chonk campaign allocation receipts

All GPU work in this November 29 Chonk campaign has stopped. The disjoint Slurm allocation records total **81,388 GPU-seconds (22.6078 GH200-hours)**. Count the allocated GPUs multiplied by the allocation duration. Exclude child job steps when the parent allocation is already counted. The two cancelled pending jobs acquired zero GPUs. [Raw Slurm allocation records](combined-slurm.psv)

| Work | Allocation IDs | GPU-hours |
|---|---|---:|
| Whole-round masks and fixed-memory verifier comparison, including startup failures and cancellations | 4065389, 4065409, 4065459, 4065472, 4065490, 4065492, 4065528, 4065679, 4065690, 4065749 | 12.0844 |
| Trained KDA prefix checks | 4065427, 4065535 | 0.1256 |
| Admission sweep | 4065643 | 1.7378 |
| Fixed-length execution and CUPTI profiling | 4065786 | 1.1300 |
| Fixed compact verification depth | 4065785 | 3.1400 |
| Serial fixed-rank greedy control | 4065924 | 1.2700 |
| Three additional full development groups | 4065983 | 3.1200 |

The private archive root is `/capstor/store/cscs/swissai/infra01/speculative-decoding/results-archive/chonk-v02-live-20261129`. Each `job-ID` directory owns its original run, full serving records and Slurm logs. The SHA-256 files here are exact copies of its `SHA256SUMS` and can be checked against the private directory. The raw-only packets include internally generated per-depth and serial diagnostics, plus the four-deployment provenance seal from the independent development run. Source overlays, requests and generated IDs remain private.

| Raw allocation | CPU archive job | Archive receipt |
|---|---:|---|
| Fixed depth 4065785 | 4066087 | [4065785.sha256](4065785.sha256) |
| Serial greedy 4065924 | 4066040 | [4065924.sha256](4065924.sha256) · [Aggregate serial agreement](4065924-summary.json) |
| Additional groups 4065983 | 4066256 | [4065983.sha256](4065983.sha256) |
