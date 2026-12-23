# Parser regression and runtime checks

All five current deployments and a separate plain server with the earlier
parser passed the deployment checks. **The empty-argument call failed on all
six.** This is a small diagnostic for [issue 1134](https://github.com/swiss-ai/apertus-program/issues/1134).
It contributes no observations to BFCL, screening or confirmation.

The two runs on plain used the same physical GH200, target, chat template
and Dec 2 DSpark runtime. Only the parser pair changed between them. The
[parser sources and hashes](../../../experiments/system-8b/dspark-tools/pins.json)
pin the final PR 22 version and the earlier tokenizer version. The final
pair uses the July image's module names for two imports. All 26 file checks
per runtime passed, including rehashing weights in the allocation.
The automatic tool request produced exactly the locally rendered prompt IDs
in every deployment. The plain control used no drafts. All four DSpark servers
drafted and accepted tokens.

| Parser and deployment | Startup (s) | Drafts | Accepted tokens | Automatic call and replay | Empty arguments | Required | Named |
|---|---:|---:|---:|---|---|---|---|
| Current plain | 228 | 0 | 0 | Pass | Fail | Pass | Pass |
| Current general k3 | 254 | 60 | 137 | Pass | Fail | Pass | Pass |
| Current general k7 | 270 | 49 | 150 | Pass | Fail | Pass | Pass |
| Current specialist k3 | 270 | 59 | 133 | Pass | Fail | Pass | Pass |
| Current specialist k7 | 268 | 46 | 149 | Pass | Fail | Pass | Pass |
| Earlier plain | 214 | 0 | 0 | Pass | Fail | Fail | Fail |

The [probe summary](probes.json) records non-streaming then streaming outcomes
for each pair and the result of replaying a streamed call. The non-string
default and missing-description probes produced the expected calls on all
six servers. Each continuation and replay returned the value 17. All six
servers released their GPU allocations within the paired harness tolerance.
The shutdown logs include an engine termination error after the process group
received the stop signal. All 90 requests (15 per deployment) had already
completed with HTTP 200.

- For the no-argument function, HTTP 200 hid a missing call in both transports.
  The non-streaming assistant text included the tool prefix and function name
  but lacked the closing tool marker and a valid JSON list. Neither transport
  supplied an executable call. This probe alone cannot separate the effect of
  model generation from parser handling.
- For forced choice, the earlier parser returned no call with `required`.
  With a named function it delivered a list as arguments in the ordinary
  response and invalid JSON in the stream. The current parser delivered the
  expected object in both cases and on both transports.

The smoke used [192198f68](https://github.com/swiss-ai/apertus-speculative-decoding/commit/192198f68db28b89337a8fe27a66288b88e8b8c5).
The [diagnostic checks](https://github.com/swiss-ai/apertus-speculative-decoding/blob/72d057fbf4f537ab08ea0fa6bc5b8bdeacf3aa38/experiments/system-8b/dspark-tools/smoke_diagnostics.py)
ran on private records after completion. The forced-choice summary also
classifies the JSON type of each returned function's arguments. The six
servers ran in three waves on one four-GH200 node, with the second plain
launch in its own step. Slurm job 4276000 spent 2 h 47 min in the debug
queue and ran for 832 seconds, consuming 0.9244 allocated GPU-hours.

To regenerate the summary from the private smoke directory on Clariden, use
the [aggregation script](../../../experiments/system-8b/dspark-tools/smoke_diagnostics.py)
from the results branch.

```bash
python3 experiments/system-8b/dspark-tools/smoke_diagnostics.py "$root/smoke01" --summary > probes.json
```
