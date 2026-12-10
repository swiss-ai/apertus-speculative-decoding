# Qwen3 DFlash verification on Clariden GH200

The pinned Qwen3-4B and Qwen3-8B targets and their z-lab DFlash heads ran on
one GH200 with vLLM V2 `0.30.0`, using eager BF16 at TP=1. At concurrency eight,
each target executed 8, 64, and 128 positions at average verifier widths one,
eight, and sixteen. The drafter offered all 15 draft positions per request.
The width-eight batches contained four widths of seven and four widths of nine
on all 18 checked 4B steps and all 15 checked 8B steps.
[Compatibility and first token differences](compatibility.json)

| Model | Plain agreement at width 1 | Width 8 | Width 16 | Ragged vs full agreement |
|---|---:|---:|---:|---:|
| Qwen3-4B | 8/8 | 6/8 | 6/8 | 8/8 |
| Qwen3-8B | 8/8 | 7/8 | 6/8 | 7/8 |

On 4B, both speculative widths differed from plain at generated token 13 on
two prompts. On 8B, both speculative widths differed from plain at token 3 on
one prompt. The full-width 8B arm also differed at token 63 on another prompt,
where ragged matched plain. Those differences preceded any configured EOS.
Both models fail the natural-stop greedy requirement for a serving trial on
this build. [Provenance](provenance.json)

Job 4153023 used 0.6622 allocated GPU-hours, with the four probe arms bound to
the same single GPU. Job 4152100 used 0.3622 allocated GPU-hours before a
FlashInfer cache quota error. The successful retry set the pinned FlashInfer
workspace variable to a job-private directory. [Slurm accounting](accounting.psv)
