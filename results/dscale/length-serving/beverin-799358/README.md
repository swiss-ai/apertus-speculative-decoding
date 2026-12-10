# Qwen3-8B DFlash verification on Beverin MI300A

The exact Qwen3-8B target and z-lab DFlash head ran in vLLM V2
`0.26.0+apertus1p5.rocm` in eager BF16 at TP=1. At concurrency eight, the target
forward executed 8, 64, and 128 positions as the verification budget moved
from one to eight to sixteen slots per active request. DFlash still proposed
15 drafts per request in every checked step. All 15 checked width-eight steps
packed four width-seven requests and four width-nine requests into the same
forward. [Compatibility and token comparisons](compatibility.json)

| Average verifier width | Target positions at C8 | Verified C8 steps | Prompt outputs matching plain |
|---:|---:|---:|---:|
| 1 | 8 | 63 | 8 of 8 |
| 8 | 64 | 15 | 4 of 8 |
| 16 | 128 | 15 | 4 of 8 |

The ragged and full-width DFlash arms returned identical token sequences on all
eight prompts. Each differed from the anchor-only plain target on the same four
prompts. The first divergences in one-based generated positions were 3, 21, 27,
and 27. No arm emitted a configured EOS within the 64-token horizon. Agreement
through natural termination therefore also failed on these prompts. The result
leaves Qwen3-8B on this ROCm build ineligible for the serving trial. The probe
ran on a shared node and establishes shape and greedy fidelity. [Provenance](provenance.json)

Steps 799358.1 and 799358.2 took 180 and 185 seconds. Both used one MI300A device
within the existing capture allocation, for 0.1014 device-hours already covered
by that allocation. The unsuccessful initial startup on 799057 allocated
0.2011 GPU-hours before a home-cache quota error. Two canceled probes received
zero GPU allocation. [Slurm accounting](accounting.psv)
