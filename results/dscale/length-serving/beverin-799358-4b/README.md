# Qwen3-4B DFlash verification on Beverin MI300A

The exact Qwen3-4B target and z-lab DFlash head ran on one MI300A in vLLM V2
`0.26.0+apertus1p5.rocm`, using eager BF16 at TP=1. At concurrency eight, the
target executed 8, 64, and 128 positions at average verifier widths one, eight,
and sixteen. The drafter proposed 15 positions for every request at each width.
All 20 checked width-eight steps packed four widths of seven and four widths of
nine into the same target forward. [Compatibility and token comparisons](compatibility.json)

| Average verifier width | Target positions at C8 | Verified C8 steps | Prompt outputs matching plain |
|---:|---:|---:|---:|
| 1 | 8 | 63 | 8 of 8 |
| 8 | 64 | 20 | 6 of 8 |
| 16 | 128 | 18 | 6 of 8 |

The ragged and full-width DFlash arms returned identical sequences on all eight
prompts. Each differed from the same-device plain target on the same two
prompts, first at generated positions 23 and 43. No arm emitted a configured
EOS in the 64-token horizon. The shared-node test therefore verifies packed
execution and fails the natural-stop greedy requirement for a serving trial on
this build. [Provenance](provenance.json) · [Qwen3-8B compatibility](../beverin-799358/README.md)

Step 799358.3 took 167 seconds on a single visible GPU. Its 0.0464 device-hours
were already covered by the capture allocation. [Slurm accounting](accounting.psv)
