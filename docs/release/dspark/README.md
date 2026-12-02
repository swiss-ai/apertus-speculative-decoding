# Apertus 1.5 DSpark release review

Yu Zhu trained two separate 8B epoch-10 heads. Thinking is a setting of the target chat template. A drafter proposes tokens and the target verifies them. Either 8B head can make proposals in either mode, but their acceptance differs. Use the October 4 head with thinking off and the October 10 head with thinking on. Faruk Zahiragić trained the 70B thinking-off head and ran the serving evaluations.

| Card | Pinned target | Historical measurements |
|---|---|---|
| [8B thinking off](../../../release/dspark/8b-off/README.md) | Apertus-v1.5-8B `a411d838`, TP1 | Across 28 slices, 2.01× at C=1/k=7. At C=128/k=3, 1.03× overall and 0.84× on non-English tasks. k=3 is the deployed compromise. |
| [8B thinking on](../../../release/dspark/8b-on/README.md) | Apertus-v1.5-8B `a411d838`, TP1 | 5.74 tokens per step, 4,716 vs 1,213 output tokens/s (3.89×) on the 64-prompt math/code probe, C=8/k=7, cap 1,024, one deployment per arm. |
| [70B thinking off](../../../release/dspark/70b-off/README.md) | Apertus-v1.5-70B `aeba489e`, TP4 | Benchmark complete. Across 28 slices, 2.13× at C=1/k=7 and 1.47× at C=32/k=3. Eight prompts per slice and one deployment per arm. |

## Release-command checks

All three card launchers used their frozen project-store weights and recorded positive acceptance on GH200. Accepted length includes one target token per draft step. The matched throughput benchmark remains the source for speedup estimates.

| Profile | Requests completed on the acceptance probe | Accepted draft tokens / steps | Greedy agreement with plain on six prompts |
|---|---:|---:|---|
| 8B thinking off, TP1/k=3 | 64/64 | 13,706 / 4,981 (3.752 tokens/step) | 6/6 across four comparisons. At k=7, two or four matched, depending on GPU placement. |
| 8B thinking on, TP1/k=7 | 64/64 | 40,077 / 8,443 (5.747 tokens/step) | 1/6. The k=3 fallback also matched 1/6. |
| 70B thinking off, TP4/k=3 | 16/16 | 2,660 / 988 (3.692 tokens/step) | 3/6 in both comparisons. Repeated runs on each deployment matched 6/6. The allocation timed out during the plain restart. |

In a follow-up 8B thinking-off k=7 trace, the first divergence on each of four prompts involved the two most likely tokens. On each prompt, one server reported an exact tie. Plain serving also changed its output across restarts on those prompts. [8B launcher](../../../results/release/dspark/vllm/card-8b-4083463) · [Thinking-on k=3](../../../results/release/dspark/vllm/on-k3-8b-4083538) · [Thinking-off k=7 trace](../../../results/release/dspark/vllm/trace-8b-4083543) · [70B launcher and repeated controls](../../../results/release/dspark/vllm/card-70b-4083439)

The ARM64 Dockerfile built from the staged snapshot with Podman 5.8.9. A shell inside that image verified the executable launcher and all four applied patches. The serving measurements above used the pinned CSCS runtime. [Build receipt](../../../results/release/dspark/portable-build-4083959)

On the upstream nightly with the Swiss model PR, text-only 8B thinking-off at k=3 reproduced the loader error. The candidate fix allowed drafting on both deployments, with 1,734 of 2,010 proposals accepted (3.59 tokens/step). On the three-prompt greedy comparison, the first launch matched two of three and missed the 95% common-prefix threshold on the Python prompt. The restarted launch matched all three. Multimodal loading encountered a separate vision checkpoint mismatch. The cards continue to use the pinned Swiss AI release runtime. [Native GPU comparison and regression tests](../../../results/release/dspark/vllm/native-nightly)

## Meeting handoff

- The [one-page runtime guide](runtime-guide.md) lists the pinned vLLM recipe, SGLang, the experimental local port, Transformers, LM Studio and native MLX. Each card contains its matching request and operating limits.
- The [template audit](../dspark-template-audit.md) follows original single- and multi-turn records through target regeneration and loss masking. In the originals, 171 of 1,822,492 assistant turns had an explicit reasoning heading and zero matched the audited block delimiters. The target replaced those answers. In the prepared training rows, delimited reasoning received loss in 1,534,286/1,578,724 8B thinking-on rows, 92/1,628,715 8B thinking-off rows, and 1/1,576,555 70B thinking-off rows. Unmarked explanations fall outside that count. The public examples are synthetic.
- Yu reports approximately **725 allocated GPU-hours for 8B thinking-off** and **1,660 for 8B thinking-on** on Daint. Both totals include regeneration, preparation and training. The on total includes 108 GPU-hours for an abandoned first attempt. He manually copied the final checkpoints and compared each exported file with its source. The cards identify the compute figures as trainer-reported.
- The specific ten-epoch Beverin run consumed **24,191 allocated GPU-hours**, including interruptions and resumes. The ledger reconciles 46 deployment IDs. Teammates with CSCS `infra01` access can read the verified epoch-10 export from the project store. [46-job ledger](../dspark-70b-training-accounting.csv) · [Scope, method and project path](../dspark-70b-provenance.md)
- At k=7, 70B serving acceptance length was **3.05 tokens per step**, pooled over the two loads within slices. The trainer’s **5.13** was held-out expected acceptance length at the final checkpoint. [Benchmark and definitions](https://github.com/swiss-ai/apertus-speculative-decoding/blob/75657ba6d18a23c052b1713b208f8fff5561642a/results/70b/task-speed/report-20261201/REPORT.md)
- The [frozen manifest](../../../release/dspark/checkpoints.json) identifies each target, tensor-parallel setting, config SHA-256, weight SHA-256 and serving checkpoint digest. The [private Hub procedure](hub.md) covers independent downloads, card-command validation and recording each published revision.

## Same-prompt comparison

![C=1 and k=7 throughput across workload classes for 8B and 70B](matched-throughput.png)

This figure uses the same eight prompts per slice at both scales. The matched overall speedup was 1.97× for 8B and 2.13× for 70B, relative to each model’s own plain baseline. The 2.01× figure on the 8B card uses its larger controlled sweep. The 70B result has one deployment per arm. These data support a discussion with Yu and Martin about a joint publication on how acceptance and speedup vary with model size and workload. [Matched per-slice values](https://github.com/swiss-ai/apertus-speculative-decoding/blob/5620595510bd2c9398c391bdd491ef8a05a1dd31/results/70b/task-speed/report-20261201/70b-vs-8b-same-prompts.json) · [Comparison protocol](https://github.com/swiss-ai/apertus-speculative-decoding/blob/5620595510bd2c9398c391bdd491ef8a05a1dd31/results/70b/task-speed/report-20261201/70b-vs-8b-same-prompts.md)

## Hub status

The current 8B upload directories include the trainer’s December 2 provenance update. Both passed 22 file checks during staging and a second full checksum read in step `4087924.0`. The 70B upload directory from job `4083977` passed 53 checks on each read. These project-storage receipts identify the payloads for the independent Hub download. [8B paths and digests](../../../results/release/dspark/stage-8b-4087924) · [70B path and digests](../../../results/release/dspark/stage-4083977)

The organization reported setting up the three repositories on December 2. On that date, Hugging Face still returned HTTP 404 for both authenticated metadata and write-access checks on all three proposed IDs from the workstation and Clariden. Both used the `faruk-zahiragic` account. Creating the first private repository returned HTTP 403. Exact repository IDs and write access remain to be confirmed. Each head still needs its private upload SHA, an independent reader download, the serving check from that revision and its public Hub SHA. The data team cleared the weights, and the bundled legal files match the pinned target terms.
