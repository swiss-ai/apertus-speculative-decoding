# DScale archive replay and independent prompt split

Clariden job 4151761 reproduced the published eight-slot policy counts from the two saved predictor checkpoints. It verified the protected archive, its inputs and the published aggregate checksums before loading the predictors. It evaluated the 4B and 8B checkpoints on the original held-out prompts and rebuilt the cohorts on the reference-stable subset. Integer counts matched exactly for both workloads and both slices. The largest absolute difference in any published floating-point field was \(3.93 \times 10^{-8}\). [Published replay](../beverin-797744/README.md) · [Reproduced metrics](reproduced.json)

| Model | Held-out steps | Stable steps | Held-out count MAE | Accepted drafts at eight slots, DScale | D-cut | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 1,212 | 1,134 | 2.276 | 5,886 | 6,119 | 6,434 |
| Qwen3-8B | 1,323 | 1,247 | 2.252 | 6,455 | 6,620 | 6,968 |

Clariden job 4151826 froze 32 development and 48 confirmation prompts per workload before fresh acceptance labels were produced. It matched both models' archived workload records to the pinned GSM8K and HumanEval sources and reproduced the archived rendered-token digests. It excluded the union of 64 archived source task IDs and 64 distinct archived rendered-token digests. It checked fresh renderings for duplicate digests across tasks, with one copy allowed for the same task rendered on both models. The same task IDs went to both targets. [Frozen split](split-manifest.json) · [Source eligibility](source-eligibility.jsonl)

| Source split | Tasks screened | Archived tasks excluded | Development | Confirmation | Eligible, unselected |
|---|---:|---:|---:|---:|---:|
| GSM8K main/test | 1,319 | 32 | 32 | 48 | 1,207 |
| HumanEval | 164 | 32 | 32 | 48 | 52 |

Tasks were ranked by the SHA256 digest of the UTF-8 string formed from the decimal seed 20261210, a colon, and the source task ID. The first 32 eligible tasks went to development and the next 48 to confirmation within each workload. GSM8K task IDs include the zero-based row number in the pinned test source. HumanEval uses the upstream task IDs. Both model settings and this split can be verified from the protected records under the CAPSTOR archive identified in [provenance.json](provenance.json). The preparation attempts used zero GPU-hours. [Preparation accounting](preparation-accounting.psv)

## Fresh capture runtime

The archived reference continuations used vLLM 0.30.0 on Clariden GH200. The fresh reference uses plain vLLM 0.26.0+apertus1p5.rocm on Beverin MI300, with the same greedy, thinking-off settings, natural EOS, and 512-token cap. A separate Hugging Face verifier checks the resulting reference tokens under teacher forcing. The fresh replay verifies the target and DFlash checkpoint hashes and loads the exact archived BF16 capture recipe and projection matrices. Each step requires space for the anchor and all 15 draft positions.

Beverin job 799059 saved all 128 development references and 103 trace files before its one-hour limit. Job 799341 was canceled before allocation after correcting the recovery checks. Job 799345 sealed the recovery inputs, then stopped because the container filesystem rejected permission-preserving copies. The recovery uses byte-only copies and validates trace dimensions, offsets and labels alongside the independently recorded references. The interrupted GPU jobs used 4.257 allocated GPU-hours. The protected archive contains their launch records, accounting, data and hashes. [Capture attempt provenance](provenance.json)

Beverin job 799358 copied the 103 development traces and four reference reports byte for byte. The continuation checked all 107 sealed hashes, validated the reused traces and captured the remaining 25 prompts. All 128 development prompts had eligible full-width steps. Per-workload counts include teacher-forced agreement and the number of steps whose anchor and all 15 reference successors matched the verifier. [Development capture checks](development-capture.json)

The continuation finished with 192 confirmation traces. All 48 expected rendered digests were present in each model/workload cell. Both split manifests passed before and after the transfer to protected storage. The successful continuation used 10.537 allocated GPU-hours and the capture work used 14.793 allocated GPU-hours across attempts. Three short compatibility steps used idle devices during development and are included in the same allocation. [Confirmation file audit](confirmation-capture.json) · [Slurm accounting](capture-accounting.psv) · [Archive provenance](provenance.json)
