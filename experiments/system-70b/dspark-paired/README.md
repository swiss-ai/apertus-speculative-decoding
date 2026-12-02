# Paired DSpark on Apertus-v1.5-70B TP4

Compare the epoch-10 thinking-off head with newly served Apertus-v1.5-70B plain on the same four-GH200 node per allocation. The pinned model, checkpoint, image and overlays match the December 1 k-grid. Every server uses the target's native chat template. A smoke allocation checks the served render against local native token IDs in each request mode and verifies a real reasoning and final completion before timing.

The campaign tests whether the existing head delivers at least 1.10× thinking-on reasoning throughput over plain. A passing decision requires a deployment-level 95% interval excluding parity, passing calibrated greedy controls, and p95 TTFT and TPOT within 10% of plain. A drop of five percentage points in GSM8K accuracy or final-answer completion triggers review. A mixed-training pilot requires a repeatable shortfall attributable to low draft acceptance. The expectation is that the head helps throughput in its training mode and that thinking-on gains may be smaller.

The screen uses two blocks with fresh plain, DSpark k=3 and DSpark k=7 deployments. The confirmation uses five independent blocks with frozen screen selections. Preserve same-node plain pairing if a block needs multiple allocations. Keep restricted prompts and raw decoded captures on Clariden. Historical December 1 jobs remain independent of this campaign.
