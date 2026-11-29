# Chonk v0.2 replay with variable verification depths

All 31 layers passed on GH200 job 4065535. The first batch verified windows of 1, 3, 4 and 4 tokens, and the reordered second batch verified 4, 1, 4 and 3. These counts include the mandatory target input. We poisoned unfilled scratch buffers with NaNs, varied accepted lengths by row and carried the committed state from one batch into the next. The serial check used the real v0.2 gate and convolution weights with synthetic projected inputs.

The maximum committed recurrent-state error was 1.19209e-06, and the maximum BF16 output difference was 0.000244141. Convolution history matched exactly after both commits. Verification left checkpoint state untouched. This checks ragged query offsets at the KDA operator boundary. Live confidence-based selection, model logits, scheduler behavior and v0.28 serving are separate measurements.

The running container was vLLM 0.30.0. Slurm allocated four GH200s for 55 seconds and the operator ran on one GPU. The executed command, source, kernel and checkpoint hashes are included. [Layer results](check.json) · [Fixed-width control](../v02-trained-prefixes-20261129/README.md)
