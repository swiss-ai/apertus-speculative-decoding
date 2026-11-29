# Chonk v0.2 learned KDA prefix check

All 31 KDA layers passed on a Clariden GH200 in job 4065427. Each layer used its checkpoint’s FP32 headwise decay and bias and BF16 query, key and value convolution kernels. Two consecutive four-token windows used different batch orders, nonconsecutive state slots, and four distinct accepted prefix lengths per batch (one mandatory token plus zero through three draft tokens).

Against an independent serial FP32 recurrence, the maximum absolute error across all layers and windows was 0.00000120 for committed state and 0.00024415 for BF16 verify output. Verification preserved the pre-commit checkpoint exactly. After each commit the retained convolution history matched the serial accepted suffix exactly on every row. The largest state and activation deviations by layer and each set of learned tensor digests are in [check.json](check.json).

The input streams entering convolution and gating, the initial history and the initial recurrent state were synthetic and seeded. The test supplied the verified convolution window to the commit operator. It exercised the vLLM 0.30.0 Kimi K3 recovery operators; full model projection, sampling, live scheduler and v0.28 integration have separate checks.

The allocation lasted 58 s. The launcher, command, environment, image digest, checkpoint index and config digests, source commit, Slurm record and device inventory are alongside the result. Run the [batch script](run_trained_prefixes.sh) from the repository checkout recorded in source.txt. The target weights stay in the project store.
