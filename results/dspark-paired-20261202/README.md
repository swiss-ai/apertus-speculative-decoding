# Apertus 1.5 DSpark paired confirmation

**Hold both releases at the tested settings.** The archived comparisons include 780 valid 8B timing cells and 520 valid 70B timing cells. Each target ran five independent confirmation blocks after screening. The measurements finished on December 5 CET.

- **8B TP1.** The thinking-on head increased throughput over plain across six slices by 3.17× at C=1 and 2.37× at C=32 on thinking-on traffic, and by 2.42× and 1.62× on thinking-off traffic. Each operating point failed at least one greedy correctness check and exceeded the p95 latency allowance on at least one slice. The thinking-off specialist improved C=32 thinking-off throughput by 1.0% over the thinking-on head (95% deployment interval 0.995–1.032×), below the 10% release threshold. [8B confirmation and provenance](../8b/dspark-paired-20261202/README.md#confirmation-december-5)
- **70B TP4.** On thinking-on GSM8K and HumanEval, the thinking-off head delivered 4.77× at C=1 and 2.34× at C=32 over matched plain. Both settings cleared the 1.10× threshold and passed the p95 latency limits. Calibrated greedy correctness failed for both settings. At C=1, the seed-29 GSM8K comparison also crossed the quality review threshold with an 8.33-point median paired accuracy decline. The thinking-on throughput results give no basis for a mixed-training pilot to address low acceptance. [70B confirmation and provenance](../70b/dspark-paired/campaign-20261202/README.md#confirmation-december-5)

![Side-by-side 8B and 70B throughput effects with five deployment blocks per setting](dspark-paired-speedup.png)

The chart displays the six-slice 8B decision group and the two-slice 70B decision group. The deployment-level intervals are nominal bootstrap intervals over five paired blocks. The separate archives contain all workloads and seeds, acceptances, C=128 capacity and latency, and the correctness captures' calibration measurements. The two campaigns used **144.480 allocated GPU-hours** combined, including failed and preempted attempts. Restricted prompt text and decoded captures stay in the Clariden archives.

[Machine-readable decisions](decisions.json) · [Finalizer revision](provenance.txt.gz) · [Input checksums](input-sha256.txt) · [Output checksums](SHA256SUMS)
