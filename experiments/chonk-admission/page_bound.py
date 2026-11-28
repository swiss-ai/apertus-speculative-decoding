"""Compute conditional cold-request bounds for Chonk on a uniform-page shared pool."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def rounded_page_tokens(state_bytes, kv_bytes_per_token, alignment):
    alignment_bytes = kv_bytes_per_token * alignment
    return alignment * ((state_bytes + alignment_bytes - 1) // alignment_bytes)


def compare(row):
    k = int(row["draft_length"])
    offered = int(row["offered_per_engine"])
    pool = int(row["blocks_per_engine"])
    observed = int(row["admitted_per_engine"])
    # Chonk TP1, BF16 convolution/activations, FP32 recurrent matrix, FP8 target K/V.
    channels = 28 * 128
    matrix = channels * 128 * 4
    convolution = (3 + k) * 3 * channels * 2
    # Upstream Kimi-K3 RecoverSSM appends one FP32 correction and two BF16 vectors.
    window_records = (1 + k) * channels * (4 + 2 + 2)
    kv_bytes_per_token = 2 * 7 * 128
    snapshot = rounded_page_tokens(matrix + convolution, kv_bytes_per_token, 16)
    compact = rounded_page_tokens(matrix + convolution + window_records, kv_bytes_per_token, 16)
    # B = floor(C / (group_width * page)). Keep C and width fixed within this k.
    # The observed count bounds C rather than identifying its exact byte value.
    min_blocks = pool * snapshot // compact
    max_blocks = ((pool + 1) * snapshot - 1) // compact
    null_blocks = 1
    snapshot_ids = 1 + k
    snapshot_ceiling = (pool - null_blocks) // (snapshot_ids + 1)
    compact_bounds = {}
    for cold_groups in [2, 3, 4, 5]:
        # Each distinct group needs one physical block for this short cold prompt.
        compact_bounds[cold_groups] = {
            "min_pool_ceiling": min(offered, (min_blocks - null_blocks) // cold_groups),
            "max_pool_ceiling": min(offered, (max_blocks - null_blocks) // cold_groups),
        }
    return {
        "k": k,
        "offered_per_engine": offered,
        "reported_pool_blocks": pool,
        "reported_first_window_admitted": observed,
        "persistent_matrix_bytes_per_kda_layer": matrix,
        "conv_bytes_per_kda_layer": convolution,
        "compact_record_bytes_per_kda_layer": window_records,
        "snapshot_aligned_page_tokens": snapshot,
        "compact_aligned_page_tokens": compact,
        "snapshot_reference_extra_blocks_per_kda_group": k,
        "compact_reference_extra_blocks_per_kda_group": 0,
        "snapshot_cold_ceiling_one_kda_one_attention_group": min(offered, snapshot_ceiling),
        "reported_count_exceeds_snapshot_cold_ceiling": observed > snapshot_ceiling,
        "conditional_compact_pool_blocks": [min_blocks, max_blocks],
        "conditional_compact_cold_ceilings_by_group_count": compact_bounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.ledger.open() as f:
        rows = [compare(row) for row in csv.DictReader(f) if row["arm"] == "matched"]
    if sorted(row["k"] for row in rows) != [3, 4, 5, 7]:
        raise ValueError("expected one matched-drafter arm per November sweep length")
    result = {
        "reference_chonk_revision": "d4d41485a1cc1aee0d906d19f41523d2fdc67463",
        "reference_recoverssm_revision": "70afdedc1081d28c3eaae53bece8292298484c86",
        "ledger_sha256": hashlib.sha256(args.ledger.read_bytes()).hexdigest(),
        "geometry": {
            "kda_heads": 28,
            "head_dim": 128,
            "target_kv_heads": 7,
            "tp": 1,
            "kernel_alignment_tokens": 16,
            "null_blocks": 1,
        },
        "rows": rows,
    }
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
