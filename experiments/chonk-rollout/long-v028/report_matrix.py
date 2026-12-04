"""Render the aggregate Chonk matrix and its engineering decision as Markdown."""

from pathlib import Path

from matrix_inputs import ARMS, BLOCKS, PAIRINGS, cli, read
from quality import RECIPE


def table(out, titles, rows):
    out.append("| " + " | ".join(titles) + " |")
    out.append("| " + " | ".join("---" for _ in titles) + " |")
    out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    out.append("")


def decision(row):
    if row["recommend_promotion"] is True:
        return "Passes promotion gates"
    if row["recommend_promotion"] is False:
        failed = [
            label
            for gate, label in (
                ("timing_gate", "timing"),
                ("quality_gate", "quality"),
                ("forced_prefix_target_score_gate", "forced-prefix correctness"),
            )
            if row.get(gate) is False
        ]
        return f"Misses the {' and '.join(failed)} requirement"
    if row["quality_gate"] is None:
        return (
            "Pending grading"
            if row.get("forced_prefix_target_score_gate") is True
            else "Pending grading and correctness checks"
        )
    return "Pending full-target forced-prefix validation"


def markdown(data):
    out = ["# Chonk v0.2 fixed draft-length development matrix", ""]
    out.extend(
        f"- **{arm}** — {decision(row)}." for arm, row in data["engineering_decision"].items()
    )
    out.extend(
        [
            "",
            f"The study completed {data['full_cells']} full cells and "
            f"{data['successful_requests']:,} masked rollout requests. All arms used the same "
            "target, drafter, 16 GiB cache per GPU, FP8 KV and sampling workload. "
            "Round 6 was selected "
            "for its historically long completion time. Rounds 0, 2 and 4 each ran once.",
            "",
            "## Time to finish 256 rollout requests",
            "",
        ]
    )
    table(
        out,
        ("Block", *ARMS),
        (
            (block, *(f"{data['full'][block][arm]['group_s']:.2f} s" for arm in ARMS))
            for block in BLOCKS
        ),
    )
    table(
        out,
        (
            "Comparison",
            "Round 6 savings",
            "Round 6 gain range",
            "Other wins",
            "Other pooled savings",
        ),
        (
            (
                f"{right} vs {left}",
                " / ".join(
                    f"{p['time_saved_fraction']:+.2%}" for p in list(row["pairs"].values())[:2]
                ),
                f"{100 * row['slow_pair_gain_range']:.2f} pp",
                f"{row['replication_wins']}/3",
                f"{row['replication_pooled_gain']:+.2%}",
            )
            for left, right in PAIRINGS
            for row in (data["timing_contrasts"][f"{right}_vs_{left}"],)
        ),
    )
    out.extend(
        [
            "The timing gate requires a win in both round 6 repeats, an average proportional gain "
            "above the difference between the two gains, and at least two wins across rounds "
            "0, 2 and 4 with lower total elapsed time. The two round 6 gains show observed "
            "repeat variation.",
            "",
            "## Initial admission and fixed output work",
            "",
        ]
    )
    table(
        out,
        (
            "Arm",
            "Running / queued on GPU 0, 1, 2, 3",
            "Running across four GPUs",
            "Full-offer scrapes",
            "Advertised KV tokens per GPU",
            "Fixed work at 1/GPU",
            "Fixed work at 16/GPU",
        ),
        (
            (
                arm,
                " · ".join(
                    f"{stats['running_median']:g}/{stats['waiting_median']:g}"
                    for _, stats in sorted(row["running_waiting_by_engine"].items())
                ),
                f"{row['simultaneous_running_per_node']['median']:g} of 256",
                row["simultaneous_full_offer_scrapes"],
                row["cache"]["kv_cache_size_tokens"],
                *(
                    " / ".join(f"{fixed[f'n{n}-r{r}']['wall_s']:.3f} s" for r in range(2))
                    for n in (1, 16)
                ),
            )
            for arm in ARMS
            for row in (data["smoke"][arm]["admission"],)
            for fixed in (data["smoke"][arm]["fixed_work"]["cells"],)
        ),
    )
    admission_gains = []
    for k in (5, 7):
        snapshots = data["smoke"][f"snapshot-k{k}"]["admission"]["running_waiting_by_engine"]
        compact = data["smoke"][f"compact-k{k}"]["admission"]["running_waiting_by_engine"]
        gains = [
            compact[rank]["running_median"] - snapshots[rank]["running_median"]
            for rank in sorted(snapshots)
        ]
        admission_gains.append((k, ", ".join(f"{gain:+g}" for gain in gains)))
    table(
        out,
        ("Draft length", "More running on GPU 0, 1, 2, 3 with compact replay"),
        admission_gains,
    )
    out.extend(
        [
            "Admission uses simultaneous four-engine scrapes under the full offer during the "
            "first ten seconds. Fixed work used 256 output tokens per request and two repeats "
            "per batch size. The aggregate records mark the pairs with a matching observed "
            "running batch and zero preemptions. Sampled acceptance can vary "
            "at fixed output length.",
            "",
            "## Last response and queue on round 6",
            "",
        ]
    )
    table(
        out,
        (
            "Block",
            "Arm",
            "Prompt / draw",
            "Scheduler queue",
            "Client TTFT",
            "After first token",
            "Output tokens",
            "Finish",
        ),
        (
            (
                block,
                arm,
                f"{last['prompt_idx']} / {last['sample']}",
                f"{last['queue_time_s']:.2f} s",
                f"{last['client_ttft_s']:.2f} s",
                f"{last['client_from_first_token_s']:.2f} s",
                last["completion_tokens"],
                last["finish_reason"],
            )
            for block in tuple(BLOCKS)[:2]
            for arm in ARMS
            for last in (data["full"][block][arm]["last"],)
        ),
    )
    out.extend(
        [
            "The last finisher can change across arms. Client time to first token includes "
            "queueing and prefill. The aggregate also records scheduler drain and preemptions, "
            "per-request timing distributions, output lengths, and draft acceptance by cell.",
            "",
            "## Training-recipe answer reward",
            "",
        ]
    )
    quality = data["quality"]
    if not quality:
        out.extend(["CPU grading is pending.", ""])
    else:
        pairs = quality["pooled"]
        table(
            out,
            ("Comparison", "Credit counts", "Paired difference", "95% interval"),
            (
                (
                    f"{right} vs {left}",
                    f"{metric['right_count']}/{row['requests_per_arm']} vs "
                    f"{metric['left_count']}/{row['requests_per_arm']}",
                    f"{100 * metric['right_minus_left']:+.2f} pp",
                    " to ".join(f"{100 * x:+.2f} pp" for x in metric["prompt_bootstrap_95pct"]),
                )
                for left, right in PAIRINGS
                for row in (pairs[f"{right}_vs_{left}"],)
                for metric in (row["metrics"][RECIPE],)
            ),
        )
        out.extend(
            [
                "The pinned claim-frame reward uses Math-Verify and gives zero credit when a "
                "response hits its output limit. The interval weights each of the 64 distinct "
                "prompts equally. Both round 6 repeats remain in the same prompt cluster. "
                "Promotion requires the lower endpoint versus compact k=3 to reach −3 percentage "
                "points. Same-length snapshot comparisons describe the measured difference.",
                "",
            ]
        )
    out.extend(["## Greedy repeat diagnostic", ""])
    greedy = data["greedy_diagnostics"]
    diagnostics = [greedy["smoke"]]
    if "serial" in greedy:
        diagnostics.append(greedy["serial"])

    def matching(pair):
        return f"{pair['exact_sequence_matches']}/{pair['prompt_count']}"

    table(
        out,
        ("Routing", "Comparison", "Matches in first / second repeat", "Shared top-two splits"),
        (
            (
                cohort["routing"],
                pair,
                " / ".join(matching(rep) for rep in repeats),
                sum(
                    split.get("same_top_two", False)
                    for rep in repeats
                    for split in rep["first_divergences"]
                ),
            )
            for cohort in diagnostics
            for pair, repeats in cohort["same_repeat_pairs"].items()
            if pair in ("compact-k5_vs_snapshot-k5", "compact-k7_vs_snapshot-k7")
            or pair.endswith("_vs_plain")
        ),
    )
    out.extend(
        [
            "The aggregate includes each arm's self-repeat agreement and the top-two margins "
            "at measured sequence splits. The trained-weight checks cover per-layer state, "
            "convolution history and outputs after each forced accepted prefix. Promotion also "
            "requires next-token scores on the matching prefixes from the full target model.",
            "",
        ]
    )
    prefix_scores = data.get("forced_prefix_scores")
    if prefix_scores:
        outcome = "passed" if prefix_scores["passed"] else "failed"
        out.extend(
            [
                f"The forced-prefix target check {outcome} on Slurm job {prefix_scores['job']}. "
                f"It covered {prefix_scores['cases']} cases and "
                f"{prefix_scores['score_comparisons']} score comparisons. "
                f"The maximum absolute logit difference was "
                f"{prefix_scores['maximum_absolute_logit_delta']:.3f} "
                f"against a limit of {prefix_scores['absolute_tolerance']:.2f}. "
                f"The maximum RMS difference was {prefix_scores['maximum_rms_logit_delta']:.3f} "
                f"against a limit of {prefix_scores['rms_tolerance']:.2f}.",
                "",
            ]
        )
    out.extend(["## Allocation provenance", ""])
    all_jobs = data["allocations"] | {"smoke": data["smoke_allocation"]}
    if "serial" in greedy:
        all_jobs["serial"] = greedy["serial"]["allocation"]
    table(
        out,
        ("Block", "Slurm job", "Node", "Code revision", "Deployment order"),
        (
            (block, job["job"], job["node"], job["commit"], ", ".join(job["arm_order"]))
            for block, job in all_jobs.items()
        ),
    )
    out.append(
        "The aggregate retains runtime identities and checksums. Protected run archives "
        "contain the original prompts, generated token IDs, and raw telemetry."
    )
    return "\n".join(out) + "\n"


def main():
    parser = cli(__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()
    report = markdown(read(args.results))
    with args.markdown.open("x") as f:
        f.write(report)


if __name__ == "__main__":
    main()
