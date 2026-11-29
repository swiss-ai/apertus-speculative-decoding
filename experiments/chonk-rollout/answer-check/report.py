"""Compare the prespecified matched masked arms after the private answer-scoring job finishes."""

import argparse
import json
from pathlib import Path
from statistics import mean

from score import compare


def pooled(root, arm, names):
    cells = [json.loads((root / f"{arm}-{n}.json").read_text()) for n in names]
    first = cells[0]
    for record in cells:
        for k in (
            "run",
            "arm",
            "round",
            "seed_base",
            "manifest_sha256",
            "tokenizer_sha256",
            "tokenizers_version",
            "mask",
        ):
            if record[k] != first[k]:
                raise ValueError(f"Cannot pool different {k}")
        if record["by_prompt"].keys() != first["by_prompt"].keys():
            raise ValueError("Prompt IDs differ")
    # compare() expects counts out of sixteen per prompt. Average over repeats so
    # a prompt remains one bootstrap unit and repeated seeds receive equal weight.
    return {
        **first,
        "cell": "+".join(names),
        "by_prompt": {
            idx: {label: mean(v["by_prompt"][idx][label] for v in cells) for label in counts}
            for idx, counts in first["by_prompt"].items()
        },
    }


def report(archive, default, control, paired):
    dirs = [archive / str(i) for i in (default, control, paired)]
    legacy = pooled(dirs[0], "plain", ["1-on", "3-on"])
    plain_v2 = pooled(dirs[1], "plain-v2", ["1-on", "3-on"])
    dspark = pooled(dirs[1], "dspark-k3", ["1-on"])
    snap = pooled(dirs[2], "snapshot", ["1-on", "2-on"])
    compact = pooled(dirs[2], "recover", ["1-on", "2-on"])
    contrasts = [
        compare(legacy, pooled(dirs[0], "plain", ["2-off"])),
        compare(plain_v2, pooled(dirs[1], "plain-v2", ["2-off"])),
        compare(plain_v2, dspark),
        compare(snap, compact),
    ]
    for root, arm, second in [
        (dirs[0], "plain", "3-on"),
        (dirs[1], "plain-v2", "3-on"),
        (dirs[2], "snapshot", "2-on"),
        (dirs[2], "recover", "2-on"),
    ]:
        contrasts.append(compare(pooled(root, arm, ["1-on"]), pooled(root, arm, [second])))
    rows = []
    for root in dirs:
        for path in sorted(root.glob("*.json")):
            rec = json.loads(path.read_text())
            rows.append(
                {k: rec[k] for k in ("run", "arm", "cell", "mask", "totals", "requests_sha256")}
            )
    return dict(
        cells=rows,
        matched_prompt_contrasts=contrasts,
        metric="last literal LaTeX boxed integer matching the reference, regardless of stop reason",
        natural_stop_metric="matching boxed integer and natural stop",
        data="development round 6, 16 prompts with 16 seeded samples per cell",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    for name in ("default", "control", "paired"):
        cli.add_argument("--" + name, type=int, required=True)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        json.dump(
            report(args.archive, args.default, args.control, args.paired),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
