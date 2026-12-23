"""One allocation, up to four matched TP1 lanes. Each lane keeps its GPU."""

import argparse
import asyncio
import json
import os
import random
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from runtime import HERE, PINS, RUNTIME, paired, serve, verify
from timing import capture, connect, measure, summary, timing

from apertus_bench.dspark_paired import write_json, write_jsonl

BASE = [
    ("plain", 0),
    ("think-on", 3),
    ("think-off", 7),
    ("think-off", 3),
    ("think-on", 7),
    ("plain-restart", 0),
]
CORPUS = {
    "screen": "400324828caac4c458b060d13570faa474572db230503e9ee556f46800602a98",
    "confirm": "f3dd04921d33db15f1989830ac097e7002dcdd8b57412e697c89331902cca89e",
}


def read(path):
    return json.loads(path.read_text())


def schedule(block):
    rotate = ((block - 1) // 2) % 4
    draft = BASE[1:-1]
    order = [BASE[0], *draft[rotate:], *draft[:rotate], BASE[-1]]
    return order if block % 2 else order[::-1]


def metadata(runtime, gpu, stage, block, arm, k, load, deployment, corpus):
    return dict(
        deployment_id=deployment,
        arm=arm,
        k=k,
        stage=stage,
        block=block,
        concurrency=load,
        gpu=gpu,
        slurm_job_id=runtime["slurm_job_id"],
        node=runtime["node"],
        campaign_revision=runtime["campaign_revision"],
        target_model=RUNTIME["target_model"],
        target_revision=RUNTIME["target_revision"],
        target_tensor_parallel_size=1,
        checkpoint_sha256=runtime["checkpoint_sha256"].get(arm),
        container_sha256=RUNTIME["image_sha256"],
        corpus_sha256=corpus,
        enable_thinking=False,
        temperature=0.001 if stage == "official" else 0,
        effective_temperature=0.01 if stage == "official" else 0,
    )


def unpack(root, out, scratch):
    bundle = root / "bfcl-arm.tgz"
    sha = paired.verify_file(bundle, (root / "bfcl-arm.sha256").read_text().split()[0])
    subprocess.run(["tar", "xzf", bundle, "-C", scratch], check=True)
    paired.verify_file(scratch / "bfcl.py", PINS["sha256"]["bfcl.py"])
    write_json(out / "bundle.json", dict(sha256=sha))

    def evaluate(mode, folder, *args):
        cmd = [scratch / "python/bin/python3", HERE / "evaluation.py", mode, folder, *args]
        env = {
            **os.environ,
            "PYTHONPATH": f"{scratch}:{scratch}/site",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
        folder.mkdir(exist_ok=True)
        write_json(folder / f"{mode}-command.json", list(map(str, cmd)))
        with (folder / f"{mode}.log").open("x") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    return evaluate


def prepare(evaluate, out, stage):
    folder = out / "corpus"
    evaluate("prepare", folder, *(["--pilot"] if stage == "screen" else []))
    corpus = read(folder / "corpus.json")["sha256"]
    if corpus != CORPUS[stage]:
        raise ValueError("unexpected greedy corpus")
    return corpus, read(folder / "tasks.json"), read(folder / "order.json")


def partitions(keys, repeat):
    shuffled = keys.copy()
    random.Random(repeat + 1134).shuffle(shuffled)
    return [shuffled[i::4] for i in range(4)]


def run_lane(root, out, stage, block, runtime, evaluate, inputs, repeat=None):
    gpu = paired.gpu_for_block(block)
    lane = out / f"block-{block}"
    lane.mkdir()
    sequence = block if repeat is None else (block + repeat - 2) % 8 + 1
    order = schedule(sequence)
    loads = (1, 32) if sequence % 2 else (32, 1)
    write_json(lane / "matrix.json", dict(order=order, loads=loads, gpu=gpu))
    captured = {}
    corpus, tasks, keys = inputs
    task_file = out / "corpus/tasks.json"
    if repeat is not None:
        keys = partitions(keys, repeat)[block - 1]
        tasks = {key: tasks[key] for key in keys}
        task_file = lane / "tasks.json"
        write_json(task_file, tasks)
    else:
        keys = keys.copy()
        random.Random(block + 1134).shuffle(keys)
    tok = paired.tokenizer()
    started = time.monotonic()
    for arm, k in order:
        name = f"b{block}-{arm}-k{k}"
        dest = lane / name
        print(stage, name, gpu["uuid"], flush=True)
        launched = time.monotonic()
        captured[arm, k] = {}
        with serve(root, dest, gpu, arm if k else "plain", k) as (url, deployment):
            for load in loads:
                cell = dest / f"c{load}"
                cell.mkdir()
                meta = metadata(runtime, gpu, stage, block, arm, k, load, deployment, corpus)
                if repeat is not None:
                    meta.update(block=repeat, partition=block)
                write_json(cell / "metadata.json", meta)
                print(stage, name, load, "starting", flush=True)
                if stage == "official":

                    async def official(load=load, cell=cell, url=url, k=k):
                        async with connect(url) as client:
                            return await measure(
                                client,
                                cell,
                                k,
                                load,
                                lambda: asyncio.to_thread(
                                    evaluate,
                                    "official",
                                    cell,
                                    "--load",
                                    str(load),
                                    "--url",
                                    url,
                                    "--lane",
                                    str(block),
                                ),
                            )

                    asyncio.run(official())
                else:

                    async def run(load=load, cell=cell, url=url, k=k, deployment=deployment):
                        async with connect(url) as client:
                            repeats = await capture(
                                client, cell, deployment, tasks, keys, load, tok
                            )
                            data = await timing(client, cell, k, load, tasks, keys)
                            return repeats, data

                    repeats, (rows, metrics, warm) = asyncio.run(run())
                    captured[arm, k][str(load)] = repeats
                    evaluate("score", cell, "--tasks", task_file)
                    stats = summary(rows, read(cell / "scores.json"), metrics, warm)
                    write_jsonl(cell / "outcomes.jsonl", rows)
                    write_json(cell / "summary.json", stats)
                write_json(
                    cell / "complete.json", dict(gpu_used_mib=paired.gpu_memory_used(gpu["uuid"]))
                )
                print(stage, name, load, "complete", flush=True)
        write_json(dest / "elapsed.json", dict(seconds=time.monotonic() - launched))
    if stage != "official":
        checks = paired.correctness(captured, repeat or block, block, modes_to_check=("1", "32"))
        write_json(lane / "correctness.json", checks)
    write_json(lane / "complete.json", dict(seconds=time.monotonic() - started))


def merge_lanes(evaluate, out, lanes):
    def aggregate(key):
        arm, k, load = key
        parts = [lane / f"b{i}-{arm}-k{k}/c{load}" for i, lane in enumerate(lanes, 1)]
        for part in parts:
            read(part / "complete.json")
        cell = out / f"merged/{arm}-k{k}/c{load}"
        cell.mkdir(parents=True)
        evaluate("merge", cell, "--parts", *parts)
        write_json(cell / "complete.json", dict(partitions=list(map(str, parts))))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(aggregate, [(a, k, c) for a, k in BASE for c in (1, 32)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("screen", "confirm", "official"))
    parser.add_argument("blocks")
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("variant", choices=["current"])
    args = parser.parse_args()
    blocks = list(map(int, args.blocks.split(",")))
    if not all(1 <= i <= dict(screen=2, confirm=8, official=4)[args.stage] for i in blocks) or len(
        {b % 4 for b in blocks}
    ) != len(blocks):
        raise ValueError("invalid or overlapping lanes")
    out = args.out
    runtime = verify(args.root, out, args.variant)
    repeat = None
    if args.stage == "confirm":
        (repeat,) = blocks
        blocks = [1, 2, 3, 4]
    with tempfile.TemporaryDirectory() as tmp:
        evaluate = unpack(args.root, out, Path(tmp))
        if args.stage == "official":
            inputs = (PINS["sha256"]["bfcl.whl"], {}, [])
        else:
            inputs = prepare(evaluate, out, args.stage)
        with ThreadPoolExecutor(max_workers=len(blocks)) as pool:
            futures = [
                pool.submit(
                    run_lane, args.root, out, args.stage, b, runtime, evaluate, inputs, repeat
                )
                for b in blocks
            ]
            for f in futures:
                f.result()
        if args.stage == "official" and sorted(blocks) == [1, 2, 3, 4]:
            merge_lanes(evaluate, out, [out / f"block-{b}" for b in sorted(blocks)])
    write_json(out / "complete.json", dict(blocks=blocks, stage=args.stage, repeat=repeat))


if __name__ == "__main__":
    main()
