"""Collect frozen, full-width DFlash steps with the published drafter's own forward."""

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from apertus_eagle.contract import load_contract, num_decoder_layers
from apertus_eagle.features import FeatureCapture
from apertus_eagle.generate_targets import read_jsonl, render_row
from dvl import DEPTH, WIDTH, draft_features
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

SOURCE_SHA = "d2b61a1fa5d469830c2285b552d75773274943fae5ac66dc2713beddea338528"
WORKLOADS = ("math-gsm8k", "probe-humaneval")


def load_drafter(head, device):
    source = head / "modeling_dflash.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("unrecognized DFlash modeling source")
    spec = importlib.util.spec_from_file_location("published_dflash", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DFlashDraftModel.from_pretrained(
        head, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="eager"
    ).eval()


def projections(hidden, vocab, device):
    # The paper fixes these matrices but does not give their distribution or seed.
    generator = torch.Generator().manual_seed(20261204)
    return tuple(
        (torch.randn(d, width, generator=generator) / math.sqrt(d)).to(device)
        for d, width in ((hidden, 64), (vocab, 32))
    )


def load_capture_runtime(contract, head, device):
    target = contract["source"]["authorized_checkpoint"]
    teacher = AutoModelForCausalLM.from_pretrained(
        target, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa"
    ).eval()
    drafter = load_drafter(head, device)
    if (
        drafter.block_size != WIDTH
        or drafter.target_layer_ids != drafter.config.dflash_config["target_layer_ids"]
    ):
        raise ValueError("checkpoint block or hidden layer mismatch")
    capture = FeatureCapture(teacher, drafter.target_layer_ids, num_decoder_layers(contract))
    return teacher, drafter, capture


@torch.inference_mode()
def capture_steps(ids, start, teacher, drafter, capture, project):
    aux, last, _ = capture.run(ids[None])
    target_head = teacher.get_output_embeddings()
    # Cross-check the HF target against the unmodified vLLM greedy trajectory.
    target_matches = []
    for pos in torch.arange(start - 1, len(ids) - 1, device=ids.device).split(64):
        target_matches.append((target_head(last[pos]).argmax(-1) == ids[pos + 1]).cpu().numpy())
    matches = np.concatenate(target_matches) if target_matches else np.empty(0, dtype=bool)
    rows, labels, offsets, stable = [], [], [], []
    cache = DynamicCache()
    position = start
    block = torch.full((1, WIDTH), drafter.config.dflash_config["mask_token_id"], device=ids.device)
    while position + DEPTH < len(ids):
        prior = cache.get_seq_length()
        block[0, 0] = ids[position]
        hidden = drafter(
            position_ids=torch.arange(prior, position + WIDTH, device=ids.device)[None],
            noise_embedding=teacher.get_input_embeddings()(block),
            target_hidden=aux[None, prior:position],
            past_key_values=cache,
            use_cache=True,
            is_causal=False,
        )[:, 1:]
        cache.crop(position)
        logits = target_head(hidden)
        proposed = logits[0].argmax(-1)
        count = int((proposed == ids[position + 1 : position + WIDTH]).cumprod(0).sum())
        rows.append(draft_features(logits, hidden, *project)[0].cpu().numpy())
        labels.append(count)
        offsets.append(position - start)
        stable.append(matches[position - start : position - start + WIDTH].all())
        position += 1 + count
    return {
        "features": np.stack(rows) if rows else np.empty((0, DEPTH * 114), dtype="float32"),
        "labels": np.array(labels, dtype=np.int16),
        "offsets": np.array(offsets, dtype=np.int32),
        "target_compared": len(ids) - start,
        "target_agree": int(matches.sum()),
        "hf_stable": np.array(stable, dtype=bool),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["4b", "8b"])
    p.add_argument("run", type=Path)
    p.add_argument("head", type=Path)
    p.add_argument("workload", choices=WORKLOADS)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--device", choices=["cuda", "cuda:0", "cuda:1", "cuda:2", "cuda:3", "cpu"], default="cuda"
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="check the first prompt through its first 32 generated tokens",
    )
    args = p.parse_args()
    args.output.mkdir()
    contract = load_contract(f"targets/qwen3-{args.model}/contract.json")
    target = contract["source"]["authorized_checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(target)
    teacher, drafter, capture = load_capture_runtime(contract, args.head, args.device)
    vocab, hidden = teacher.get_output_embeddings().weight.shape
    project = projections(hidden, vocab, args.device)
    if args.workload == WORKLOADS[0] and not args.smoke:
        with (args.output / "projections.npz").open("xb") as out:
            np.savez(out, hidden=project[0].cpu().numpy(), vocab=project[1].cpu().numpy())
    rows = {
        row["id"]: row
        for row in read_jsonl(args.run / "inputs/corpus-measured.jsonl")
        if row["workload"] == args.workload
    }
    cases = {}
    for file in sorted((args.run / "captures").glob("shard-*.json")):
        for case in json.loads(file.read_text())["cases"]:
            if case["id"] in rows:
                if case["id"] in cases:
                    raise ValueError("duplicate trajectory")
                cases[case["id"]] = case
    if len(rows) != 32 or cases.keys() != rows.keys():
        raise ValueError("incomplete workload")
    ordered = sorted(rows.items())
    for i, (identity, row) in enumerate(ordered[:1] if args.smoke else ordered):
        case = cases[identity]
        prompt = list(row.get("prompt_ids") or render_row(contract, tokenizer, row))
        key = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        if key != case["prompt_ids_sha256"]:
            raise ValueError(f"prompt digest mismatch {key}")
        continuation = case["token_ids"][:32] if args.smoke else case["token_ids"]
        ids = torch.tensor(prompt + continuation, device=args.device)
        result = capture_steps(ids, len(prompt), teacher, drafter, capture, project)
        with (args.output / f"trace-{key}.npz").open("xb") as out:
            np.savez_compressed(out, **result)
        print(
            f"{i + 1}/{1 if args.smoke else len(ordered)} {len(result['labels'])} eligible steps; "
            f"target {result['target_agree']}/{result['target_compared']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
